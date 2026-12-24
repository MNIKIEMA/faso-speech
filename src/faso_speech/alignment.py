"""Forced alignment and timing-drift detection using easyaligner + CTC ASR models.

Aligns archived recordings (``record`` mode) or individual chunk WAVs (``chunk`` mode)
against transcripts using a character-level CTC model (default:
``aadel4/omniASR-CTC-300M-v2``) and ``easyaligner`` span mapping. Produces a drift
report CSV and can optionally flag drifted ``candidate`` rows in metadata without
overwriting existing human review decisions.
"""

from __future__ import annotations

import csv
import difflib
import re
import subprocess
import unicodedata
import warnings
from collections import defaultdict
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any, Literal, Protocol

from faso_speech.audio import audio_duration, cut_audio
from faso_speech.extraction import read_csv, write_text
from faso_speech.io import write_and_rename
from faso_speech.models import RecordStatus
from faso_speech.processing.segment_processed import resolve_path, row_matches_filters

DEFAULT_ALIGN_MODEL = "aadel4/omniASR-CTC-300M-v2"
TARGET_SAMPLE_RATE = 16_000
MIN_WAV2VEC2_SAMPLES = 400
DEFAULT_RECORD_PADDING = 5.0
DEFAULT_WINDOW_SECONDS = 30.0
DEFAULT_STAR_LOG_PROB = -2.5
DEFAULT_MAX_DRIFT = 1.0
DEFAULT_MIN_IOU = 0.5
DEFAULT_MIN_LOG_PROB = -4.0
DEFAULT_MIN_SIMILARITY = 0.35
DEFAULT_MIN_SIMILARITY_CHARS = 4
DEFAULT_REALIGN_MIN_SIMILARITY = 0.70
DEFAULT_REALIGN_MIN_LOG_PROB = -2.5
DEFAULT_REALIGN_MIN_DURATION = 0.4
DEFAULT_REALIGN_MAX_DURATION = 30.0
DEFAULT_REALIGN_START_PADDING = 0.15
DEFAULT_REALIGN_END_PADDING = 0.20
# Keep forced_align on GPU only when emissions fit comfortably on 4 GB cards.
MAX_GPU_ALIGN_BYTES = 800_000_000

AlignMode = Literal["record", "chunk"]
DeviceOption = Literal["auto", "cpu", "cuda"]

SPEECH_SEGMENT_LABELS = frozenset({"speech", "male", "female"})
TIMING_DRIFT_FLAGS = frozenset({"timing_shift"})
INFORMATIONAL_FLAGS = frozenset({"in_bounds_margin"})

ALIGNMENT_REPORT_COLUMNS = [
    "chunk_id",
    "record_id",
    "language",
    "content_type",
    "mode",
    "status",
    "orig_start",
    "orig_end",
    "orig_duration",
    "aligned_start",
    "aligned_end",
    "aligned_duration",
    "start_drift",
    "end_drift",
    "max_drift",
    "boundary_spill",
    "iou",
    "mean_log_prob",
    "char_similarity",
    "drift_flags",
    "greedy_text",
    "text",
]

REALIGN_REPORT_COLUMNS = [
    "chunk_id",
    "record_id",
    "language",
    "content_type",
    "prev_status",
    "new_status",
    "orig_start",
    "orig_end",
    "new_start",
    "new_end",
    "new_duration",
    "char_similarity",
    "mean_log_prob",
    "new_chunk_audio",
    "stale_segment_removed",
    "text",
]


@dataclass(frozen=True)
class AlignedBlock:
    """Forced-alignment result for a single transcript block."""

    aligned_start: float | None
    aligned_end: float | None
    mean_log_prob: float | None
    greedy_text: str = ""
    error: str = ""


class AlignerBackend(Protocol):
    """Protocol implemented by CTC forced aligners (enables CPU-only unit tests)."""

    def align_audio(
        self,
        audio_path: Path,
        texts: list[str],
        *,
        slice_start: float = 0.0,
        slice_duration: float | None = None,
        offset_seconds: float = 0.0,
        use_wildcards: bool = False,
    ) -> list[AlignedBlock]: ...


def normalize_for_alignment(text: str) -> list[str]:
    """Normalize transcript text into lowercase alphanumeric word tokens.

    Mirrors ``easyaligner.text.normalization.text_normalizer`` without requiring
    ``easyaligner`` at import time.
    """
    normalized = unicodedata.normalize("NFKC", text).lower()
    normalized = re.sub(r"[^\w\s]", "", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized.split() if normalized else []


def temporal_iou(
    orig_start: float,
    orig_end: float,
    aligned_start: float,
    aligned_end: float,
) -> float:
    """Return temporal intersection-over-union in ``[0.0, 1.0]``."""
    inter = max(0.0, min(orig_end, aligned_end) - max(orig_start, aligned_start))
    union = max(orig_end, aligned_end) - min(orig_start, aligned_start)
    if union <= 0.0:
        return 0.0
    return inter / union


def compute_char_similarity(reference: str, hypothesis: str) -> float:
    """Compute normalized character-level similarity between two texts."""
    ref = " ".join(normalize_for_alignment(reference))
    hyp = " ".join(normalize_for_alignment(hypothesis))
    if not ref and not hyp:
        return 1.0
    if not ref or not hyp:
        return 0.0
    return difflib.SequenceMatcher(None, ref, hyp).ratio()


def boundary_spill(
    orig_start: float,
    orig_end: float,
    aligned_start: float,
    aligned_end: float,
) -> float:
    """Return max seconds that the aligned span spills outside ``[orig_start, orig_end]``."""
    return max(0.0, orig_start - aligned_start, aligned_end - orig_end)


def classify_drift(
    *,
    start_drift: float,
    end_drift: float,
    spill: float,
    iou: float,
    mean_log_prob: float,
    similarity: float,
    norm_char_count: int,
    max_drift: float = DEFAULT_MAX_DRIFT,
    min_iou: float = DEFAULT_MIN_IOU,
    min_log_prob: float = DEFAULT_MIN_LOG_PROB,
    min_similarity: float = DEFAULT_MIN_SIMILARITY,
    min_similarity_chars: int = DEFAULT_MIN_SIMILARITY_CHARS,
) -> list[str]:
    """Return ordered drift/quality flags for an aligned block.

    Distinguishes out-of-bounds ``timing_shift`` (speech spills outside the
    archived chunk boundaries) from ``in_bounds_margin`` (speech stays inside
    the chunk with leading/trailing silence or music).
    """
    flags: list[str] = []
    if spill >= max_drift or iou == 0.0:
        flags.append("timing_shift")
    elif max(abs(start_drift), abs(end_drift)) >= max_drift or iou < min_iou:
        flags.append("in_bounds_margin")
    if mean_log_prob < min_log_prob:
        flags.append("low_score")
    if norm_char_count >= min_similarity_chars and similarity < min_similarity:
        flags.append("low_similarity")
    return flags


def has_actionable_flag(drift_flags: str) -> bool:
    """Return True when ``drift_flags`` contains any non-informational flag."""
    flags = {flag for flag in drift_flags.split("|") if flag}
    return bool(flags - INFORMATIONAL_FLAGS)


def has_zero_speech_segment(segments_dir: Path, row: dict[str, str]) -> bool:
    """Return True when a chunk's ``.segments.csv`` exists and contains no speech."""
    chunk_id = row.get("chunk_id", "").strip()
    language = row.get("language", "").strip()
    content_type = row.get("content_type", "").strip()
    if not (chunk_id and language and content_type):
        return False
    segments_path = segments_dir / language / content_type / "segments" / f"{chunk_id}.segments.csv"
    if not segments_path.is_file():
        return False
    with segments_path.open(newline="", encoding="utf-8") as segments_file:
        for seg in csv.DictReader(segments_file):
            label = (seg.get("label") or "").strip().lower()
            if label in SPEECH_SEGMENT_LABELS:
                return False
    return True


def build_report_row(
    row: dict[str, str],
    aligned: AlignedBlock,
    *,
    mode: AlignMode,
    max_drift: float = DEFAULT_MAX_DRIFT,
    min_iou: float = DEFAULT_MIN_IOU,
    min_log_prob: float = DEFAULT_MIN_LOG_PROB,
    min_similarity: float = DEFAULT_MIN_SIMILARITY,
) -> dict[str, str]:
    """Convert a metadata row and its alignment result into a report CSV row."""
    orig_start = float(row["start"])
    orig_end = float(row["end"])
    orig_duration = max(0.0, orig_end - orig_start)
    text = row.get("text", "")

    base = {
        "chunk_id": row.get("chunk_id", ""),
        "record_id": row.get("record_id", ""),
        "language": row.get("language", ""),
        "content_type": row.get("content_type", ""),
        "mode": mode,
        "status": row.get("status", ""),
        "orig_start": f"{orig_start:.3f}",
        "orig_end": f"{orig_end:.3f}",
        "orig_duration": f"{orig_duration:.3f}",
        "greedy_text": aligned.greedy_text,
        "text": text,
    }

    if (
        aligned.error
        or aligned.aligned_start is None
        or aligned.aligned_end is None
        or aligned.mean_log_prob is None
    ):
        flag = aligned.error or "unalignable"
        return {
            **base,
            "aligned_start": "",
            "aligned_end": "",
            "aligned_duration": "",
            "start_drift": "",
            "end_drift": "",
            "max_drift": "",
            "boundary_spill": "",
            "iou": "",
            "mean_log_prob": "",
            "char_similarity": "",
            "drift_flags": flag,
        }

    aligned_duration = max(0.0, aligned.aligned_end - aligned.aligned_start)
    start_drift = aligned.aligned_start - orig_start
    end_drift = aligned.aligned_end - orig_end
    peak_drift = max(abs(start_drift), abs(end_drift))
    spill = boundary_spill(orig_start, orig_end, aligned.aligned_start, aligned.aligned_end)
    iou = temporal_iou(orig_start, orig_end, aligned.aligned_start, aligned.aligned_end)
    similarity = compute_char_similarity(text, aligned.greedy_text)
    norm_chars = sum(len(token) for token in normalize_for_alignment(text))

    flags = classify_drift(
        start_drift=start_drift,
        end_drift=end_drift,
        spill=spill,
        iou=iou,
        mean_log_prob=aligned.mean_log_prob,
        similarity=similarity,
        norm_char_count=norm_chars,
        max_drift=max_drift,
        min_iou=min_iou,
        min_log_prob=min_log_prob,
        min_similarity=min_similarity,
    )

    return {
        **base,
        "aligned_start": f"{aligned.aligned_start:.3f}",
        "aligned_end": f"{aligned.aligned_end:.3f}",
        "aligned_duration": f"{aligned_duration:.3f}",
        "start_drift": f"{start_drift:+.3f}",
        "end_drift": f"{end_drift:+.3f}",
        "max_drift": f"{peak_drift:.3f}",
        "boundary_spill": f"{spill:.3f}",
        "iou": f"{iou:.3f}",
        "mean_log_prob": f"{aligned.mean_log_prob:.3f}",
        "char_similarity": f"{similarity:.3f}",
        "drift_flags": "|".join(flags),
    }


def _append_review_note(existing: str, note: str) -> str:
    existing = existing.strip()
    if not existing:
        return note
    if note in existing:
        return existing
    return f"{existing}; {note}"


def apply_alignment_flags_to_metadata(
    metadata_rows: list[dict[str, str]],
    report_rows: list[dict[str, str]],
) -> tuple[list[dict[str, str]], dict[str, int]]:
    """Flag drifted ``candidate`` rows in metadata while preserving human decisions."""
    flagged_by_id = {
        row["chunk_id"]: row
        for row in report_rows
        if row.get("chunk_id") and has_actionable_flag(row.get("drift_flags", ""))
    }
    counts = {
        "flagged_timing_mismatch": 0,
        "flagged_needs_review": 0,
        "preserved_reviewed": 0,
    }
    updated: list[dict[str, str]] = []
    for row in metadata_rows:
        out = dict(row)
        report = flagged_by_id.get(row.get("chunk_id", ""))
        if report is None:
            updated.append(out)
            continue

        if out.get("status", "").strip() != RecordStatus.CANDIDATE.value:
            counts["preserved_reviewed"] += 1
            updated.append(out)
            continue

        flags = {flag for flag in report["drift_flags"].split("|") if flag}
        if flags & TIMING_DRIFT_FLAGS:
            out["status"] = RecordStatus.TIMING_MISMATCH.value
            counts["flagged_timing_mismatch"] += 1
        else:
            out["status"] = RecordStatus.NEEDS_REVIEW.value
            counts["flagged_needs_review"] += 1

        details = [f"align:{report['drift_flags']}"]
        if report.get("boundary_spill"):
            details.append(f"spill={report['boundary_spill']}s")
        if report.get("start_drift") and report.get("end_drift"):
            details.append(f"start={report['start_drift']}s")
            details.append(f"end={report['end_drift']}s")
        if report.get("iou"):
            details.append(f"iou={report['iou']}")
        if report.get("mean_log_prob"):
            details.append(f"logp={report['mean_log_prob']}")
        out["review_note"] = _append_review_note(out.get("review_note", ""), ",".join(details))
        updated.append(out)

    return updated, counts


def decode_audio_16k_mono(
    audio_path: Path,
    *,
    start: float = 0.0,
    duration: float | None = None,
) -> Any:
    """Decode audio to 16 kHz mono float32 using FFmpeg output seeking."""
    import numpy as np

    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(audio_path),
    ]
    if start > 0.0:
        command.extend(["-ss", str(start)])
    if duration is not None:
        command.extend(["-t", str(duration)])
    command.extend(["-ac", "1", "-ar", str(TARGET_SAMPLE_RATE), "-f", "f32le", "-"])
    raw = subprocess.check_output(command)
    return np.frombuffer(raw, dtype=np.float32).copy()


def _filter_tokens_to_vocab(tokens: list[str], vocab: dict[str, int]) -> list[str]:
    """Drop characters outside the CTC vocabulary so alignment targets stay 1:1."""
    cleaned: list[str] = []
    for token in tokens:
        kept = "".join(char for char in token if char in vocab)
        if kept:
            cleaned.append(kept)
    return cleaned


def _count_repeats(ids: list[int]) -> int:
    return sum(1 for a, b in pairwise(ids) if a == b)


class EasyAlignerCTCBackend:
    """CTC forced aligner backed by ``transformers`` + ``easyaligner`` span mapping."""

    def __init__(
        self,
        *,
        model_id: str = DEFAULT_ALIGN_MODEL,
        device: DeviceOption = "auto",
        window_seconds: float = DEFAULT_WINDOW_SECONDS,
        star_log_prob: float = DEFAULT_STAR_LOG_PROB,
    ) -> None:
        try:
            import torch  # ty: ignore[import-not-found]
            import torchaudio.functional as ta_f  # ty: ignore[import-not-found]
            from easyaligner.alignment.pytorch import (  # ty: ignore[import-not-found]
                get_word_spans,
            )
            from transformers import AutoProcessor, Wav2Vec2ForCTC  # ty: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "Forced alignment requires the optional 'align' dependencies. "
                "Install them with: uv sync --extra align"
            ) from exc

        self._torch = torch
        self._ta_f = ta_f
        self._get_word_spans = get_word_spans
        self.model_id = model_id
        self.window_seconds = window_seconds
        self.star_log_prob = star_log_prob

        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        elif device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested for alignment, but no CUDA device is available.")
        else:
            self.device = device

        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = Wav2Vec2ForCTC.from_pretrained(model_id)
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = self.model.to(device=self.device, dtype=self.dtype).eval()

        self.vocab: dict[str, int] = self.processor.tokenizer.get_vocab()
        self.blank_id: int = int(self.processor.tokenizer.pad_token_id or 0)
        self.word_boundary: str = self.processor.tokenizer.word_delimiter_token or " "
        self.word_boundary_id: int = int(
            self.processor.tokenizer.convert_tokens_to_ids(self.word_boundary)
        )

    def _extract_log_probs(self, audio: Any) -> Any:
        import numpy as np

        torch = self._torch
        window_samples = max(
            MIN_WAV2VEC2_SAMPLES,
            round(self.window_seconds * TARGET_SAMPLE_RATE),
        )
        chunks = []
        for offset in range(0, len(audio), window_samples):
            segment = audio[offset : offset + window_samples]
            if len(segment) < MIN_WAV2VEC2_SAMPLES:
                segment = np.pad(segment, (0, MIN_WAV2VEC2_SAMPLES - len(segment)))
            inputs = self.processor(
                segment,
                sampling_rate=TARGET_SAMPLE_RATE,
                return_tensors="pt",
            )
            input_values = inputs["input_values"].to(device=self.device, dtype=self.dtype)
            with torch.inference_mode():
                logits = self.model(input_values).logits
            log_probs = torch.log_softmax(logits.float(), dim=-1).cpu()
            chunks.append(log_probs)
        return torch.cat(chunks, dim=1)

    def align_audio(
        self,
        audio_path: Path,
        texts: list[str],
        *,
        slice_start: float = 0.0,
        slice_duration: float | None = None,
        offset_seconds: float = 0.0,
        use_wildcards: bool = False,
    ) -> list[AlignedBlock]:
        if not audio_path.is_file():
            return [AlignedBlock(None, None, None, error="missing_audio") for _ in texts]

        audio = decode_audio_16k_mono(audio_path, start=slice_start, duration=slice_duration)
        if len(audio) == 0:
            return [AlignedBlock(None, None, None, error="empty_audio") for _ in texts]

        log_probs = self._extract_log_probs(audio)  # (1, T, V) on CPU float32
        num_frames = int(log_probs.shape[1])
        vocab_size = int(log_probs.shape[2])
        frames_per_logit = len(audio) / num_frames

        # Prepare per-block normalized tokens that exist in vocab.
        block_tokens: list[list[str]] = []
        all_tokens: list[str] = []
        for text in texts:
            cleaned = _filter_tokens_to_vocab(normalize_for_alignment(text), self.vocab)
            block_tokens.append(cleaned)
            all_tokens.extend(cleaned)

        if not all_tokens:
            return [AlignedBlock(None, None, None, error="empty_text") for _ in texts]

        # Build CTC target IDs directly so we control wildcards cleanly even when '*' is in vocab.
        target_ids: list[int] = []
        for index, token in enumerate(all_tokens):
            if index > 0:
                target_ids.append(self.word_boundary_id)
            target_ids.extend(self.vocab[char] for char in token)

        torch = self._torch
        emissions = log_probs
        if use_wildcards:
            star_id = vocab_size
            target_ids = [
                star_id,
                self.word_boundary_id,
                *target_ids,
                self.word_boundary_id,
                star_id,
            ]
            star_col = torch.full(
                (1, num_frames, 1),
                self.star_log_prob,
                dtype=emissions.dtype,
            )
            emissions = torch.cat([emissions, star_col], dim=2)

        min_required_frames = len(target_ids) + _count_repeats(target_ids)
        if num_frames < min_required_frames:
            return [AlignedBlock(None, None, None, error="unalignable") for _ in texts]

        align_device = (
            self.device
            if self.device == "cuda" and emissions.numel() * 4 <= MAX_GPU_ALIGN_BYTES
            else "cpu"
        )
        targets_tensor = torch.tensor([target_ids], dtype=torch.int32, device=align_device)
        emissions_dev = emissions.to(align_device)
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r".*forced_align has been deprecated.*",
                category=UserWarning,
            )
            alignments, scores = self._ta_f.forced_align(
                emissions_dev,
                targets_tensor,
                blank=self.blank_id,
            )
        mapping = [
            {"normalized_token": token, "text": token, "start_char": 0, "end_char": len(token)}
            for token in all_tokens
        ]
        word_spans, _ = self._get_word_spans(
            tokens=alignments[0].cpu(),
            scores=scores[0].cpu(),
            mapping=mapping,
            blank=self.blank_id,
            start_wildcard=use_wildcards,
            end_wildcard=use_wildcards,
            word_boundary=self.word_boundary,
            processor=self.processor,
        )
        if use_wildcards:
            word_spans = word_spans[1:-1]

        pred_ids = torch.argmax(log_probs[0], dim=-1)
        results: list[AlignedBlock] = []
        cursor = 0
        for cleaned in block_tokens:
            if not cleaned:
                results.append(AlignedBlock(None, None, None, error="empty_text"))
                continue
            spans_for_block = word_spans[cursor : cursor + len(cleaned)]
            cursor += len(cleaned)
            first_frame = int(spans_for_block[0][0].start)
            last_frame = int(spans_for_block[-1][-1].end)
            start_sec = offset_seconds + (first_frame * frames_per_logit) / TARGET_SAMPLE_RATE
            end_sec = offset_seconds + (last_frame * frames_per_logit) / TARGET_SAMPLE_RATE
            total_frames = sum(len(span) for word in spans_for_block for span in word)
            mean_logp = (
                sum(float(span.score) * len(span) for word in spans_for_block for span in word)
                / total_frames
                if total_frames > 0
                else 0.0
            )
            slice_lo = max(0, first_frame - 2)
            slice_hi = min(num_frames, last_frame + 2)
            greedy = self.processor.decode(pred_ids[slice_lo:slice_hi]).strip()
            results.append(
                AlignedBlock(
                    aligned_start=start_sec,
                    aligned_end=end_sec,
                    mean_log_prob=mean_logp,
                    greedy_text=greedy,
                )
            )
        return results


def write_alignment_report(path: Path, rows: list[dict[str, str]]) -> None:
    """Atomically write the alignment drift report CSV."""
    with write_and_rename(path, "w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=ALIGNMENT_REPORT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def _write_metadata_rows(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    with write_and_rename(path, "w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _select_target_chunk_ids(
    rows: list[dict[str, str]],
    *,
    languages: set[str],
    content_types: set[str],
    record_ids: set[str],
    statuses: set[str],
    only_zero_speech: bool,
    segments_dir: Path,
) -> set[str]:
    selected: set[str] = set()
    for row in rows:
        if not row_matches_filters(row, languages=languages, content_types=content_types):
            continue
        if record_ids and row.get("record_id", "").strip() not in record_ids:
            continue
        if statuses and row.get("status", "").strip() not in statuses:
            continue
        if only_zero_speech and not has_zero_speech_segment(segments_dir, row):
            continue
        chunk_id = row.get("chunk_id", "").strip()
        if chunk_id:
            selected.add(chunk_id)
    return selected


def align_metadata(
    *,
    metadata_path: Path,
    report_path: Path,
    mode: AlignMode = "record",
    model_id: str = DEFAULT_ALIGN_MODEL,
    device: DeviceOption = "auto",
    languages: set[str] | None = None,
    content_types: set[str] | None = None,
    record_ids: set[str] | None = None,
    statuses: set[str] | None = None,
    only_zero_speech: bool = False,
    segments_dir: Path | None = None,
    record_padding: float = DEFAULT_RECORD_PADDING,
    window_seconds: float = DEFAULT_WINDOW_SECONDS,
    max_drift: float = DEFAULT_MAX_DRIFT,
    min_iou: float = DEFAULT_MIN_IOU,
    min_log_prob: float = DEFAULT_MIN_LOG_PROB,
    min_similarity: float = DEFAULT_MIN_SIMILARITY,
    wildcards: bool | None = None,
    flag_metadata: bool = False,
    limit: int = 0,
    dry_run: bool = False,
    backend: AlignerBackend | None = None,
) -> dict[str, int]:
    """Run forced alignment on metadata rows and write a drift report CSV."""
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Metadata file not found: {metadata_path}")

    with metadata_path.open(newline="", encoding="utf-8") as input_file:
        reader = csv.DictReader(input_file)
        fieldnames = list(reader.fieldnames or [])
    all_rows = read_csv(metadata_path)

    resolved_segments_dir = segments_dir or metadata_path.parent
    target_ids = _select_target_chunk_ids(
        all_rows,
        languages=languages or set(),
        content_types=content_types or set(),
        record_ids=record_ids or set(),
        statuses=statuses or set(),
        only_zero_speech=only_zero_speech,
        segments_dir=resolved_segments_dir,
    )

    use_wildcards = (mode == "record") if wildcards is None else wildcards
    stats: dict[str, int] = {
        "records": 0,
        "chunks": 0,
        "aligned": 0,
        "flagged": 0,
        "in_bounds_margin": 0,
        "unalignable": 0,
        "flagged_timing_mismatch": 0,
        "flagged_needs_review": 0,
        "preserved_reviewed": 0,
    }

    if mode == "record":
        rows_by_record: dict[str, list[tuple[int, dict[str, str]]]] = defaultdict(list)
        for index, row in enumerate(all_rows):
            rows_by_record[row["record_id"]].append((index, row))

        matched_records = [
            rec_id
            for rec_id, indexed_rows in rows_by_record.items()
            if any(row["chunk_id"] in target_ids for _, row in indexed_rows)
        ]
        if limit:
            matched_records = matched_records[:limit]
        stats["records"] = len(matched_records)
        stats["chunks"] = sum(
            1
            for rec_id in matched_records
            for _, row in rows_by_record[rec_id]
            if row["chunk_id"] in target_ids
        )
        if dry_run:
            return stats

        aligner = backend or EasyAlignerCTCBackend(
            model_id=model_id,
            device=device,
            window_seconds=window_seconds,
        )
        report_rows: list[dict[str, str]] = []
        for rec_id in matched_records:
            ordered = sorted(
                rows_by_record[rec_id],
                key=lambda item: (float(item[1]["start"]), float(item[1]["end"]), item[0]),
            )
            record_rows = [row for _, row in ordered]
            source_audio = resolve_path(
                record_rows[0].get("source_audio", ""),
                base_dir=metadata_path.parent,
            )
            min_start = min(float(row["start"]) for row in record_rows)
            max_end = max(float(row["end"]) for row in record_rows)
            slice_start = max(0.0, min_start - record_padding)
            slice_duration = (max_end + record_padding) - slice_start

            aligned_blocks = aligner.align_audio(
                source_audio,
                [row.get("text", "") for row in record_rows],
                slice_start=slice_start,
                slice_duration=slice_duration,
                offset_seconds=slice_start,
                use_wildcards=use_wildcards,
            )
            rec_flagged = 0
            for row, aligned in zip(record_rows, aligned_blocks):
                if row["chunk_id"] not in target_ids:
                    continue
                rep = build_report_row(
                    row,
                    aligned,
                    mode=mode,
                    max_drift=max_drift,
                    min_iou=min_iou,
                    min_log_prob=min_log_prob,
                    min_similarity=min_similarity,
                )
                report_rows.append(rep)
                if rep["aligned_start"]:
                    stats["aligned"] += 1
                else:
                    stats["unalignable"] += 1
                if has_actionable_flag(rep["drift_flags"]):
                    stats["flagged"] += 1
                    rec_flagged += 1
                elif rep["drift_flags"] == "in_bounds_margin":
                    stats["in_bounds_margin"] += 1
            print(f"aligned_record\t{rec_id}\tchunks={len(record_rows)}\tflagged={rec_flagged}")
    else:
        target_rows = [row for row in all_rows if row["chunk_id"] in target_ids]
        if limit:
            target_rows = target_rows[:limit]
        stats["records"] = len({row["record_id"] for row in target_rows})
        stats["chunks"] = len(target_rows)
        if dry_run:
            return stats

        aligner = backend or EasyAlignerCTCBackend(
            model_id=model_id,
            device=device,
            window_seconds=window_seconds,
        )
        report_rows = []
        for row in target_rows:
            chunk_audio = resolve_path(row.get("chunk_audio", ""), base_dir=metadata_path.parent)
            aligned = aligner.align_audio(
                chunk_audio,
                [row.get("text", "")],
                slice_start=0.0,
                slice_duration=None,
                offset_seconds=float(row["start"]),
                use_wildcards=use_wildcards,
            )[0]
            rep = build_report_row(
                row,
                aligned,
                mode=mode,
                max_drift=max_drift,
                min_iou=min_iou,
                min_log_prob=min_log_prob,
                min_similarity=min_similarity,
            )
            report_rows.append(rep)
            if rep["aligned_start"]:
                stats["aligned"] += 1
            else:
                stats["unalignable"] += 1
            if has_actionable_flag(rep["drift_flags"]):
                stats["flagged"] += 1
            elif rep["drift_flags"] == "in_bounds_margin":
                stats["in_bounds_margin"] += 1

    write_alignment_report(report_path, report_rows)
    if flag_metadata and report_rows:
        updated_rows, flag_counts = apply_alignment_flags_to_metadata(all_rows, report_rows)
        _write_metadata_rows(metadata_path, fieldnames, updated_rows)
        stats.update(flag_counts)

    return stats


def _safe_float(value: str | None) -> float | None:
    if value is None:
        return None
    text = value.strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def realign_from_report(
    *,
    metadata_path: Path,
    alignment_report_path: Path,
    output_dir: Path | None = None,
    realign_report_path: Path | None = None,
    statuses: set[str] | None = None,
    languages: set[str] | None = None,
    content_types: set[str] | None = None,
    record_ids: set[str] | None = None,
    min_similarity: float = DEFAULT_REALIGN_MIN_SIMILARITY,
    min_log_prob: float = DEFAULT_REALIGN_MIN_LOG_PROB,
    min_duration: float = DEFAULT_REALIGN_MIN_DURATION,
    max_duration: float = DEFAULT_REALIGN_MAX_DURATION,
    start_padding: float = DEFAULT_REALIGN_START_PADDING,
    end_padding: float = DEFAULT_REALIGN_END_PADDING,
    target_status: str = RecordStatus.NEEDS_REVIEW.value,
    audio_format: str = "wav",
    limit: int = 0,
    dry_run: bool = False,
    cut_audio_fn: Any = None,
    duration_fn: Any = None,
) -> dict[str, int]:
    """Re-cut high-confidence drifted clips from archived source audio using alignment spans.

    Writes new WAV/TXT files under ``<output_dir>/<lang>/<content_type>/realigned_chunks/``
    so original ``timed_chunks/`` and ``merged_chunks/`` stay untouched, removes stale
    ``.segments.csv`` files for re-cut chunks, and updates ``metadata_path`` atomically.
    """
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Metadata file not found: {metadata_path}")
    if not alignment_report_path.is_file():
        raise FileNotFoundError(f"Alignment report not found: {alignment_report_path}")

    allowed_statuses = statuses if statuses is not None else {RecordStatus.TIMING_MISMATCH.value}
    resolved_output_dir = output_dir or metadata_path.parent
    resolved_report_path = realign_report_path or resolved_output_dir / "realign_report.csv"
    cutter = cut_audio_fn or cut_audio
    prober = duration_fn or audio_duration

    with metadata_path.open(newline="", encoding="utf-8") as input_file:
        reader = csv.DictReader(input_file)
        fieldnames = list(reader.fieldnames or [])
    all_rows = read_csv(metadata_path)
    report_by_id = {
        row["chunk_id"]: row for row in read_csv(alignment_report_path) if row.get("chunk_id")
    }

    stats: dict[str, int] = {
        "eligible": 0,
        "realigned": 0,
        "skipped_missing_source": 0,
        "stale_segments_removed": 0,
    }
    source_durations: dict[Path, float | None] = {}
    realign_rows: list[dict[str, str]] = []
    updated_rows: list[dict[str, str]] = []

    for row in all_rows:
        out = dict(row)
        chunk_id = row.get("chunk_id", "").strip()
        report = report_by_id.get(chunk_id)
        if (
            report is None
            or not row_matches_filters(
                row,
                languages=languages or set(),
                content_types=content_types or set(),
            )
            or (record_ids and row.get("record_id", "").strip() not in record_ids)
            or (allowed_statuses and row.get("status", "").strip() not in allowed_statuses)
        ):
            updated_rows.append(out)
            continue

        aligned_start = _safe_float(report.get("aligned_start"))
        aligned_end = _safe_float(report.get("aligned_end"))
        similarity = _safe_float(report.get("char_similarity"))
        mean_log_prob = _safe_float(report.get("mean_log_prob"))
        if (
            aligned_start is None
            or aligned_end is None
            or similarity is None
            or mean_log_prob is None
        ):
            updated_rows.append(out)
            continue

        aligned_dur = aligned_end - aligned_start
        if (
            similarity < min_similarity
            or mean_log_prob < min_log_prob
            or aligned_dur < min_duration
            or aligned_dur > max_duration
        ):
            updated_rows.append(out)
            continue

        if limit and stats["eligible"] >= limit:
            updated_rows.append(out)
            continue

        source_audio = resolve_path(row.get("source_audio", ""), base_dir=metadata_path.parent)
        if not source_audio.is_file():
            stats["skipped_missing_source"] += 1
            updated_rows.append(out)
            continue

        stats["eligible"] += 1
        if dry_run:
            updated_rows.append(out)
            continue

        if source_audio not in source_durations:
            try:
                source_durations[source_audio] = float(prober(source_audio))
            except (OSError, ValueError, subprocess.CalledProcessError):
                source_durations[source_audio] = None

        src_dur = source_durations[source_audio]
        new_start = max(0.0, aligned_start - start_padding)
        new_end = aligned_end + end_padding
        if src_dur is not None:
            new_end = min(src_dur, new_end)
        new_dur = max(0.0, new_end - new_start)

        language = row.get("language", "").strip() or "unknown_language"
        content_type = row.get("content_type", "").strip() or "unknown_content"
        chunk_dir = resolved_output_dir / language / content_type / "realigned_chunks" / "chunks"
        new_audio_path = chunk_dir / f"{chunk_id}.{audio_format}"
        new_text_path = chunk_dir / f"{chunk_id}.txt"
        stale_segment_path = (
            resolved_output_dir / language / content_type / "segments" / f"{chunk_id}.segments.csv"
        )
        stale_removed = False

        cutter(
            source_audio,
            new_audio_path,
            start=new_start,
            end=new_end,
            audio_format=audio_format,
        )
        write_text(new_text_path, row.get("text", ""))
        if stale_segment_path.is_file():
            stale_segment_path.unlink()
            stale_removed = True
            stats["stale_segments_removed"] += 1

        prev_status = row.get("status", "")
        orig_start = float(row["start"])
        orig_end = float(row["end"])
        out["start"] = f"{new_start:.3f}"
        out["end"] = f"{new_end:.3f}"
        out["duration"] = f"{new_dur:.3f}"
        out["chunk_audio"] = str(new_audio_path)
        out["chunk_text"] = str(new_text_path)
        out["status"] = target_status
        realign_note = (
            f"realigned:orig={orig_start:.2f}-{orig_end:.2f},"
            f"new={new_start:.2f}-{new_end:.2f},"
            f"sim={similarity:.2f},logp={mean_log_prob:.2f}"
        )
        out["review_note"] = _append_review_note(out.get("review_note", ""), realign_note)
        stats["realigned"] += 1

        realign_rows.append(
            {
                "chunk_id": chunk_id,
                "record_id": row.get("record_id", ""),
                "language": language,
                "content_type": content_type,
                "prev_status": prev_status,
                "new_status": target_status,
                "orig_start": f"{orig_start:.3f}",
                "orig_end": f"{orig_end:.3f}",
                "new_start": f"{new_start:.3f}",
                "new_end": f"{new_end:.3f}",
                "new_duration": f"{new_dur:.3f}",
                "char_similarity": f"{similarity:.3f}",
                "mean_log_prob": f"{mean_log_prob:.3f}",
                "new_chunk_audio": str(new_audio_path),
                "stale_segment_removed": str(stale_removed),
                "text": row.get("text", ""),
            }
        )
        updated_rows.append(out)

    if not dry_run:
        if realign_rows:
            _write_metadata_rows(metadata_path, fieldnames, updated_rows)
        with write_and_rename(
            resolved_report_path, "w", newline="", encoding="utf-8"
        ) as output_file:
            writer = csv.DictWriter(output_file, fieldnames=REALIGN_REPORT_COLUMNS)
            writer.writeheader()
            writer.writerows(realign_rows)

    return stats
