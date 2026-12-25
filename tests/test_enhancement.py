from __future__ import annotations

import csv
import math
import struct
import wave
from pathlib import Path

from typer.testing import CliRunner

from faso_speech.alignment import AlignedBlock
from faso_speech.cli import app
from faso_speech.enhancement import (
    ENHANCEMENT_REPORT_COLUMNS,
    AudioQuality,
    _enhance_chunked_overlap_add,
    compute_audio_quality,
    enhance_metadata,
    needs_enhancement,
    should_keep_enhanced,
)
from faso_speech.extraction import METADATA_COLUMNS


def _write_pcm16_wav(path: Path, samples: list[float], sample_rate: int = 16_000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = struct.pack(
        f"<{len(samples)}h",
        *(max(-32767, min(32767, round(s * 32767.0))) for s in samples),
    )
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm)


def _make_clean_wav(path: Path) -> None:
    # 0.25s silence + 0.5s clean tone + 0.25s silence => very high SNR, very low noise floor
    samples = [0.0] * 4000
    samples += [0.4 * math.sin(2.0 * math.pi * 440.0 * i / 16000) for i in range(8000)]
    samples += [0.0] * 4000
    _write_pcm16_wav(path, samples)


def _make_noisy_wav(path: Path) -> None:
    # Constant ~0.04 noise floor (-28 dB) + 0.25 tone => low SNR (~16 dB) and high noise floor
    samples = [0.04 * (1 if i % 2 == 0 else -1) for i in range(4000)]
    samples += [
        0.25 * math.sin(2.0 * math.pi * 440.0 * i / 16000) + 0.04 * (1 if i % 2 == 0 else -1)
        for i in range(8000)
    ]
    samples += [0.04 * (1 if i % 2 == 0 else -1) for i in range(4000)]
    _write_pcm16_wav(path, samples)


def _make_row(
    *,
    chunk_id: str,
    chunk_audio: Path,
    language: str = "fulfulde",
    content_type: str = "contes",
    catalog_id: str = "fulfulde-contes-vol2",
    record_id: str = "fulfulde-contes-vol2-04-B004-001",
    status: str = "candidate",
    text: str = "Sukka debbo makko.",
) -> dict[str, str]:
    row = {column: "" for column in METADATA_COLUMNS}
    row.update(
        {
            "chunk_id": chunk_id,
            "record_id": record_id,
            "catalog_id": catalog_id,
            "language": language,
            "content_type": content_type,
            "start": "0.00",
            "end": "1.00",
            "duration": "1.00",
            "chunk_audio": str(chunk_audio),
            "text": text,
            "status": status,
        }
    )
    return row


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


class FakeEnhancer:
    def __init__(self) -> None:
        self.calls: list[tuple[Path, Path]] = []

    def enhance_file(self, input_path: Path, output_path: Path) -> None:
        self.calls.append((input_path, output_path))
        _make_clean_wav(output_path)


class FakeVerifier:
    def __init__(self, scores_by_name: dict[str, tuple[str, float]]) -> None:
        self.scores_by_name = scores_by_name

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
        del slice_start, slice_duration, offset_seconds, use_wildcards
        greedy, logp = self.scores_by_name[f"{audio_path.parent.parent.name}/{audio_path.name}"]
        return [AlignedBlock(0.0, 1.0, logp, greedy_text=greedy) for _ in texts]


def test_audio_quality_and_screening(tmp_path: Path):
    clean_wav = tmp_path / "clean.wav"
    noisy_wav = tmp_path / "noisy.wav"
    _make_clean_wav(clean_wav)
    _make_noisy_wav(noisy_wav)

    q_clean = compute_audio_quality(clean_wav)
    q_noisy = compute_audio_quality(noisy_wav)
    assert q_clean is not None and q_noisy is not None
    assert q_clean.snr_db > 50.0
    assert q_noisy.snr_db < 25.0
    assert q_noisy.noise_floor_db > -35.0

    assert needs_enhancement(q_clean) == (False, "")
    run_noisy, reason = needs_enhancement(q_noisy)
    assert run_noisy is True
    assert "low_snr" in reason
    assert "high_noise_floor" in reason

    assert needs_enhancement(AudioQuality(-65.0, -15.0, 50.0, 0.12)) == (True, "clipping")


def test_should_keep_enhanced_asr_gate():
    assert should_keep_enhanced(0.82, 0.92, -0.5, -0.3) == (True, "asr_ok")
    assert should_keep_enhanced(0.82, 0.80, -0.5, -0.7) == (True, "asr_ok")
    assert should_keep_enhanced(0.82, 0.70, -0.5, -0.4) == (False, "sim_drop")
    assert should_keep_enhanced(0.82, 0.81, -0.5, -1.2) == (False, "logp_drop")
    assert should_keep_enhanced(0.82, 0.65, -0.5, -1.2) == (False, "sim_drop|logp_drop")


def test_enhance_metadata_selective_asr_gated_and_apply(tmp_path: Path):
    processed = tmp_path / "processed"
    metadata_path = processed / "metadata_merged.csv"
    report_path = processed / "enhancement_report.csv"

    clean_wav = processed / "fulfulde" / "contes" / "timed_chunks" / "chunks" / "c_clean.wav"
    keep_wav = processed / "fulfulde" / "contes" / "timed_chunks" / "chunks" / "c_keep.wav"
    drop_wav = processed / "fulfulde" / "contes" / "timed_chunks" / "chunks" / "c_drop.wav"
    _make_clean_wav(clean_wav)
    _make_noisy_wav(keep_wav)
    _make_noisy_wav(drop_wav)

    stale_seg = processed / "fulfulde" / "contes" / "segments" / "c_keep.segments.csv"
    stale_seg.parent.mkdir(parents=True)
    stale_seg.write_text("label,start,end,duration,gender\n", encoding="utf-8")

    rows = [
        _make_row(chunk_id="c_clean", chunk_audio=clean_wav, status="candidate"),
        _make_row(chunk_id="c_keep", chunk_audio=keep_wav, status="accepted"),
        _make_row(chunk_id="c_drop", chunk_audio=drop_wav, status="candidate"),
    ]
    _write_csv(metadata_path, METADATA_COLUMNS, rows)

    enhancer = FakeEnhancer()
    verifier = FakeVerifier(
        {
            "timed_chunks/c_keep.wav": ("sukka debbo mako", -0.50),
            "enhanced_chunks/c_keep.wav": ("sukka debbo makko", -0.25),
            "timed_chunks/c_drop.wav": ("sukka debbo makko", -0.30),
            "enhanced_chunks/c_drop.wav": ("suka de", -1.40),
        }
    )

    stats = enhance_metadata(
        metadata_path=metadata_path,
        report_path=report_path,
        output_dir=processed,
        languages={"fulfulde"},
        apply_metadata=True,
        enhancer=enhancer,
        verifier=verifier,
    )

    assert stats == {
        "matched": 3,
        "skipped_clean": 1,
        "skipped_missing": 0,
        "candidates": 2,
        "enhanced_kept": 1,
        "rejected_asr_drop": 1,
        "metadata_updated": 1,
        "stale_segments_removed": 1,
    }
    assert not stale_seg.exists()

    enh_keep = processed / "fulfulde" / "contes" / "enhanced_chunks" / "chunks" / "c_keep.wav"
    enh_drop = processed / "fulfulde" / "contes" / "enhanced_chunks" / "chunks" / "c_drop.wav"
    assert enh_keep.is_file()
    assert not enh_drop.exists()

    updated = {r["chunk_id"]: r for r in _read_csv(metadata_path)}
    assert updated["c_clean"]["chunk_audio"] == str(clean_wav)
    assert updated["c_keep"]["chunk_audio"] == str(enh_keep)
    assert updated["c_keep"]["status"] == "accepted"  # status preserved!
    assert "enhanced:reuse(" in updated["c_keep"]["review_note"]
    assert updated["c_drop"]["chunk_audio"] == str(drop_wav)

    report = _read_csv(report_path)
    assert list(report[0].keys()) == ENHANCEMENT_REPORT_COLUMNS
    by_id = {r["chunk_id"]: r for r in report}
    assert by_id["c_clean"]["action"] == "skipped_clean"
    assert by_id["c_keep"]["action"] == "enhanced_kept"
    assert by_id["c_drop"]["action"] == "rejected_asr_drop"


def test_cli_preprocess_enhance_dry_run(tmp_path: Path):
    processed = tmp_path / "processed"
    metadata_path = processed / "metadata_merged.csv"
    report_path = processed / "enhancement_report.csv"
    clean_wav = processed / "clean.wav"
    noisy_wav = processed / "noisy.wav"
    _make_clean_wav(clean_wav)
    _make_noisy_wav(noisy_wav)

    _write_csv(
        metadata_path,
        METADATA_COLUMNS,
        [
            _make_row(chunk_id="c1", chunk_audio=clean_wav, language="fulfulde"),
            _make_row(chunk_id="c2", chunk_audio=noisy_wav, language="fulfulde"),
            _make_row(chunk_id="c3", chunk_audio=noisy_wav, language="moore"),
        ],
    )

    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "preprocess",
            "enhance",
            "--metadata",
            str(metadata_path),
            "--report",
            str(report_path),
            "--language",
            "fulfulde",
            "--dry-run",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "matched=2 skipped_clean=1 skipped_missing=0 candidates=1" in result.output
    assert not report_path.exists()


def test_chunked_overlap_add_reconstructs_identity_on_long_waveforms():
    import numpy as np

    audio = np.sin(np.linspace(0.0, 40.0, 2500, dtype=np.float32))
    out = _enhance_chunked_overlap_add(
        audio,
        chunk_samples=1000,
        overlap_samples=200,
        enhance_fn=lambda seg: seg.copy(),
    )
    assert out.shape == audio.shape
    assert float(np.max(np.abs(out - audio))) < 1e-6
