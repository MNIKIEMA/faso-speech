from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from faso_speech.alignment import (
    ALIGNMENT_REPORT_COLUMNS,
    REALIGN_REPORT_COLUMNS,
    AlignedBlock,
    align_metadata,
    apply_alignment_flags_to_metadata,
    boundary_spill,
    classify_drift,
    compute_char_similarity,
    has_zero_speech_segment,
    normalize_for_alignment,
    realign_from_report,
    temporal_iou,
)
from faso_speech.cli import app
from faso_speech.extraction import METADATA_COLUMNS


def _make_row(
    *,
    chunk_id: str,
    record_id: str = "rec-1",
    language: str = "moore",
    content_type: str = "devinettes",
    start: float = 0.0,
    end: float = 4.0,
    text: str = "M rãnd-vãoogo.",
    status: str = "candidate",
    review_note: str = "",
    source_audio: str = "raw/audio.mp3",
    chunk_audio: str = "chunks/clip.wav",
) -> dict[str, str]:
    row = {column: "" for column in METADATA_COLUMNS}
    row.update(
        {
            "chunk_id": chunk_id,
            "record_id": record_id,
            "language": language,
            "content_type": content_type,
            "source_audio": source_audio,
            "start": f"{start:.2f}",
            "end": f"{end:.2f}",
            "duration": f"{end - start:.2f}",
            "chunk_audio": chunk_audio,
            "text": text,
            "status": status,
            "review_note": review_note,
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


class FakeAlignerBackend:
    def __init__(self, responses: dict[str, list[AlignedBlock]]) -> None:
        self.responses = responses
        self.calls: list[dict[str, Any]] = []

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
        self.calls.append(
            {
                "audio_path": audio_path,
                "texts": texts,
                "slice_start": slice_start,
                "slice_duration": slice_duration,
                "offset_seconds": offset_seconds,
                "use_wildcards": use_wildcards,
            }
        )
        return self.responses[audio_path.name]


def test_normalize_preserves_burkina_diacritics():
    assert normalize_for_alignment("M rãnd-vãoogo.") == ["m", "rãndvãoogo"]
    assert normalize_for_alignment("Waɗii ko janninii! Ɓe ŋaari ƴamde.") == [
        "waɗii",
        "ko",
        "janninii",
        "ɓe",
        "ŋaari",
        "ƴamde",
    ]
    assert normalize_for_alignment("- M zɩ-a.") == ["m", "zɩa"]
    assert normalize_for_alignment("... ! ?") == []


def test_temporal_iou_cases():
    assert temporal_iou(1.0, 5.0, 1.0, 5.0) == 1.0
    assert temporal_iou(0.0, 4.0, 2.0, 6.0) == 2.0 / 6.0
    assert temporal_iou(0.0, 2.0, 3.0, 5.0) == 0.0
    assert temporal_iou(1.0, 1.0, 1.0, 1.0) == 0.0


def test_char_similarity_and_drift_classification():
    assert compute_char_similarity("M rãnd-vãoogo.", "m rãnd vãogo") > 0.85
    assert compute_char_similarity("", "") == 1.0
    assert compute_char_similarity("abc", "") == 0.0

    assert boundary_spill(10.0, 15.0, 11.0, 14.0) == 0.0
    assert boundary_spill(10.0, 15.0, 8.5, 14.0) == 1.5
    assert boundary_spill(10.0, 15.0, 11.0, 17.2) == pytest.approx(2.2)

    assert (
        classify_drift(
            start_drift=0.2,
            end_drift=-0.1,
            spill=0.0,
            iou=0.9,
            mean_log_prob=-1.0,
            similarity=0.8,
            norm_char_count=12,
        )
        == []
    )
    # In-bounds music/silence margin should NOT trigger timing_shift.
    assert classify_drift(
        start_drift=3.5,
        end_drift=-2.0,
        spill=0.0,
        iou=0.25,
        mean_log_prob=-0.4,
        similarity=0.95,
        norm_char_count=20,
    ) == ["in_bounds_margin"]
    # Out-of-bounds spill triggers timing_shift.
    assert classify_drift(
        start_drift=2.5,
        end_drift=2.1,
        spill=2.1,
        iou=0.2,
        mean_log_prob=-5.0,
        similarity=0.1,
        norm_char_count=10,
    ) == ["timing_shift", "low_score", "low_similarity"]
    # Short utterances (<4 chars) should not trigger low_similarity alone.
    assert (
        classify_drift(
            start_drift=0.1,
            end_drift=0.0,
            spill=0.0,
            iou=0.9,
            mean_log_prob=-2.0,
            similarity=0.0,
            norm_char_count=3,
        )
        == []
    )


def test_has_zero_speech_segment(tmp_path: Path):
    seg_dir = tmp_path / "moore" / "devinettes" / "segments"
    _write_csv(
        seg_dir / "c1.segments.csv",
        ["label", "start", "end", "duration", "gender"],
        [
            {"label": "music", "start": "0", "end": "3.8", "duration": "3.8", "gender": ""},
            {"label": "noise", "start": "3.8", "end": "4.5", "duration": "0.7", "gender": ""},
        ],
    )
    _write_csv(
        seg_dir / "c2.segments.csv",
        ["label", "start", "end", "duration", "gender"],
        [{"label": "speech", "start": "0", "end": "2.0", "duration": "2.0", "gender": "male"}],
    )

    assert has_zero_speech_segment(tmp_path, _make_row(chunk_id="c1")) is True
    assert has_zero_speech_segment(tmp_path, _make_row(chunk_id="c2")) is False
    assert has_zero_speech_segment(tmp_path, _make_row(chunk_id="missing")) is False


def test_apply_alignment_flags_preserves_existing_reviews():
    metadata_rows = [
        _make_row(chunk_id="cand_drift", status="candidate"),
        _make_row(chunk_id="cand_low_score", status="candidate", review_note="prior note"),
        _make_row(chunk_id="cand_margin_only", status="candidate"),
        _make_row(chunk_id="already_accepted", status="accepted", review_note="human ok"),
        _make_row(chunk_id="clean_cand", status="candidate"),
    ]
    report_rows = [
        {
            "chunk_id": "cand_drift",
            "drift_flags": "timing_shift",
            "boundary_spill": "3.200",
            "start_drift": "+3.500",
            "end_drift": "+3.200",
            "iou": "0.150",
            "mean_log_prob": "-1.200",
        },
        {
            "chunk_id": "cand_low_score",
            "drift_flags": "low_score",
            "boundary_spill": "0.000",
            "start_drift": "+0.100",
            "end_drift": "-0.100",
            "iou": "0.950",
            "mean_log_prob": "-5.100",
        },
        {
            "chunk_id": "cand_margin_only",
            "drift_flags": "in_bounds_margin",
            "boundary_spill": "0.000",
            "start_drift": "+3.200",
            "end_drift": "-2.100",
            "iou": "0.350",
            "mean_log_prob": "-0.300",
        },
        {
            "chunk_id": "already_accepted",
            "drift_flags": "timing_shift",
            "boundary_spill": "2.000",
            "start_drift": "+2.000",
            "end_drift": "+2.000",
            "iou": "0.200",
            "mean_log_prob": "-1.000",
        },
        {
            "chunk_id": "clean_cand",
            "drift_flags": "",
        },
    ]

    updated, counts = apply_alignment_flags_to_metadata(metadata_rows, report_rows)
    by_id = {row["chunk_id"]: row for row in updated}

    assert counts == {
        "flagged_timing_mismatch": 1,
        "flagged_needs_review": 1,
        "preserved_reviewed": 1,
    }
    assert by_id["cand_drift"]["status"] == "timing_mismatch"
    assert "align:timing_shift" in by_id["cand_drift"]["review_note"]
    assert by_id["cand_low_score"]["status"] == "needs_review"
    assert by_id["cand_low_score"]["review_note"].startswith("prior note; align:low_score")
    assert by_id["cand_margin_only"]["status"] == "candidate"
    assert by_id["already_accepted"]["status"] == "accepted"
    assert by_id["already_accepted"]["review_note"] == "human ok"
    assert by_id["clean_cand"]["status"] == "candidate"


def test_align_metadata_record_mode_keeps_interleaved_context_and_flags(tmp_path: Path):
    metadata_path = tmp_path / "metadata_merged.csv"
    report_path = tmp_path / "alignment_report.csv"
    source_mp3 = tmp_path / "story.mp3"
    source_mp3.write_bytes(b"fake")

    rows = [
        _make_row(
            chunk_id="r1_001",
            record_id="rec-1",
            language="moore",
            start=10.0,
            end=14.0,
            text="Baag ka wãbd gãngãogẽ.",
            source_audio=str(source_mp3),
        ),
        _make_row(
            chunk_id="r1_002",
            record_id="rec-1",
            language="french",
            start=14.5,
            end=19.0,
            text="Un chien ne reste pas.",
            source_audio=str(source_mp3),
        ),
        _make_row(
            chunk_id="r1_003",
            record_id="rec-1",
            language="moore",
            start=19.5,
            end=23.5,
            text="M rãnd-vãoogo.",
            source_audio=str(source_mp3),
        ),
    ]
    _write_csv(metadata_path, METADATA_COLUMNS, rows)

    backend = FakeAlignerBackend(
        {
            "story.mp3": [
                AlignedBlock(10.1, 13.9, -0.9, greedy_text="baag ka wãbd gãngãogẽ"),
                AlignedBlock(14.6, 18.8, -1.0, greedy_text="un chien ne reste pas"),
                AlignedBlock(22.0, 26.0, -1.1, greedy_text="m rãnd vãogo"),
            ]
        }
    )

    stats = align_metadata(
        metadata_path=metadata_path,
        report_path=report_path,
        mode="record",
        languages={"moore"},
        record_padding=5.0,
        flag_metadata=True,
        backend=backend,
    )

    # All 3 chronological blocks (including interleaved French) were passed to the aligner.
    assert len(backend.calls) == 1
    assert len(backend.calls[0]["texts"]) == 3
    assert backend.calls[0]["slice_start"] == 5.0
    assert backend.calls[0]["slice_duration"] == 23.5  # (23.5 + 5.0) - 5.0
    assert backend.calls[0]["use_wildcards"] is True

    # Only the 2 Moore rows appear in the report.
    report = _read_csv(report_path)
    assert list(report[0].keys()) == ALIGNMENT_REPORT_COLUMNS
    assert [r["chunk_id"] for r in report] == ["r1_001", "r1_003"]
    assert report[0]["drift_flags"] == ""
    assert "timing_shift" in report[1]["drift_flags"]

    assert stats["records"] == 1
    assert stats["chunks"] == 2
    assert stats["aligned"] == 2
    assert stats["flagged"] == 1
    assert stats["flagged_timing_mismatch"] == 1

    updated = {r["chunk_id"]: r for r in _read_csv(metadata_path)}
    assert updated["r1_001"]["status"] == "candidate"
    assert updated["r1_002"]["status"] == "candidate"
    assert updated["r1_003"]["status"] == "timing_mismatch"


def test_align_metadata_chunk_mode_only_zero_speech(tmp_path: Path):
    metadata_path = tmp_path / "metadata_merged.csv"
    report_path = tmp_path / "alignment_report.csv"
    wav_a = tmp_path / "a.wav"
    wav_b = tmp_path / "b.wav"
    wav_a.write_bytes(b"fake")
    wav_b.write_bytes(b"fake")

    seg_dir = tmp_path / "moore" / "devinettes" / "segments"
    _write_csv(
        seg_dir / "c_zero.segments.csv",
        ["label", "start", "end", "duration", "gender"],
        [{"label": "music", "start": "0", "end": "6.2", "duration": "6.2", "gender": ""}],
    )
    _write_csv(
        seg_dir / "c_speech.segments.csv",
        ["label", "start", "end", "duration", "gender"],
        [{"label": "speech", "start": "0", "end": "2.0", "duration": "2.0", "gender": "male"}],
    )

    rows = [
        _make_row(
            chunk_id="c_zero",
            start=100.0,
            end=106.27,
            text="M rãnd-vãoogo.",
            chunk_audio=str(wav_a),
        ),
        _make_row(
            chunk_id="c_speech",
            start=110.0,
            end=112.0,
            text="Baag ka wãbd.",
            chunk_audio=str(wav_b),
        ),
    ]
    _write_csv(metadata_path, METADATA_COLUMNS, rows)

    backend = FakeAlignerBackend(
        {
            "a.wav": [AlignedBlock(104.57, 105.55, -0.37, greedy_text="m rãnd vãogo")],
        }
    )

    stats = align_metadata(
        metadata_path=metadata_path,
        report_path=report_path,
        mode="chunk",
        only_zero_speech=True,
        segments_dir=tmp_path,
        backend=backend,
    )

    assert stats["chunks"] == 1
    assert stats["aligned"] == 1
    assert stats["flagged"] == 0
    assert stats["in_bounds_margin"] == 1
    assert len(backend.calls) == 1
    assert backend.calls[0]["offset_seconds"] == 100.0
    assert backend.calls[0]["use_wildcards"] is False

    report = _read_csv(report_path)
    assert len(report) == 1
    assert report[0]["chunk_id"] == "c_zero"
    assert report[0]["start_drift"] == "+4.570"
    assert report[0]["boundary_spill"] == "0.000"
    assert report[0]["drift_flags"] == "in_bounds_margin"


def test_cli_preprocess_align_dry_run(tmp_path: Path):
    metadata_path = tmp_path / "metadata_merged.csv"
    report_path = tmp_path / "report.csv"
    _write_csv(
        metadata_path,
        METADATA_COLUMNS,
        [
            _make_row(chunk_id="c1", record_id="rec-1", language="moore"),
            _make_row(chunk_id="c2", record_id="rec-2", language="fulfulde"),
        ],
    )

    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "preprocess",
            "align",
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
    assert "records=1 chunks=1 aligned=0" in result.output
    assert not report_path.exists()


def test_realign_from_report_recuts_high_confidence_and_removes_stale_segments(tmp_path: Path):
    processed_dir = tmp_path / "processed"
    metadata_path = processed_dir / "metadata_merged.csv"
    align_report_path = processed_dir / "alignment_report.csv"
    realign_report_path = processed_dir / "realign_report.csv"
    source_mp3 = tmp_path / "source.mp3"
    source_mp3.write_bytes(b"mp3")

    stale_seg = processed_dir / "moore" / "contes" / "segments" / "c_good.segments.csv"
    stale_seg.parent.mkdir(parents=True)
    stale_seg.write_text("label,start,end,duration,gender\n", encoding="utf-8")

    rows = [
        _make_row(
            chunk_id="c_good",
            record_id="rec-1",
            language="moore",
            content_type="contes",
            start=41.78,
            end=44.61,
            text="Mik naab a Wẽnd.",
            status="timing_mismatch",
            review_note="align:timing_shift",
            source_audio=str(source_mp3),
        ),
        _make_row(
            chunk_id="c_low_sim",
            record_id="rec-1",
            language="moore",
            content_type="contes",
            start=50.0,
            end=53.0,
            text="Wrong words.",
            status="timing_mismatch",
            source_audio=str(source_mp3),
        ),
        _make_row(
            chunk_id="c_cand",
            record_id="rec-1",
            language="moore",
            content_type="contes",
            start=60.0,
            end=63.0,
            text="Clean candidate.",
            status="candidate",
            source_audio=str(source_mp3),
        ),
    ]
    _write_csv(metadata_path, METADATA_COLUMNS, rows)

    align_rows = [
        {col: "" for col in ALIGNMENT_REPORT_COLUMNS}
        | {
            "chunk_id": "c_good",
            "record_id": "rec-1",
            "orig_start": "41.780",
            "orig_end": "44.610",
            "aligned_start": "38.487",
            "aligned_end": "41.168",
            "aligned_duration": "2.681",
            "char_similarity": "0.974",
            "mean_log_prob": "-0.450",
            "drift_flags": "timing_shift",
        },
        {col: "" for col in ALIGNMENT_REPORT_COLUMNS}
        | {
            "chunk_id": "c_low_sim",
            "record_id": "rec-1",
            "orig_start": "50.000",
            "orig_end": "53.000",
            "aligned_start": "48.000",
            "aligned_end": "51.000",
            "aligned_duration": "3.000",
            "char_similarity": "0.250",
            "mean_log_prob": "-5.200",
            "drift_flags": "timing_shift|low_score|low_similarity",
        },
        {col: "" for col in ALIGNMENT_REPORT_COLUMNS}
        | {
            "chunk_id": "c_cand",
            "record_id": "rec-1",
            "orig_start": "60.000",
            "orig_end": "63.000",
            "aligned_start": "60.100",
            "aligned_end": "62.800",
            "aligned_duration": "2.700",
            "char_similarity": "0.990",
            "mean_log_prob": "-0.100",
            "drift_flags": "",
        },
    ]
    _write_csv(align_report_path, ALIGNMENT_REPORT_COLUMNS, align_rows)

    cut_calls: list[tuple[Path, Path, float, float, str]] = []

    def fake_cut(src: Path, dst: Path, *, start: float, end: float, audio_format: str = "wav"):
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(b"WAV")
        cut_calls.append((src, dst, start, end, audio_format))

    stats = realign_from_report(
        metadata_path=metadata_path,
        alignment_report_path=align_report_path,
        output_dir=processed_dir,
        realign_report_path=realign_report_path,
        cut_audio_fn=fake_cut,
        duration_fn=lambda _path: 100.0,
    )

    assert stats == {
        "eligible": 1,
        "realigned": 1,
        "skipped_missing_source": 0,
        "stale_segments_removed": 1,
    }
    assert len(cut_calls) == 1
    _, out_wav, cut_start, cut_end, _ = cut_calls[0]
    assert cut_start == pytest.approx(38.337)
    assert cut_end == pytest.approx(41.368)
    assert out_wav.is_file()
    assert not stale_seg.exists()

    updated = {r["chunk_id"]: r for r in _read_csv(metadata_path)}
    assert updated["c_good"]["status"] == "needs_review"
    assert updated["c_good"]["chunk_audio"] == str(out_wav)
    assert "realigned:orig=41.78-44.61" in updated["c_good"]["review_note"]
    assert updated["c_low_sim"]["status"] == "timing_mismatch"
    assert updated["c_cand"]["status"] == "candidate"

    realign_rep = _read_csv(realign_report_path)
    assert list(realign_rep[0].keys()) == REALIGN_REPORT_COLUMNS
    assert len(realign_rep) == 1
    assert realign_rep[0]["stale_segment_removed"] == "True"


def test_cli_preprocess_realign_dry_run(tmp_path: Path):
    metadata_path = tmp_path / "metadata_merged.csv"
    align_report_path = tmp_path / "alignment_report.csv"
    source_mp3 = tmp_path / "story.mp3"
    source_mp3.write_bytes(b"mp3")

    _write_csv(
        metadata_path,
        METADATA_COLUMNS,
        [
            _make_row(
                chunk_id="c1",
                status="timing_mismatch",
                start=10.0,
                end=14.0,
                source_audio=str(source_mp3),
            )
        ],
    )
    _write_csv(
        align_report_path,
        ALIGNMENT_REPORT_COLUMNS,
        [
            {col: "" for col in ALIGNMENT_REPORT_COLUMNS}
            | {
                "chunk_id": "c1",
                "orig_start": "10.000",
                "orig_end": "14.000",
                "aligned_start": "12.000",
                "aligned_end": "15.500",
                "aligned_duration": "3.500",
                "char_similarity": "0.920",
                "mean_log_prob": "-0.500",
                "drift_flags": "timing_shift",
            }
        ],
    )

    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "preprocess",
            "realign",
            "--metadata",
            str(metadata_path),
            "--alignment-report",
            str(align_report_path),
            "--dry-run",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "eligible=1 realigned=0" in result.output
