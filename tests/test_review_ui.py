from __future__ import annotations

import csv
from pathlib import Path

from faso_speech.review_ui import build_app, filter_rows, read_metadata


def _write_sample_metadata(tmp_path: Path) -> tuple[Path, Path]:
    audio_path = tmp_path / "chunk_001.wav"
    audio_path.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")
    csv_path = tmp_path / "metadata.csv"
    fieldnames = [
        "chunk_id",
        "record_id",
        "catalog_id",
        "language",
        "content_type",
        "duration",
        "chunk_audio",
        "text",
        "status",
        "review_note",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(
            {
                "chunk_id": "moore-001",
                "record_id": "rec-1",
                "catalog_id": "moore-contes",
                "language": "moore",
                "content_type": "contes",
                "duration": "3.25",
                "chunk_audio": str(audio_path),
                "text": "Nin-kẽem a yembr kibare.",
                "status": "needs_review",
                "review_note": "overlap",
            }
        )
        writer.writerow(
            {
                "chunk_id": "dioula-001",
                "record_id": "rec-2",
                "catalog_id": "dioula-contes",
                "language": "dioula",
                "content_type": "contes",
                "duration": "2.10",
                "chunk_audio": str(tmp_path / "missing.wav"),
                "text": "N siirin!",
                "status": "candidate",
                "review_note": "",
            }
        )
    return csv_path, audio_path


def test_review_ui_serves_index_data_and_audio(tmp_path: Path):
    csv_path, _audio_path = _write_sample_metadata(tmp_path)
    app = build_app(csv_path)
    client = app.test_client()

    index_resp = client.get("/")
    assert index_resp.status_code == 200
    assert b"Faso Speech Review" in index_resp.data
    assert b"mode-review" in index_resp.data
    assert b"mode-list" in index_resp.data

    data_resp = client.get("/api/data")
    assert data_resp.status_code == 200
    payload = data_resp.get_json()
    assert payload["languages"] == ["dioula", "moore"]
    assert payload["content_types"] == ["contes"]
    assert len(payload["rows"]) == 2
    assert payload["rows"][0]["has_audio"] is True
    assert payload["rows"][1]["has_audio"] is False

    audio_resp = client.get("/api/audio/moore-001")
    assert audio_resp.status_code == 200
    assert audio_resp.mimetype == "audio/wav"

    missing_audio = client.get("/api/audio/dioula-001")
    assert missing_audio.status_code == 404


def test_review_ui_persists_decisions_atomically(tmp_path: Path):
    csv_path, _audio_path = _write_sample_metadata(tmp_path)
    app = build_app(csv_path)
    client = app.test_client()

    resp = client.post(
        "/api/review",
        json={"chunk_id": "moore-001", "status": "accepted", "review_note": "clean audio"},
    )
    assert resp.status_code == 200
    assert resp.get_json() == {"ok": True, "chunk_id": "moore-001", "status": "accepted"}

    rows, fieldnames = read_metadata(csv_path)
    assert fieldnames[:3] == ["chunk_id", "record_id", "catalog_id"]
    assert rows[0]["status"] == "accepted"
    assert rows[0]["review_note"] == "clean audio"
    assert rows[1]["status"] == "candidate"


def test_review_ui_rejects_invalid_status_or_chunk(tmp_path: Path):
    csv_path, _audio_path = _write_sample_metadata(tmp_path)
    app = build_app(csv_path)
    client = app.test_client()

    bad_status = client.post(
        "/api/review",
        json={"chunk_id": "moore-001", "status": "invalid_status", "review_note": ""},
    )
    assert bad_status.status_code == 400

    bad_chunk = client.post(
        "/api/review",
        json={"chunk_id": "unknown-chunk", "status": "accepted", "review_note": ""},
    )
    assert bad_chunk.status_code == 404


def test_filter_rows_filters_by_language_status_and_query(tmp_path: Path):
    csv_path, _audio_path = _write_sample_metadata(tmp_path)
    rows, _ = read_metadata(csv_path)

    assert [r["chunk_id"] for r in filter_rows(rows, language="moore")] == ["moore-001"]
    assert [r["chunk_id"] for r in filter_rows(rows, status="candidate")] == ["dioula-001"]
    assert [r["chunk_id"] for r in filter_rows(rows, query="kibare")] == ["moore-001"]
