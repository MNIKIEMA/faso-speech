from __future__ import annotations

import csv
import re
from pathlib import Path

from bs4 import BeautifulSoup

from faso_speech.audio import cut_audio
from faso_speech.language import infer_text_language, looks_french_in_moore
from faso_speech.models import RecordStatus
from faso_speech.parsers.app_builder import extract_node_text

LEADING_ITEM_NUMBER_RE = re.compile(r"^\s*\d+\s*(?=[^\d\s])")

METADATA_COLUMNS = [
    "chunk_id",
    "record_id",
    "catalog_id",
    "language",
    "content_type",
    "source_site",
    "source_url",
    "app_url",
    "source_audio",
    "audio_url",
    "label",
    "unit_type",
    "book",
    "chapter",
    "verse",
    "start",
    "end",
    "duration",
    "chunk_audio",
    "chunk_text",
    "text",
    "status",
    "review_note",
    "created_at",
]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as input_file:
        return list(csv.DictReader(input_file))


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"{text}\n", encoding="utf-8")


def parse_filter(filter_expr: str) -> dict[str, str]:
    if not filter_expr:
        return {}
    filters = {}
    for item in filter_expr.split():
        key, separator, value = item.partition("=")
        if not separator:
            raise ValueError(f"invalid filter item: {item!r}")
        filters[key] = value
    return filters


def processing_language(text_row: dict[str, str], record: dict[str, str]) -> tuple[str, str]:
    raw_language = text_row.get("language") or record["language"]
    if text_row.get("language"):
        inferred_language = infer_text_language(text_row["text"], record["language"])
        if record["language"] == "dioula" and raw_language != inferred_language:
            return inferred_language, f"language_reclassified:{raw_language}->{inferred_language}"
        return raw_language, ""

    inferred_language = infer_text_language(text_row["text"], record["language"])
    if raw_language != inferred_language:
        return inferred_language, f"language_reclassified:{raw_language}->{inferred_language}"
    return inferred_language, ""


def reclassify_moore_glosses(rows: list[dict[str, object]]) -> int:
    """Relabel French gloss blocks that the source page tagged as Mooré.

    ``rows`` are the chunk rows of one or more records. Each record's blocks
    are read in time order so a block can use its neighbours' language. Rows
    are updated in place; returns how many were relabelled.
    """
    by_record: dict[str, list[dict[str, object]]] = {}
    for row in rows:
        by_record.setdefault(str(row["record_id"]), []).append(row)

    changed = 0
    for record_rows in by_record.values():
        ordered = sorted(record_rows, key=lambda row: float(row["start"]))
        original = [row["language"] for row in ordered]
        for index, row in enumerate(ordered):
            if not str(row["record_id"]).startswith("moore-") or original[index] != "moore":
                continue
            neighbours = original[max(0, index - 1) : index] + original[index + 1 : index + 2]
            if looks_french_in_moore(str(row["text"]), french_neighbour="french" in neighbours):
                row["language"] = "french"
                note = "language_reclassified:moore->french"
                existing = str(row.get("review_note") or "")
                row["review_note"] = ";".join(filter(None, [existing, note]))
                changed += 1
    return changed


def strip_leading_item_number(text: str) -> str:
    """Remove unpronounced story/proverb/riddle numbering (e.g. '12 ', '45Artiiɓe')."""
    return LEADING_ITEM_NUMBER_RE.sub("", text).strip()


def load_text_blocks(record: dict[str, str]) -> dict[str, dict[str, str]]:
    """Load archived text blocks, re-parsing app.html when present to fix inline spans."""
    text_blocks = {row["label"]: dict(row) for row in read_csv(Path(record["text_path"]))}
    app_html_path = record.get("app_html_path", "")
    if app_html_path and Path(app_html_path).is_file():
        soup = BeautifulSoup(Path(app_html_path).read_text(encoding="utf-8"), "lxml")
        for node in soup.select("div.txs[id^='T']"):
            label = str(node.get("id") or "").removeprefix("T")
            if label in text_blocks:
                clean = extract_node_text(node)
                if clean:
                    text_blocks[label]["text"] = clean
    return text_blocks


def extract_timed(
    *,
    input_index: Path,
    output_dir: Path,
    catalog_id: str = "",
    filter_expr: str = "",
    audio_format: str = "wav",
    start_padding: float = 0.0,
    end_padding: float = 0.0,
    dry_run: bool = False,
    skip_existing_audio: bool = False,
) -> int:
    index_rows = read_csv(input_index)
    filters = parse_filter(filter_expr)
    chunk_rows: list[dict[str, object]] = []

    for record in index_rows:
        if catalog_id and record["catalog_id"] != catalog_id:
            continue
        if any(record.get(key, "") != value for key, value in filters.items()):
            continue
        if record.get("status") != RecordStatus.ARCHIVED.value:
            continue
        if not record.get("audio_path"):
            continue

        timings = read_csv(Path(record["timings_path"]))
        text_blocks = load_text_blocks(record)
        base_dir = output_dir / record["language"] / record["content_type"] / "timed_chunks"
        chunk_dir = base_dir / "chunks"

        for index, timing in enumerate(timings, start=1):
            text_row = text_blocks.get(timing["label"])
            if not text_row or not text_row.get("text"):
                continue

            cleaned_text = strip_leading_item_number(text_row["text"])
            if not cleaned_text:
                continue

            chunk_id = f"{record['record_id']}_{index:03d}_{timing['label']}"
            chunk_audio = chunk_dir / f"{chunk_id}.{audio_format}"
            chunk_text = chunk_dir / f"{chunk_id}.txt"
            start = float(timing["start"])
            end = float(timing["end"])
            language, review_note = processing_language({**text_row, "text": cleaned_text}, record)

            if not dry_run:
                if not (skip_existing_audio and chunk_audio.is_file()):
                    cut_audio(
                        Path(record["audio_path"]),
                        chunk_audio,
                        start=start,
                        end=end,
                        audio_format=audio_format,
                        start_padding=start_padding,
                        end_padding=end_padding,
                    )
                write_text(chunk_text, cleaned_text)

            chunk_rows.append(
                {
                    "chunk_id": chunk_id,
                    "record_id": record["record_id"],
                    "catalog_id": record["catalog_id"],
                    "language": language,
                    "content_type": record["content_type"],
                    "source_site": record["source_site"],
                    "source_url": record["source_url"],
                    "app_url": record["app_url"],
                    "source_audio": record["audio_path"],
                    "audio_url": record["audio_url"],
                    "label": timing["label"],
                    "unit_type": "timed_text_block",
                    "book": "",
                    "chapter": "",
                    "verse": "",
                    "start": start,
                    "end": end,
                    "duration": round(end - start, 3),
                    "chunk_audio": str(chunk_audio),
                    "chunk_text": str(chunk_text),
                    "text": cleaned_text,
                    "status": RecordStatus.CANDIDATE.value,
                    "review_note": review_note,
                    "created_at": record["scraped_at"],
                }
            )

    reclassify_moore_glosses(chunk_rows)
    if not dry_run:
        write_csv(output_dir / "metadata.csv", chunk_rows, METADATA_COLUMNS)
    return len(chunk_rows)
