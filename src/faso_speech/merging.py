"""Merge too-short timed chunks with their neighbours.

The source pages time every text block separately, so quote lead-ins
("Tɩ biigã leok-a :") and interjections ("Hey!") become ~1 s clips. This step
groups consecutive blocks of the same record and language until each group
reaches ``min_duration``, cuts new audio for the merged groups only, and writes
a separate metadata file. The original chunks are left untouched.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from faso_speech.audio import cut_audio
from faso_speech.extraction import METADATA_COLUMNS, read_csv, write_csv, write_text
from faso_speech.models import RecordStatus

MERGED_COLUMNS = [*METADATA_COLUMNS, "merged_from"]
REPORT_COLUMNS = ["chunk_id", "record_id", "duration", "action", "output_chunk_id", "text"]


@dataclass
class Group:
    rows: list[dict[str, str]] = field(default_factory=list)

    @property
    def start(self) -> float:
        return float(self.rows[0]["start"])

    @property
    def end(self) -> float:
        return float(self.rows[-1]["end"])

    @property
    def duration(self) -> float:
        return self.end - self.start

    @property
    def language(self) -> str:
        return self.rows[0]["language"]


def row_duration(row: dict[str, str]) -> float:
    return float(row["end"]) - float(row["start"])


def can_join(left: Group, right: Group, *, max_gap: float, max_duration: float) -> bool:
    if left.language != right.language:
        return False
    gap = right.start - left.end
    if gap > max_gap:
        return False
    return right.end - left.start <= max_duration


def plan_record(
    rows: list[dict[str, str]],
    *,
    min_duration: float,
    max_gap: float,
    max_duration: float,
    broken_max: float,
) -> tuple[list[Group], list[dict[str, str]]]:
    """Return (groups, dropped_rows) for the chunks of one record."""
    ordered = sorted(rows, key=lambda row: float(row["start"]))
    dropped = [row for row in ordered if row_duration(row) <= broken_max]
    singles = [Group([row]) for row in ordered if row_duration(row) > broken_max]

    # Forward pass: grow each short group with the following blocks.
    groups: list[Group] = []
    for group in singles:
        if (
            groups
            and groups[-1].duration < min_duration
            and can_join(groups[-1], group, max_gap=max_gap, max_duration=max_duration)
        ):
            groups[-1].rows.extend(group.rows)
        else:
            groups.append(group)

    # Backward pass: a group that is still short (end of record, language
    # change, long gap after it) joins the previous group when possible.
    result: list[Group] = []
    for group in groups:
        if (
            result
            and group.duration < min_duration
            and can_join(result[-1], group, max_gap=max_gap, max_duration=max_duration)
        ):
            result[-1].rows.extend(group.rows)
        else:
            result.append(group)
    return result, dropped


def has_letters(text: str) -> bool:
    return any(character.isalpha() for character in text)


def dropped_neighbours(groups: list[Group], dropped: list[dict[str, str]]) -> dict[int, list[str]]:
    """Map group index -> chunk ids of dropped blocks next to it.

    A dropped block with real text (not a stray ".") was still spoken, so its
    audio most likely sits inside the previous or next group, whose transcript
    is then incomplete. Both neighbours are returned for review.
    """
    flagged: dict[int, list[str]] = defaultdict(list)
    for row in dropped:
        if not has_letters(row["text"]):
            continue
        start = float(row["start"])
        previous = [index for index, group in enumerate(groups) if group.start <= start]
        following = [index for index, group in enumerate(groups) if group.start > start]
        for index in previous[-1:] + following[:1]:
            flagged[index].append(row["chunk_id"])
    return flagged


# Statuses and note prefixes this step (or extraction) sets on its own. Anything
# else in an existing metadata_merged.csv came from a reviewer.
AUTO_STATUSES = {RecordStatus.CANDIDATE.value, RecordStatus.NEEDS_REVIEW.value, ""}
AUTO_NOTE_PREFIXES = ("language_reclassified:", "short_unmerged", "neighbour_of_dropped:")


def is_auto_note(note: str) -> bool:
    return note.startswith(AUTO_NOTE_PREFIXES)


def keep_reviews(output_rows: list[dict[str, object]], previous_rows: list[dict[str, str]]) -> int:
    """Carry reviewer decisions from a previous metadata_merged.csv.

    Matching is by chunk_id, which only stays the same when the grouping (and
    so the audio) is unchanged. A reviewer status replaces the computed one;
    reviewer notes are kept next to the freshly computed automatic notes.
    Returns how many rows kept something.
    """
    previous = {row["chunk_id"]: row for row in previous_rows}
    kept = 0
    for row in output_rows:
        old = previous.get(str(row["chunk_id"]))
        if old is None:
            continue
        human_notes = [
            note
            for note in (old.get("review_note") or "").split(";")
            if note and not is_auto_note(note)
        ]
        human_status = old.get("status", "") not in AUTO_STATUSES
        if not human_notes and not human_status:
            continue
        if human_status:
            row["status"] = old["status"]
        auto_notes = [note for note in str(row.get("review_note") or "").split(";") if note]
        row["review_note"] = ";".join(dict.fromkeys(auto_notes + human_notes))
        kept += 1
    return kept


def merged_chunk_id(group: Group) -> str:
    first = group.rows[0]["chunk_id"]
    if len(group.rows) == 1:
        return first
    return f"{first}-{group.rows[-1]['label']}"


def group_row(group: Group, chunk_audio: Path, chunk_text: Path) -> dict[str, object]:
    first = group.rows[0]
    row: dict[str, object] = dict(first)
    row.update(
        {
            "chunk_id": merged_chunk_id(group),
            "label": "+".join(r["label"] for r in group.rows),
            "start": group.start,
            "end": group.end,
            "duration": round(group.duration, 3),
            "chunk_audio": str(chunk_audio),
            "chunk_text": str(chunk_text),
            "text": " ".join(r["text"].strip() for r in group.rows),
            "review_note": ";".join(
                note for note in dict.fromkeys(r["review_note"] for r in group.rows) if note
            ),
            "merged_from": "|".join(r["chunk_id"] for r in group.rows),
        }
    )
    return row


def merge_short_chunks(
    *,
    input_metadata: Path,
    output_metadata: Path,
    output_dir: Path,
    report_path: Path | None = None,
    min_duration: float = 1.5,
    max_gap: float = 0.5,
    max_duration: float = 30.0,
    broken_max: float = 0.1,
    languages: set[str] | None = None,
    content_types: set[str] | None = None,
    audio_format: str = "wav",
    dry_run: bool = False,
    discard_reviews: bool = False,
) -> dict[str, int]:
    rows = read_csv(input_metadata)
    previous_rows = (
        read_csv(output_metadata) if output_metadata.exists() and not discard_reviews else []
    )
    by_record: dict[str, list[dict[str, str]]] = defaultdict(list)
    passthrough: list[dict[str, object]] = []
    for row in rows:
        selected = (not languages or row["language"] in languages) and (
            not content_types or row["content_type"] in content_types
        )
        if selected:
            by_record[row["record_id"]].append(row)
        else:
            passthrough.append({**row, "merged_from": row["chunk_id"]})

    output_rows: list[dict[str, object]] = list(passthrough)
    report: list[dict[str, object]] = []
    stats = {
        "input": len(rows),
        "output": 0,
        "merged_groups": 0,
        "dropped": 0,
        "short": 0,
        "needs_review": 0,
    }

    for record_id, record_rows in by_record.items():
        groups, dropped = plan_record(
            record_rows,
            min_duration=min_duration,
            max_gap=max_gap,
            max_duration=max_duration,
            broken_max=broken_max,
        )
        for row in dropped:
            stats["dropped"] += 1
            report.append(
                {
                    "chunk_id": row["chunk_id"],
                    "record_id": record_id,
                    "duration": row["duration"],
                    "action": "dropped_broken_timing",
                    "output_chunk_id": "",
                    "text": row["text"],
                }
            )

        flagged = dropped_neighbours(groups, dropped)
        for group_index, group in enumerate(groups):
            first = group.rows[0]
            if len(group.rows) == 1:
                out = {**first, "merged_from": first["chunk_id"]}
                action = "kept"
            else:
                stats["merged_groups"] += 1
                chunk_dir = (
                    output_dir
                    / first["language"]
                    / first["content_type"]
                    / "merged_chunks"
                    / "chunks"
                )
                chunk_id = merged_chunk_id(group)
                chunk_audio = chunk_dir / f"{chunk_id}.{audio_format}"
                chunk_text = chunk_dir / f"{chunk_id}.txt"
                out = group_row(group, chunk_audio, chunk_text)
                if not dry_run:
                    cut_audio(
                        Path(first["source_audio"]),
                        chunk_audio,
                        start=group.start,
                        end=group.end,
                        audio_format=audio_format,
                    )
                    write_text(chunk_text, str(out["text"]))
                action = "merged"

            if group.duration < min_duration:
                stats["short"] += 1
                note = str(out.get("review_note") or "")
                out["review_note"] = ";".join(filter(None, [note, "short_unmerged"]))
                action = f"{action}_still_short"

            if group_index in flagged:
                stats["needs_review"] += 1
                out["status"] = RecordStatus.NEEDS_REVIEW.value
                notes = [f"neighbour_of_dropped:{chunk_id}" for chunk_id in flagged[group_index]]
                out["review_note"] = ";".join(
                    filter(None, [str(out.get("review_note") or ""), *notes])
                )
                action = f"{action}_needs_review"

            output_rows.append(out)
            for row in group.rows:
                report.append(
                    {
                        "chunk_id": row["chunk_id"],
                        "record_id": record_id,
                        "duration": row["duration"],
                        "action": action,
                        "output_chunk_id": out["chunk_id"],
                        "text": row["text"],
                    }
                )

    stats["reviews_kept"] = keep_reviews(output_rows, previous_rows)
    stats["output"] = len(output_rows)
    if not dry_run:
        write_csv(output_metadata, output_rows, MERGED_COLUMNS)
        if report_path:
            write_csv(report_path, report, REPORT_COLUMNS)
    return stats
