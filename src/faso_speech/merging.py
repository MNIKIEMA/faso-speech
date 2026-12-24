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
from itertools import pairwise
from pathlib import Path

from faso_speech.audio import cut_audio
from faso_speech.extraction import METADATA_COLUMNS, read_csv, write_csv, write_text
from faso_speech.models import RecordStatus

MERGED_COLUMNS = [*METADATA_COLUMNS, "merged_from"]
REPORT_COLUMNS = ["chunk_id", "record_id", "duration", "action", "output_chunk_id", "text"]

# IPS Reading App Builder subtracts ~0.25 s from each block's end timestamp to
# leave a brief visual gap between highlighted phrases, collapsing <= 0.25 s
# blocks onto their start timestamp.
IPS_TRIM_GAP_MAX = 0.30

SENTENCE_ENDINGS = (".", "!", "?", "»", '"', "”", ")")
CONTINUATION_ENDINGS = (",", ";")
LEAD_IN_ENDINGS = (",", ";", ":")

STATUS_PRIORITY = (
    RecordStatus.REJECTED.value,
    RecordStatus.TIMING_MISMATCH.value,
    RecordStatus.NEEDS_REVIEW.value,
    RecordStatus.ACCEPTED.value,
    RecordStatus.CANDIDATE.value,
)


@dataclass
class Group:
    rows: list[dict[str, str]] = field(default_factory=list)
    segment: int = 0
    collapsed: bool = False

    @property
    def start(self) -> float:
        return min(float(row["start"]) for row in self.rows)

    @property
    def end(self) -> float:
        return max(float(row["end"]) for row in self.rows)

    @property
    def duration(self) -> float:
        return self.end - self.start

    @property
    def language(self) -> str:
        return self.rows[0]["language"]


def row_duration(row: dict[str, str]) -> float:
    return float(row["end"]) - float(row["start"])


def has_letters(text: str) -> bool:
    return any(character.isalpha() for character in text)


def ends_sentence(text: str) -> bool:
    return text.strip().endswith(SENTENCE_ENDINGS)


def is_continuation(text: str) -> bool:
    return text.strip().endswith(CONTINUATION_ENDINGS)


def is_lead_in(text: str) -> bool:
    return text.strip().endswith(LEAD_IN_ENDINGS)


def drop_reason(row: dict[str, str], *, broken_max: float) -> str | None:
    if row_duration(row) <= broken_max:
        return "dropped_broken_timing"
    if not has_letters(row["text"]):
        return "dropped_punctuation_only"
    return None


def can_join(left: Group, right: Group, *, max_gap: float, max_duration: float) -> bool:
    if left.segment != right.segment:
        return False
    if left.language != right.language:
        return False
    gap = right.start - left.end
    if gap < 0 or gap > max_gap:
        return False
    return max(left.end, right.end) - min(left.start, right.start) <= max_duration


def is_trim_collapsed(
    row: dict[str, str],
    next_row: dict[str, str] | None,
    *,
    broken_max: float,
    trim_gap_max: float = IPS_TRIM_GAP_MAX,
) -> bool:
    """Return True when a <= broken_max block with letters was collapsed by IPS's 0.25 s end-trim."""
    if next_row is None or not has_letters(row["text"]):
        return False
    if row["language"] != next_row["language"]:
        return False
    start = float(row["start"])
    end = float(row["end"])
    next_start = float(next_row["start"])
    if end - start > broken_max:
        return False
    gap = next_start - end
    return 0 < gap <= trim_gap_max and next_start - start > broken_max


def plan_record(
    rows: list[dict[str, str]],
    *,
    min_duration: float,
    max_gap: float,
    max_duration: float,
    broken_max: float,
    selected_ids: set[str] | None = None,
) -> tuple[list[Group], list[dict[str, str]]]:
    """Return (groups, dropped_rows) for the chunks of one record."""
    ordered = sorted(rows, key=lambda row: float(row["start"]))
    dropped: list[dict[str, str]] = []
    singles: list[Group] = []
    segment = 0
    for index, row in enumerate(ordered):
        if selected_ids is not None and row["chunk_id"] not in selected_ids:
            segment += 1
            continue
        reason = drop_reason(row, broken_max=broken_max)
        if reason is not None:
            next_row = ordered[index + 1] if index + 1 < len(ordered) else None
            next_selected = (
                next_row is not None
                and (selected_ids is None or next_row["chunk_id"] in selected_ids)
                and drop_reason(next_row, broken_max=broken_max) != "dropped_punctuation_only"
            )
            if (
                reason == "dropped_broken_timing"
                and next_selected
                and is_trim_collapsed(row, next_row, broken_max=broken_max)
            ):
                singles.append(Group([row], segment=segment, collapsed=True))
                continue
            dropped.append(row)
            segment += 1
            continue
        singles.append(Group([row], segment=segment))

    # Pass 0 (trim-collapsed blocks): a short spoken block whose end was
    # collapsed by IPS's ~0.25 s end-trim sits in a zero-pause cluster, so its
    # own audio is in [cur.start, next.start] and the preceding 0.25 s gap may
    # hold the clipped tail of prev. Absorb it together with prev and next when
    # max_duration allows; otherwise pair it with next, or fall back to dropping.
    absorbed: list[Group] = []
    index = 0
    while index < len(singles):
        group = singles[index]
        if not group.collapsed:
            absorbed.append(group)
            index += 1
            continue

        # Collect any consecutive collapsed blocks plus the following normal block.
        end_index = index + 1
        while end_index < len(singles) and singles[end_index].collapsed:
            end_index += 1
        if end_index >= len(singles):
            for collapsed_group in singles[index:end_index]:
                dropped.append(collapsed_group.rows[0])
            index = end_index
            continue

        chain = singles[index : end_index + 1]
        if all(
            can_join(left, right, max_gap=max_gap, max_duration=max_duration)
            for left, right in pairwise(chain)
        ) and (chain[-1].end - chain[0].start <= max_duration):
            combined = Group(
                [row for item in chain for row in item.rows],
                segment=group.segment,
            )
            if absorbed and can_join(
                absorbed[-1], combined, max_gap=max_gap, max_duration=max_duration
            ):
                absorbed[-1].rows.extend(combined.rows)
            else:
                absorbed.append(combined)
            index = end_index + 1
        else:
            dropped.append(group.rows[0])
            for later in singles[index + 1 :]:
                later.segment += 1
            index += 1

    # Pass 1 (closing clauses): when a short block ends a sentence and either
    # completes an unfinished previous clause (ending in "," or ";") or sits
    # right before a lead-in block (ending in ",", ";" or ":"), attach it
    # backward so we don't split two sentences.
    closing_pass: list[Group] = []
    for index, group in enumerate(absorbed):
        next_is_lead_in = (
            index + 1 < len(absorbed)
            and can_join(group, absorbed[index + 1], max_gap=max_gap, max_duration=max_duration)
            and is_lead_in(absorbed[index + 1].rows[-1]["text"])
        )
        if (
            closing_pass
            and group.duration < min_duration
            and ends_sentence(group.rows[-1]["text"])
            and can_join(closing_pass[-1], group, max_gap=max_gap, max_duration=max_duration)
            and (is_continuation(closing_pass[-1].rows[-1]["text"]) or next_is_lead_in)
        ):
            closing_pass[-1].rows.extend(group.rows)
            while (
                len(closing_pass) >= 2
                and closing_pass[-1].duration < min_duration
                and can_join(
                    closing_pass[-2], closing_pass[-1], max_gap=max_gap, max_duration=max_duration
                )
                and is_continuation(closing_pass[-2].rows[-1]["text"])
            ):
                tail = closing_pass.pop()
                closing_pass[-1].rows.extend(tail.rows)
        else:
            closing_pass.append(group)

    # Pass 2 (forward): grow each remaining short group with the following blocks.
    groups: list[Group] = []
    for group in closing_pass:
        if (
            groups
            and groups[-1].duration < min_duration
            and can_join(groups[-1], group, max_gap=max_gap, max_duration=max_duration)
        ):
            groups[-1].rows.extend(group.rows)
        else:
            groups.append(group)

    # Pass 3 (backward fallback): a group that is still short (end of record,
    # language change, barrier or long gap after it) joins the previous group
    # when possible.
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


def overlapping_groups(groups: list[Group]) -> dict[int, list[str]]:
    """Map group index -> chunk ids of other groups whose timing overlaps it."""
    flagged: dict[int, list[str]] = defaultdict(list)
    for i, left in enumerate(groups):
        for j in range(i + 1, len(groups)):
            right = groups[j]
            if right.start >= left.end:
                break
            flagged[i].append(merged_chunk_id(right))
            flagged[j].append(merged_chunk_id(left))
    return flagged


# Statuses and note prefixes this step (or extraction) sets on its own. Anything
# else in an existing metadata_merged.csv came from a reviewer.
AUTO_STATUSES = {RecordStatus.CANDIDATE.value, RecordStatus.NEEDS_REVIEW.value, ""}
AUTO_NOTE_PREFIXES = (
    "language_reclassified:",
    "short_unmerged",
    "neighbour_of_dropped:",
    "overlapping_timing:",
)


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


def group_status(rows: list[dict[str, str]]) -> str:
    statuses = {row.get("status", "") for row in rows}
    for status in STATUS_PRIORITY:
        if status in statuses:
            return status
    return rows[0].get("status", "")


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
            "status": group_status(group.rows),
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
    all_by_record: dict[str, list[dict[str, str]]] = defaultdict(list)
    selected_by_record: dict[str, set[str]] = defaultdict(set)
    passthrough: list[dict[str, object]] = []
    for row in rows:
        all_by_record[row["record_id"]].append(row)
        selected = (not languages or row["language"] in languages) and (
            not content_types or row["content_type"] in content_types
        )
        if selected:
            selected_by_record[row["record_id"]].add(row["chunk_id"])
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

    for record_id, selected_ids in selected_by_record.items():
        record_rows = all_by_record[record_id]
        groups, dropped = plan_record(
            record_rows,
            min_duration=min_duration,
            max_gap=max_gap,
            max_duration=max_duration,
            broken_max=broken_max,
            selected_ids=selected_ids if len(selected_ids) < len(record_rows) else None,
        )
        for row in dropped:
            stats["dropped"] += 1
            action = drop_reason(row, broken_max=broken_max) or "dropped_broken_timing"
            report.append(
                {
                    "chunk_id": row["chunk_id"],
                    "record_id": record_id,
                    "duration": row["duration"],
                    "action": action,
                    "output_chunk_id": "",
                    "text": row["text"],
                }
            )

        flagged_dropped = dropped_neighbours(groups, dropped)
        flagged_overlaps = overlapping_groups(groups)
        for group_index, group in enumerate(groups):
            first = group.rows[0]
            out: dict[str, object]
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

            review_notes: list[str] = []
            if group_index in flagged_dropped:
                review_notes.extend(
                    f"neighbour_of_dropped:{cid}" for cid in flagged_dropped[group_index]
                )
            if group_index in flagged_overlaps:
                review_notes.extend(
                    f"overlapping_timing:{cid}" for cid in flagged_overlaps[group_index]
                )
            if review_notes:
                stats["needs_review"] += 1
                out["status"] = RecordStatus.NEEDS_REVIEW.value
                out["review_note"] = ";".join(
                    dict.fromkeys(filter(None, [str(out.get("review_note") or ""), *review_notes]))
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
