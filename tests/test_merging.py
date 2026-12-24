from pathlib import Path

from faso_speech.extraction import METADATA_COLUMNS, write_csv
from faso_speech.merging import (
    Group,
    drop_reason,
    dropped_neighbours,
    group_status,
    keep_reviews,
    merge_short_chunks,
    merged_chunk_id,
    overlapping_groups,
    plan_record,
)


def chunk(label, start, end, text="x", language="moore", record="rec", status="candidate"):
    return {
        "chunk_id": f"{record}_{label}",
        "record_id": record,
        "label": label,
        "start": str(start),
        "end": str(end),
        "duration": str(round(end - start, 3)),
        "language": language,
        "text": text,
        "status": status,
        "review_note": "",
    }


def plan(
    rows: list[dict[str, str]],
    *,
    min_duration: float = 1.5,
    max_gap: float = 0.5,
    max_duration: float = 30.0,
    broken_max: float = 0.1,
    selected_ids: set[str] | None = None,
):
    return plan_record(
        rows,
        min_duration=min_duration,
        max_gap=max_gap,
        max_duration=max_duration,
        broken_max=broken_max,
        selected_ids=selected_ids,
    )


def labels(groups):
    return [[row["label"] for row in group.rows] for group in groups]


def test_short_lead_in_merges_with_following_quote():
    rows = [
        chunk("1l", 54.64, 60.11),
        chunk("1m", 60.36, 61.57, "Tɩ biigã leok-a :"),
        chunk("1n", 61.82, 68.51),
    ]
    groups, dropped = plan(rows)
    assert labels(groups) == [["1l"], ["1m", "1n"]]
    assert dropped == []
    assert merged_chunk_id(groups[1]) == "rec_1m-1n"


def test_several_short_blocks_accumulate_until_min_duration():
    rows = [chunk("a", 0.0, 0.6), chunk("b", 0.8, 1.4), chunk("c", 1.6, 2.4), chunk("d", 2.6, 9)]
    groups, _ = plan(rows)
    assert labels(groups) == [["a", "b", "c"], ["d"]]


def test_short_last_block_joins_previous():
    rows = [chunk("a", 0.0, 5.0), chunk("b", 5.2, 6.0)]
    groups, _ = plan(rows)
    assert labels(groups) == [["a", "b"]]


def test_does_not_merge_across_language_or_long_gap():
    rows = [
        chunk("a", 0.0, 0.8, language="moore"),
        chunk("b", 1.0, 5.0, language="french"),
        chunk("c", 9.0, 9.8, language="french"),
    ]
    groups, _ = plan(rows)
    assert labels(groups) == [["a"], ["b"], ["c"]]


def test_broken_timings_are_dropped():
    rows = [chunk("a", 0.0, 3.0), chunk("b", 3.0, 3.0, "."), chunk("c", 3.2, 6.0)]
    groups, dropped = plan(rows)
    assert labels(groups) == [["a"], ["c"]]
    assert [row["label"] for row in dropped] == ["b"]


def test_neighbours_of_dropped_text_are_flagged_but_not_of_stray_dots():
    rows = [
        chunk("a", 0.0, 3.0),
        # Genuinely broken timing: even restored to next_start (3.33 - 3.25 = 0.08 s <= 0.1 s).
        chunk("b", 3.25, 3.25, "Hey!"),
        chunk("c", 3.33, 6.0),
        chunk("d", 6.25, 6.25, "."),
    ]
    groups, dropped = plan(rows)
    assert labels(groups) == [["a"], ["c"]]
    assert dropped_neighbours(groups, dropped) == {0: ["rec_b"], 1: ["rec_b"]}


def test_trim_collapsed_block_is_absorbed_with_neighbours():
    rows = [
        chunk("1ee", 357.3, 361.31, "Yɩɩ woto tɩ soaamb le saad ne weoogã bal põe,"),
        chunk("1ef", 361.56, 361.56, "põe,"),
        chunk("1eg", 361.8, 362.13, "põe,"),
        chunk("1eh", 362.38, 363.83, "t’a toog kaẽ ye."),
    ]
    groups, dropped = plan(rows)
    assert dropped == []
    assert labels(groups) == [["1ee", "1ef", "1eg", "1eh"]]
    assert round(groups[0].duration, 2) == 6.53


def test_trim_collapsed_first_block_absorbs_following_block():
    rows = [
        chunk("1a", 0.0, 0.0, "Kuse teewu"),
        chunk("1b", 0.24, 2.13, "Sukaaɓe gooɗom, ɗiɗo."),
    ]
    groups, dropped = plan(rows)
    assert dropped == []
    assert labels(groups) == [["1a", "1b"]]
    assert groups[0].start == 0.0
    assert groups[0].end == 2.13


def test_trim_collapsed_block_falls_back_to_drop_when_next_exceeds_max_duration():
    rows = [
        chunk("a", 0.0, 3.0, "Previous sentence."),
        chunk("b", 3.25, 3.25, "Hey!"),
        chunk("c", 3.5, 33.4, "Very long next block."),
    ]
    groups, dropped = plan(rows)
    assert labels(groups) == [["a"], ["c"]]
    assert [row["label"] for row in dropped] == ["b"]
    assert dropped_neighbours(groups, dropped) == {0: ["rec_b"], 1: ["rec_b"]}


def test_keep_reviews_carries_reviewer_decisions_but_recomputes_auto_flags():
    output_rows: list[dict[str, object]] = [
        {"chunk_id": "a", "status": "needs_review", "review_note": "neighbour_of_dropped:x"},
        {"chunk_id": "b", "status": "candidate", "review_note": ""},
        {"chunk_id": "c", "status": "candidate", "review_note": ""},
        {"chunk_id": "new", "status": "candidate", "review_note": ""},
    ]
    previous_rows = [
        {"chunk_id": "a", "status": "accepted", "review_note": "neighbour_of_dropped:x;heard it"},
        # Auto flag from an earlier run that no longer applies: not carried.
        {"chunk_id": "b", "status": "needs_review", "review_note": "neighbour_of_dropped:old"},
        {"chunk_id": "c", "status": "candidate", "review_note": "check tone"},
        {"chunk_id": "gone", "status": "rejected", "review_note": ""},
    ]

    assert keep_reviews(output_rows, previous_rows) == 2
    assert output_rows[0] == {
        "chunk_id": "a",
        "status": "accepted",
        "review_note": "neighbour_of_dropped:x;heard it",
    }
    assert output_rows[1]["status"] == "candidate"
    assert output_rows[1]["review_note"] == ""
    assert output_rows[2] == {"chunk_id": "c", "status": "candidate", "review_note": "check tone"}
    assert output_rows[3]["status"] == "candidate"


def test_does_not_merge_across_dropped_block():
    rows = [
        chunk("1fl", 544.6, 545.23, "Fowru men moosi de wi'i:"),
        # Genuinely broken (545.56 - 545.48 = 0.08 s <= 0.1 s), even though
        # 545.56 - 545.23 = 0.33 s <= max_gap.
        chunk("1fm", 545.48, 545.48, '"Waɗii ko janninii!'),
        chunk("1fn", 545.56, 546.8, "A anndi kaa to tati,"),
        chunk("1fo", 547.05, 550.0, "to artortoɗen."),
    ]
    groups, dropped = plan(rows)
    assert labels(groups) == [["1fl"], ["1fn", "1fo"]]
    assert [row["label"] for row in dropped] == ["1fm"]
    assert dropped_neighbours(groups, dropped) == {0: ["rec_1fm"], 1: ["rec_1fm"]}


def test_punctuation_only_blocks_are_dropped_and_act_as_barriers():
    rows = [
        chunk("a", 0.0, 0.8, "First clause,"),
        chunk("b", 0.9, 1.3, "»."),
        chunk("c", 1.35, 2.1, "Second clause."),
        chunk("d", 3.0, 13.0, "."),
    ]
    groups, dropped = plan(rows)
    assert labels(groups) == [["a"], ["c"]]
    assert [row["label"] for row in dropped] == ["b", "d"]
    assert [drop_reason(row, broken_max=0.1) for row in dropped] == [
        "dropped_punctuation_only",
        "dropped_punctuation_only",
    ]
    assert dropped_neighbours(groups, dropped) == {}


def test_overlapping_timings_are_not_merged_and_are_flagged():
    rows = [
        chunk("1ax", 190.4, 200.4, "Long overlapping block."),
        chunk("1ay", 190.4, 191.11, "Short nested block."),
        chunk("1az", 191.36, 196.23, "Next nested block."),
        chunk("1ba", 196.48, 207.23, "Tail overlapping block."),
    ]
    groups, dropped = plan(rows)
    assert dropped == []
    assert labels(groups) == [["1ax"], ["1ay", "1az"], ["1ba"]]
    assert groups[0].end == 200.4
    assert overlapping_groups(groups) == {
        0: ["rec_1ay-1az", "rec_1ba"],
        1: ["rec_1ax"],
        2: ["rec_1ax"],
    }


def test_overlapping_short_block_cannot_shrink_previous_group_in_backward_pass():
    rows = [
        chunk("1ax", 190.4, 200.4, "Long overlapping block,"),
        chunk("1ay", 190.4, 191.11, "short nested tail."),
    ]
    groups, _ = plan(rows)
    assert labels(groups) == [["1ax"], ["1ay"]]
    assert groups[0].duration == 10.0
    assert Group(rows).end == 200.4


def test_closing_clause_merges_backward_instead_of_splitting_sentences():
    rows = [
        chunk("1ce", 10.0, 13.0, "a reega kamaanã n wãbe,"),
        chunk("1cf", 13.25, 14.1, "la a gũsi."),
        chunk("1cg", 14.35, 18.0, "Pʋg-yãan-sõyã sẽn paam t’a Yamne gũsã,"),
    ]
    groups, _ = plan(rows)
    assert labels(groups) == [["1ce", "1cf"], ["1cg"]]


def test_completed_sentence_before_lead_in_merges_backward():
    rows = [
        chunk("6d", 133.02, 136.75, "C’est bien mais n’attrape pas mon bras !", language="french"),
        chunk("6e", 137.0, 138.29, "C’est encore mieux).", language="french"),
        chunk("6f", 138.54, 139.71, "Autrement dit,", language="french"),
        chunk("6g", 139.96, 142.75, "mieux vaut prévenir que guérir.", language="french"),
    ]
    groups, _ = plan(rows)
    assert labels(groups) == [["6d", "6e"], ["6f", "6g"]]


def test_quote_opening_after_colon_still_merges_forward_with_quote():
    rows = [
        chunk("1l", 10.0, 13.0, "Naab keoog neb a yiibã woto:"),
        chunk("1m", 13.25, 14.0, "- Haya!"),
        chunk("1n", 14.25, 17.0, "Maan-y gũusg hal wʋsgo."),
    ]
    groups, _ = plan(rows)
    assert labels(groups) == [["1l"], ["1m", "1n"]]


def test_language_filter_preserves_other_language_as_merge_barrier(tmp_path: Path):
    def full_row(
        label: str, start: float, end: float, language: str, text: str
    ) -> dict[str, object]:
        row: dict[str, object] = {column: "" for column in METADATA_COLUMNS}
        row.update(
            {
                "chunk_id": f"rec_{label}",
                "record_id": "rec",
                "language": language,
                "content_type": "contes",
                "label": label,
                "start": start,
                "end": end,
                "duration": round(end - start, 3),
                "text": text,
                "status": "candidate",
            }
        )
        return row

    input_csv = tmp_path / "metadata.csv"
    output_csv = tmp_path / "metadata_merged.csv"
    write_csv(
        input_csv,
        [
            full_row("a", 0.0, 0.8, "moore", "Short moore one"),
            full_row("b", 0.85, 1.05, "french", "Oui"),
            full_row("c", 1.1, 2.8, "moore", "Second moore block"),
        ],
        METADATA_COLUMNS,
    )

    stats = merge_short_chunks(
        input_metadata=input_csv,
        output_metadata=output_csv,
        output_dir=tmp_path,
        languages={"moore"},
        dry_run=True,
    )
    assert stats["merged_groups"] == 0
    assert stats["short"] == 1
    assert stats["output"] == 3


def test_group_status_and_overlap_auto_note_recomputation():
    rows = [
        chunk("a", 0.0, 0.8, status="candidate"),
        chunk("b", 1.0, 3.0, status="needs_review"),
    ]
    assert group_status(rows) == "needs_review"

    output_rows: list[dict[str, object]] = [
        {"chunk_id": "a", "status": "candidate", "review_note": ""},
    ]
    previous_rows = [
        {"chunk_id": "a", "status": "needs_review", "review_note": "overlapping_timing:b"},
    ]
    assert keep_reviews(output_rows, previous_rows) == 0
    assert output_rows[0]["status"] == "candidate"
    assert output_rows[0]["review_note"] == ""
