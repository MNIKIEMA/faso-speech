from faso_speech.merging import merged_chunk_id, plan_record


def chunk(label, start, end, text="x", language="moore", record="rec"):
    return {
        "chunk_id": f"{record}_{label}",
        "record_id": record,
        "label": label,
        "start": str(start),
        "end": str(end),
        "duration": str(round(end - start, 3)),
        "language": language,
        "text": text,
        "review_note": "",
    }


def plan(rows, **kwargs):
    options = {"min_duration": 1.5, "max_gap": 0.5, "max_duration": 30.0, "broken_max": 0.1}
    options.update(kwargs)
    return plan_record(rows, **options)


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
    from faso_speech.merging import dropped_neighbours

    rows = [
        chunk("a", 0.0, 3.0),
        chunk("b", 3.25, 3.25, "Hey!"),
        chunk("c", 3.5, 6.0),
        chunk("d", 6.25, 6.25, "."),
    ]
    groups, dropped = plan(rows)
    assert labels(groups) == [["a"], ["c"]]
    assert dropped_neighbours(groups, dropped) == {0: ["rec_b"], 1: ["rec_b"]}


def test_keep_reviews_carries_reviewer_decisions_but_recomputes_auto_flags():
    from faso_speech.merging import keep_reviews

    output_rows = [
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
