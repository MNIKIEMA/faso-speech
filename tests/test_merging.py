import struct
import wave
from pathlib import Path

from faso_speech.extraction import METADATA_COLUMNS, write_csv
from faso_speech.merging import (
    Group,
    credit_neighbours,
    detect_silent_bookends,
    drop_reason,
    dropped_neighbours,
    group_status,
    keep_reviews,
    merge_short_chunks,
    merged_chunk_id,
    opening_review_notes,
    overlapping_groups,
    plan_record,
    read_html_block_classes,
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


def _write_test_wav(path: Path, amplitude: int, duration_seconds: float = 0.2) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame_count = int(16000 * duration_seconds)
    samples = struct.pack(f"<{frame_count}h", *([amplitude] * frame_count))
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(16000)
        wav_file.writeframes(samples)


def test_silent_opening_title_is_dropped_instead_of_merging(tmp_path: Path):
    silent_wav = tmp_path / "1a.wav"
    loud_1b = tmp_path / "1b.wav"
    loud_1c = tmp_path / "1c.wav"
    _write_test_wav(silent_wav, amplitude=50)
    _write_test_wav(loud_1b, amplitude=5000)
    _write_test_wav(loud_1c, amplitude=5000)

    rows = [
        {
            **chunk("1a", 0.0, 0.71, "Sisɛ ́ ni Búntenin", language="dioula"),
            "chunk_audio": str(silent_wav),
        },
        {**chunk("1b", 0.96, 1.31, "N síírìn !", language="dioula"), "chunk_audio": str(loud_1b)},
        {**chunk("1c", 1.56, 2.59, "n síírìn !", language="dioula"), "chunk_audio": str(loud_1c)},
    ]
    silent_ids = detect_silent_bookends(rows, block_classes={}, min_duration=1.5)
    assert silent_ids == {"rec_1a"}

    groups, dropped = plan_record(
        rows,
        min_duration=1.5,
        max_gap=0.5,
        max_duration=30.0,
        broken_max=0.1,
        silent_chunk_ids=silent_ids,
    )
    assert labels(groups) == [["1b", "1c"]]
    assert [row["label"] for row in dropped] == ["1a"]
    assert dropped_neighbours(groups, dropped, skip_chunk_ids={"rec_1a"}) == {}


def test_credit_blocks_are_dropped_and_non_silent_credit_flags_previous(tmp_path: Path):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    source_audio = raw_dir / "audio.mp3"
    source_audio.write_bytes(b"")
    (raw_dir / "app.html").write_text(
        '<div class="p_contetitre"><div class="txs" id="T1a">Jaadiraaɓe</div></div>'
        '<div class="p_contetexte"><div class="txs" id="T1b">Sukaaɓe ɗiɗo.</div></div>'
        '<div class="p_Conteur"><div class="txs" id="T1c">Tijjaani Ba</div></div>',
        encoding="utf-8",
    )
    wav_1a = tmp_path / "1a.wav"
    wav_1b = tmp_path / "1b.wav"
    wav_1c = tmp_path / "1c.wav"
    _write_test_wav(wav_1a, amplitude=4000)
    _write_test_wav(wav_1b, amplitude=4000)
    _write_test_wav(wav_1c, amplitude=2500)

    rows = [
        {
            **chunk("1a", 0.0, 0.91, "Jaadiraaɓe", language="fulfulde"),
            "source_audio": str(source_audio),
            "chunk_audio": str(wav_1a),
        },
        {
            **chunk("1b", 1.16, 4.79, "Sukaaɓe ɗiɗo.", language="fulfulde"),
            "source_audio": str(source_audio),
            "chunk_audio": str(wav_1b),
        },
        {
            **chunk("1c", 5.04, 6.2, "Tijjaani Ba", language="fulfulde"),
            "source_audio": str(source_audio),
            "chunk_audio": str(wav_1c),
        },
    ]
    classes = read_html_block_classes(rows)
    assert classes == {"1a": {"p_contetitre"}, "1b": {"p_contetexte"}, "1c": {"p_Conteur"}}

    silent_ids = detect_silent_bookends(rows, block_classes=classes, min_duration=1.5)
    assert silent_ids == set()

    groups, dropped = plan_record(
        rows,
        min_duration=1.5,
        max_gap=0.5,
        max_duration=30.0,
        broken_max=0.1,
        block_classes=classes,
        silent_chunk_ids=silent_ids,
    )
    assert labels(groups) == [["1a", "1b"]]
    assert [row["label"] for row in dropped] == ["1c"]
    assert credit_neighbours(
        groups, dropped, block_classes=classes, silent_chunk_ids=silent_ids
    ) == {0: ["rec_1c"]}
    assert opening_review_notes(
        groups[0],
        first_chunk_id="rec_1a",
        block_classes=classes,
        silent_chunk_ids=silent_ids,
    ) == ["title_merged:rec_1a"]


def test_silent_opening_with_terminal_punctuation_flags_merged_group(tmp_path: Path):
    silent_wav = tmp_path / "1a.wav"
    loud_wav = tmp_path / "1b.wav"
    _write_test_wav(silent_wav, amplitude=50)
    _write_test_wav(loud_wav, amplitude=5000)

    rows = [
        {**chunk("1a", 0.0, 0.35, "Nsiirin !", language="dioula"), "chunk_audio": str(silent_wav)},
        {**chunk("1b", 0.6, 4.01, "nsiirin !", language="dioula"), "chunk_audio": str(loud_wav)},
    ]
    silent_ids = detect_silent_bookends(rows, block_classes={}, min_duration=1.5)
    groups, dropped = plan_record(
        rows,
        min_duration=1.5,
        max_gap=0.5,
        max_duration=30.0,
        broken_max=0.1,
        silent_chunk_ids=silent_ids,
    )
    assert dropped == []
    assert labels(groups) == [["1a", "1b"]]
    assert opening_review_notes(
        groups[0],
        first_chunk_id="rec_1a",
        block_classes={},
        silent_chunk_ids=silent_ids,
    ) == ["silent_opening_merged:rec_1a"]
