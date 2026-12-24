# Extraction Logbook (`src/faso_speech/extraction.py`, `src/faso_speech/audio.py`, `src/faso_speech/parsers/app_builder.py`)

## 2026-12-24 (2) — Fix FFmpeg input-seek onset clipping in `cut_audio()`

### Data quirk discovered across 1,472 local WAVs (103 source MP3s)

- `cut_audio()` in `src/faso_speech/audio.py` placed `-ss` before `-i` (fast input seeking) when slicing archived MP3s. On 1,472 clips (`1,310` `timed_chunks` and `162` `merged_chunks` across Mooré, Dioula, and Fulfuldé), MP3 input-seek priming/frame drift zeroed out or silenced the opening ~20–83 ms of each clip (median leading `< 200` amplitude window `54.94 ms`, `1,472/1,472` clips `>= 20 ms`).

### Decisions & changes

- Moved `-ss` after `-i` in `cut_audio()` (`ffmpeg ... -i <src> -ss <start> -t <duration> ...`) so FFmpeg decodes from the start and performs sample-accurate output seeking.
- Added mocked regression tests in `tests/test_audio.py` verifying `-ss` follows `-i` and checking padding/format flags without shelling out to `ffmpeg`.
- Regenerated all 1,472 affected local WAVs in place from immutable `data/raw_sources/` MP3s using original `start`/`end` from `data/processed/metadata_merged.csv` (grouped single decode per source to 16 kHz mono s16le PCM, exact sample slicing verified bit-for-bit identical to output-seek `cut_audio()`, atomic file replacement). All 1,472 WAVs changed (`0.000000 s` max duration delta, `0` clips with 20 ms leading zeros, median leading quiet time `54.94 ms -> 0.00 ms`, `quiet >= 20 ms`: `1,472 -> 15`). All CSVs and non-targeted WAVs remain byte-for-byte unchanged.

## 2026-12-24 — Fix inline `<span>` word-splitting and strip unpronounced leading item numbers

### Data quirks discovered on `data/processed/metadata.csv` (9,291 rows)

- **Inline `<span>` splitting (526 blocks across all 4 languages)**: `parse_text_blocks()` called `node.get_text(" ", strip=True)`, inserting spaces between inline `<span>` tags inside words (e.g. `'1 C ɛɛ d ɔ ka l a dilikan .'`, `'2 Kʋɩ lg a k ʋɩɩ me'`, `'Naamu ́ !'`, `'Écoutez m on conte !'`, `'2 7 M vãng'`). Meanwhile, plain `node.get_text()` glued words across `<br/>` tags in song stanzas (`Laamɗo<br/>Ko liililoo`).
- **Unpronounced leading item numbers (677 blocks)**: story titles, proverbs, and devinettes start with printed index numbers `1`–`260` (e.g. `moore-devinettes` 292, `fulfulde-proverbes-vol1` 239 including `45Artiiɓe` without a space, `moore-contes` 62, `moore-proverbes-vol1` 41, `dioula-contes` 31, `fulfulde-contes-vol1` 12). Audio spot-checks confirmed these numbers are not spoken.

### Decisions & changes

- Added `extract_node_text()` in `parsers/app_builder.py`: replaces `<br>` with `" "` before `node.get_text()` + whitespace normalization, fixing all 526 split-word / detached-diacritic blocks with 0 glued-word regressions.
- Added `load_text_blocks()` in `extraction.py`: re-parses clean text from archived `app.html` when present while keeping `data/raw_sources/` untouched and preserving `text.csv` language tags.
- Added `strip_leading_item_number()` (`r"^\s*\d+\s*(?=[^\d\s])"`) in `extraction.py`, removing all 677 unpronounced leading numbers (0 language relabel side effects).
- Added `--skip-existing-audio` to `faso-speech extract timed` so text and `metadata.csv` can be refreshed without re-cutting unchanged WAVs.
