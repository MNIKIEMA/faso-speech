# Extraction Logbook (`src/faso_speech/extraction.py`, `src/faso_speech/parsers/app_builder.py`)

## 2026-12-24 — Fix inline `<span>` word-splitting and strip unpronounced leading item numbers

### Data quirks discovered on `data/processed/metadata.csv` (9,291 rows)

- **Inline `<span>` splitting (526 blocks across all 4 languages)**: `parse_text_blocks()` called `node.get_text(" ", strip=True)`, inserting spaces between inline `<span>` tags inside words (e.g. `'1 C ɛɛ d ɔ ka l a dilikan .'`, `'2 Kʋɩ lg a k ʋɩɩ me'`, `'Naamu ́ !'`, `'Écoutez m on conte !'`, `'2 7 M vãng'`). Meanwhile, plain `node.get_text()` glued words across `<br/>` tags in song stanzas (`Laamɗo<br/>Ko liililoo`).
- **Unpronounced leading item numbers (677 blocks)**: story titles, proverbs, and devinettes start with printed index numbers `1`–`260` (e.g. `moore-devinettes` 292, `fulfulde-proverbes-vol1` 239 including `45Artiiɓe` without a space, `moore-contes` 62, `moore-proverbes-vol1` 41, `dioula-contes` 31, `fulfulde-contes-vol1` 12). Audio spot-checks confirmed these numbers are not spoken.

### Decisions & changes

- Added `extract_node_text()` in `parsers/app_builder.py`: replaces `<br>` with `" "` before `node.get_text()` + whitespace normalization, fixing all 526 split-word / detached-diacritic blocks with 0 glued-word regressions.
- Added `load_text_blocks()` in `extraction.py`: re-parses clean text from archived `app.html` when present while keeping `data/raw_sources/` untouched and preserving `text.csv` language tags.
- Added `strip_leading_item_number()` (`r"^\s*\d+\s*(?=[^\d\s])"`) in `extraction.py`, removing all 677 unpronounced leading numbers (0 language relabel side effects).
- Added `--skip-existing-audio` to `faso-speech extract timed` so text and `metadata.csv` can be refreshed without re-cutting unchanged WAVs.
