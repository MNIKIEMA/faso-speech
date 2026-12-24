# Merging Logbook (`src/faso_speech/merging.py`)

## 2026-12-24 (2) — Absorb IPS 0.25 s trim-collapsed blocks instead of dropping them

### Data quirk discovered by listening to `moore-contes-vol3-05-B005-001_135_1ee` / `1ef` / `1eg`

- Across all 11 catalogs, Reading App Builder (`app.html`) systematically subtracts `0.25 s` from every block's `end` timestamp (`end = max(start, next_start - 0.25)`), leaving a `0.25 s` gap in 99.8% of consecutive pairs.
- When a speaker speaks without a `>= 0.25 s` pause (e.g. rapid repeated ideophones `"põe, põe, põe,"` in `vol3-05`, `"pidim, pidim, pidim"` in `vol3-05`, `"kẽo, kẽo, kẽo"` in `vol3-12`, or `"Hey! Poolel wartu nih."` in `fulfulde-contes-vol2-04`), that `-0.25 s` trim clips the tail of the preceding block (`1ee`'s `"põe,"` sat inside `[361.31, 361.56]`) and collapses any `<= 0.25 s` block (`1ef`, `1ai`, `1bp`, ...) to `0.00–0.07 s`.
- Acoustic RMS profiling across the `0.25 s` gaps showed that blindly extending every block's `end` to `next_start` is unsafe (e.g. in `dioula-contes-vol1`, some next-block onsets start inside the last 50–150 ms of the gap).

### Decision & change

- Added **Pass 0** in `plan_record()` using `is_trim_collapsed()` (`0 < next_start - end <= 0.30` and `next_start - start > broken_max`, same language, has letters).
- Trim-collapsed blocks are absorbed together with their preceding and following same-language neighbours (`prev + collapsed + next`, or `collapsed + next` if `prev` doesn't exist or would exceed `max_duration`), so the merged audio bridges both `0.25 s` gaps cleanly without losing words or clipping tails.
- Blocks that remain genuinely broken (`next_start - start <= broken_max`, e.g. `fulfulde-contes-vol1-07` `1fm` at `0.08 s`, or huge gap like `moore-devinettes-10` `1o` at `11.04 s`) are still dropped as barriers and flag both neighbours `needs_review`.
- Recovers 16 / 18 previously dropped real-text blocks; `needs_review` drops from `36` to `7` (`4` from the 2 genuinely broken blocks + `3` overlapping timings).

## 2026-12-24 — Harden merge barriers, overlap handling, punctuation-only drops, and closing-clause direction

### Data quirks discovered on `data/processed/metadata.csv` (9,291 rows)

- **IPS inter-block gaps are almost always 0.25 s** (8,979 consecutive same-language pairs). Removing a 0.0 s dropped block before grouping left a ~0.49 s gap (`<= max_gap=0.5`), allowing neighbours to merge *over* the dropped block (`fulfulde-contes-vol1-09-B009-001_034_1ah-1aj` spanned dropped `1ai` `'"Tati,'`, silently losing its text from the transcript while keeping its audio).
- **Overlapping source timings exist**: in `fulfulde-contes-vol2-02-B002-001`, `1ax` (`190.4–200.4`, default 10.0 s end) overlaps `1ay` (`190.4–191.11`), `1az` (`191.36–196.23`), and `1ba` (`196.48–207.23`). Because `can_join()` allowed `gap < 0` and `Group.end` used `rows[-1]["end"]`, a backward merge into an overlapping block could truncate `Group.end`.
- **23 punctuation-only blocks exceed `broken_max=0.1 s`**: seventeen 10.0 s trailing `"."` blocks in `moore-devinettes`, one 0.47 s trailing `"."` in `moore-contes-vol5-53` (previously merged backward into `"...taaba. ."`), and five mid-record `"»"` / `"»,"` / `"»."` / `":"` blocks (0.91–2.61 s).
- **Forward-only merging split sentences on closing clauses**: 163 short blocks ended with sentence-terminal punctuation (`.`, `!`, `?`, `»`, `"`, `”`, `)`) right after a continuation block ending in `,` or `;` (e.g. `"a reega kamaanã n wãbe,"` + `"la a gũsi."`), and 39 sat right before a lead-in ending in `,`, `;`, or `:` (e.g. `6e` `"C’est encore mieux)."` before `6f` `"Autrement dit,"`).
- **Segment CSVs for merged chunks**: `preprocess segments` must be rerun against `metadata_merged.csv` (`--metadata data/processed/metadata_merged.csv`) so newly created `merged_chunks` get `.segments.csv` files before HF export.

### Decisions & changes

- **Hard merge barriers via `Group.segment`**: dropped rows (broken timings and punctuation-only blocks) and unselected rows (when filtering by `--language` / `--content-type`) increment `segment`, preventing any merge across them.
- **Drop punctuation-only blocks regardless of duration**: `drop_reason()` classifies `duration <= broken_max` as `dropped_broken_timing` and non-alpha text as `dropped_punctuation_only` (barrier, no neighbour `needs_review` flag since no spoken words are missing).
- **Guard overlaps & flag them**: `can_join()` rejects `gap < 0`; `Group.start` / `Group.end` use `min` / `max`; `overlapping_groups()` flags every overlapping group as `needs_review` with `overlapping_timing:<chunk_id>` (added to `AUTO_NOTE_PREFIXES`).
- **Three-pass punctuation-aware grouping**: Pass 1 attaches short sentence-ending blocks backward when preceded by `,`/`;` or followed by a joinable lead-in (`,`/`;`/`:`), while keeping quote openings after `:` merged forward with their quote; Pass 2 merges remaining short blocks forward; Pass 3 merges leftover short blocks backward.
- **Preserve non-candidate statuses in `group_row()`** via `group_status()` priority order instead of reading only `rows[0]["status"]`.
