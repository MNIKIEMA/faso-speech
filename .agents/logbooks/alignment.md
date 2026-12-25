# Alignment logbook

CTC forced alignment and timing-drift detection (`src/faso_speech/alignment.py`,
`faso-speech preprocess align`, `faso-speech preprocess realign`).

## How alignment works and computed scores

### Alignment pass (`EasyAlignerCTCBackend`)

1. **Audio slicing & resampling**:
   - `--mode record` (default): slices each archived `source_audio` around
     `[min_start - 5.0 s, max_end + 5.0 s]` via FFmpeg output seek (`16 kHz` mono)
     and aligns all chronologically ordered blocks of the record together (including
     interleaved French rows) with leading/trailing wildcards.
   - `--mode chunk`: aligns each individual `chunk_audio` WAV with wildcards enabled
     (useful with `--only-zero-speech` to locate speech spans inside music-padded clips).
2. **Windowed CTC emissions**: audio is split into unpadded `30 s` windows, run
   through `aadel4/omniASR-CTC-300M-v2`, converted with `log_softmax`, and
   concatenated along time (`T` frames). Avoiding zero-padding prevents short clips
   from stretching past `30 s`.
3. **Target encoding & wildcards**: each transcript is NFKC-normalized, lowercased,
   stripped of punctuation (`[^\w\s]`), and filtered to characters present in the
   10,288-token vocabulary (separated by the model word-boundary token). When
   wildcards are enabled, a synthetic wildcard column is appended at
   `star_id = vocab_size` (`10288`) with constant log-probability `star_log_prob = -2.5`
   (avoiding collision with the existing `'*'` token at ID `7368`).
4. **Forced alignment & span mapping**: runs `torchaudio.functional.forced_align`
   (falling back to CPU if emissions exceed `800 MB`) and maps token frames back to
   words via `easyaligner.alignment.pytorch.get_word_spans`. Frame indices convert to
   seconds with `offset_seconds + (frame * (len(audio) / num_frames)) / 16000`.

### Scores in `alignment_report.csv`

| Column | Formula / meaning |
| --- | --- |
| `aligned_start`, `aligned_end`, `aligned_duration` | First-word start to last-word end of the block (seconds) |
| `start_drift`, `end_drift` | `aligned_start - orig_start`, `aligned_end - orig_end` (signed seconds) |
| `max_drift` | `max(|start_drift|, |end_drift|)` |
| `boundary_spill` | `max(0, orig_start - aligned_start, aligned_end - orig_end)` — seconds the aligned speech spills *outside* `[orig_start, orig_end]` |
| `iou` | Temporal intersection-over-union `inter / union` of `[orig_start, orig_end]` and `[aligned_start, aligned_end]` in `[0, 1]` |
| `mean_log_prob` | Frame-length-weighted average of CTC `forced_align` character-span log-probabilities across the block (`sum(span.score * len(span)) / total_frames`) |
| `char_similarity` | `difflib.SequenceMatcher(None, ref, hyp).ratio()` in `[0, 1]` between normalized reference `text` and greedy `argmax` CTC decode over `[first_frame - 2 : last_frame + 2]` |
| `greedy_text` | Greedy `argmax` CTC transcript decoded over the aligned frame window |
| `drift_flags` | Pipe-separated flags (`timing_shift`, `in_bounds_margin`, `low_score`, `low_similarity`, or error like `unalignable` / `empty_text`) |

### Decision thresholds

- **Flagging (`--flag-metadata`, `candidate` rows only)**:
  - `timing_shift` → sets `status = timing_mismatch` when `boundary_spill >= 1.0 s`
    or `iou == 0.0`.
  - `in_bounds_margin` → informational only (never flags) when in-bounds
    (`boundary_spill < 1.0 s`) but `max_drift >= 1.0 s` or `iou < 0.5`.
  - `low_score` (`mean_log_prob < -4.0`), `low_similarity` (`char_similarity < 0.35`
    with `>= 4` normalized reference chars), or alignment error → sets
    `status = needs_review`.
- **Re-cutting (`preprocess realign`)**: re-cuts `timing_mismatch` rows from
  `data/raw_sources/` into `realigned_chunks/chunks/` with `0.15 s` start / `0.20 s`
  end padding when `char_similarity >= 0.70`, `mean_log_prob >= -2.5`, and aligned
  duration is within `0.4–30.0 s`.
- **Zero-speech export fallback (`scripts/export_hf_audio_arrow.py`)**: trims
  zero-speech `.segments.csv` rows to the padded aligned span when
  `char_similarity >= 0.40`, `mean_log_prob >= -3.5`, and aligned duration `>= 0.25 s`.

## 2026-12-24 (2) — Add `preprocess realign` and zero-speech export fallback

- Added `faso-speech preprocess realign` (`realign_from_report()` in
  `src/faso_speech/alignment.py`) to re-cut high-confidence `timing_mismatch` clips
  (`char_similarity >= 0.70`, `mean_log_prob >= -2.5`, `0.4–30.0 s`) from immutable
  `data/raw_sources/` audio using FFmpeg output seek into non-destructive
  `<lang>/<content_type>/realigned_chunks/chunks/`. Removes stale `.segments.csv`
  files for re-cut chunks, sets status to `needs_review` (configurable via
  `--target-status`), appends provenance to `review_note`, and writes
  `realign_report.csv`.
- Ran `faso-speech preprocess realign` locally after applying the 497 alignment flags
  to `data/processed/metadata_merged.csv`: rescued **305 / 583** `timing_mismatch`
  clips (removing 304 stale `.segments.csv` files; spot-checked rescued `moore-contes-vol4-01`
  WAVs by ear with clean word-for-word boundaries) and re-segmented the 305 re-cut WAVs.
- Wired `alignment_report.csv` zero-speech fallback trimming into
  `scripts/export_hf_audio_arrow.py`: when a chunk's `.segments.csv` detects 0 s of
  speech and `alignment_report.csv` has a matching span (`char_similarity >= 0.40`,
  `mean_log_prob >= -3.5`, `>= 0.25 s`), the exporter trims to the padded aligned
  speech span instead of leaking full music-jingle WAVs. Across the 447 zero-speech
  candidates, 443 qualify, stripping ~19.5 minutes of leading/trailing music/silence.

## 2026-12-24 — Add `faso-speech preprocess align` command (easyaligner + omniASR)

- Added `faso-speech preprocess align` backed by `aadel4/omniASR-CTC-300M-v2`
  (character-level 10,288-token Unicode `Wav2Vec2CTCTokenizer`, natively covering
  Mooré, Dioula, Fulfuldé, and French diacritics without adapters) and
  `easyaligner.alignment.pytorch.get_word_spans`.
- Kept PyTorch / `easyaligner` / `transformers` under an optional `[project.optional-dependencies]`
  `align` extra (`uv sync --extra align`) with lazy imports so the default CPU
  environment and pytest suite stay lightweight.
- Supports two complementary modes writing an atomic `alignment_report.csv`:
  - `--mode record` (default): slices each archived `source_audio` around
    `[min_start - record_padding, max_end + record_padding]` (default `5.0 s`) using
    FFmpeg output seeking and aligns all chronologically ordered rows of the record
    in one pass (including interleaved French rows in multi-language proverb chapters),
    catching multi-second source timestamp drifts.
  - `--mode chunk` (with optional `--only-zero-speech`): aligns individual `chunk_audio`
    WAVs to expose leading/trailing music jingles and speech spans on chunks where
    `OnnxSpeechSegmenter` detected no speech.
- Deliberately avoided `easyaligner.pipelines.pipeline(..., alignment_strategy="speech")`
  because `emissions_pipeline` zero-pads chunks to `chunk_size=30 s` and `align_speech()`
  does not slice padding before `forced_align()`, stretching short clips' end timestamps
  past 30 s. Instead, `EasyAlignerCTCBackend` computes unpadded 30 s windowed
  `log_softmax` emissions and runs `forced_align` directly (falling back to CPU when
  emissions exceed ~800 MB to avoid 4 GB GPU OOM on 15+ minute recordings).
- Handled the `'*'` vocab collision in `omniASR-CTC-300M-v2` (`'*'` is already token ID
  `7368`) by constructing CTC wildcard target IDs directly at `star_id = vocab_size`
  (`10288`) with `star_log_prob = -2.5` (tested on multi-proverb chapters where `0.0`
  ate trailing words and no-wildcard leaked into adjacent proverbs).
- Added opt-in `--flag-metadata` to flag drifted `candidate` rows (`timing_mismatch`
  for out-of-bounds `timing_shift` where `boundary_spill >= max_drift` or `iou == 0`,
  `needs_review` for `low_score`/`low_similarity`/`unalignable`) while treating
  in-bounds silence/music margins (`in_bounds_margin`) as informational so clean
  music-padded proverbs and riddles are not falsely marked `timing_mismatch`. Existing
  human review decisions are always preserved.
- Full-dataset `--mode record` scan across all 179 records / 8,154 chunks completed in
  7m 26s on RTX 3050 (`8,154 / 8,154` aligned, `0` unalignable, `0` OOM). Out of
  7,867 `candidate` chunks:
  - `7,370` (93.7%) clean / in-bounds (`5,138` clean + `2,232` in-bounds margin only).
  - `312` (4.0%) genuine out-of-bounds `timing_shift`, revealing systemic drift in
    previously unflagged `candidate` stories: `moore-contes-vol4-01` (73/86 chunks),
    `fulfulde-contes-vol2-11` (41/79 + 35 low_sim), `moore-contes-vol5-39` (33/91),
    `fulfulde-contes-vol2-12` (19/102), `moore-contes-vol5-15` (17/60), and other
    Fulfuldé vol. 2 stories (`04`, `05`, `06`, `08`, `09`, `13`).
  - `185` (2.4%) in-bounds `low_score` / `low_similarity` candidates for review.
