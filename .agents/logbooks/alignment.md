# Alignment logbook

CTC forced alignment and timing-drift detection (`src/faso_speech/alignment.py`,
`faso-speech preprocess align`).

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
