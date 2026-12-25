# Enhancement logbook

Selective, ASR-gated speech enhancement (`src/faso_speech/enhancement.py`,
`faso-speech preprocess enhance`).

## How enhancement works and computed scores

### Pipeline stages

1. **Acoustic pre-filter (CPU, `compute_audio_quality`)**: reads each PCM16 mono WAV,
   normalizes samples to `[-1, 1]`, splits into non-overlapping `50 ms` frames, and
   computes per-frame RMS (`sqrt(mean(frame^2) + 1e-12)`):
   - `noise_floor_db` = `20 * log10(percentile_10(frame_rms) + 1e-9)`
   - `speech_level_db` = `20 * log10(percentile_90(frame_rms) + 1e-9)`
   - `snr_db` = `speech_level_db - noise_floor_db`
   - `clip_pct` = `mean(|x| >= 0.99) * 100`
   - Clips below all degradation thresholds are skipped untouched (`skipped_clean`);
     a clip is selected if any rule fires (`--force-all` bypasses screening):
     - `low_snr`: `snr_db <= 38.0 dB`
     - `high_noise_floor`: `noise_floor_db >= -55.0 dB`
     - `clipping`: `clip_pct >= 0.05%`
2. **Neural enhancement (`ReuseEnhancerBackend`)**: runs
   `nvidia/NVIDIA-NemotronLabs-RE-USE` (pinned to commit
   `31f82f2efad1095034492f236e8dac9239ba713b` by default for loader stability) on
   selected clips into `<lang>/<content_type>/enhanced_chunks/chunks/<chunk_id>.wav`.
   Waveforms longer than `10 s` are processed in `10 s` windows with `1 s` linear
   crossfade overlap-add so peak VRAM stays around `~2.1 GB`. When `mamba-ssm` is
   absent, an embedded Triton Mamba-1 selective-scan fallback runs automatically.
3. **`omniASR` phoneme-preservation gate (`should_keep_enhanced`)**: runs chunk-mode
   `aadel4/omniASR-CTC-300M-v2` forced alignment + greedy CTC decode on both the
   original WAV and the enhanced WAV, computing `char_similarity` (`sim_before`,
   `sim_after`) and `mean_log_prob` (`lp_before`, `lp_after`). The enhanced WAV is
   kept only when:
   - `sim_after >= sim_before - 0.03` (otherwise `sim_drop`), and
   - `lp_after >= lp_before - 0.35` (otherwise `logp_drop`).
   Rejected copies are deleted immediately so originals stay untouched.
4. **Metadata update (`--apply-metadata`)**: atomically updates `chunk_audio` to the
   kept enhanced WAV while preserving `status`, appends `enhanced:reuse(...)` to
   `review_note`, and deletes stale `.segments.csv` files so segmentation can be
   re-run on the denoised audio.

### Report schema (`enhancement_report.csv`)

Columns: `chunk_id`, `record_id`, `catalog_id`, `language`, `content_type`, `status`,
`action` (`skipped_clean`, `skipped_missing`, `dry_run_candidate`, `enhanced_kept`,
`rejected_asr_drop`), `reason` (screening/gate flags), `snr_before_db`,
`snr_after_db`, `noise_before_db`, `noise_after_db`, `clip_before_pct`,
`sim_before`, `sim_after`, `lp_before`, `lp_after`, `orig_audio`, `enhanced_audio`.

## 2026-12-25 (2) — Pin `RE-USE` revision and document acoustic/ASR gate scores

- Pinned default `nvidia/NVIDIA-NemotronLabs-RE-USE` `snapshot_download()` revision
  to `31f82f2efad1095034492f236e8dac9239ba713b` (`DEFAULT_ENHANCE_REVISION` in
  `src/faso_speech/enhancement.py`) so upstream file/config renames on the Hub
  cannot break the custom loader.
- Documented the 50 ms frame acoustic metrics, ASR preservation gate formulas, and
  `enhancement_report.csv` schema above and in `README.md`.

## 2026-12-25 — Add `faso-speech preprocess enhance` (NVIDIA RE-USE + omniASR gate)

- Added `faso-speech preprocess enhance` backed by `nvidia/NVIDIA-NemotronLabs-RE-USE`
  (9.6M-parameter Universal Speech Enhancement model, OpenMDW 1.1 license), reusing
  the optional `align` extra (`torch`, `soundfile`, `safetensors`, `triton`, `einops`)
  with lazy imports so core CPU workflows and tests remain PyTorch-free.
- Added an automatic Triton-accelerated Mamba-1 selective scan fallback (`44×` faster
  than a Python loop, `max_abs_diff = 8.0e-5`) when `mamba-ssm` is not installed, plus
  10 s overlap-add linear crossfade chunking so 20–30 s clips run without OOM on 4 GB
  GPUs (`~2.1 GB` peak VRAM).
- Two-stage selective gating prevents degrading clean studio clips or smearing
  low-resource Fulfuldé phonemes (`ɓ`, `ɗ`, `ƴ`, glottal stops):
  1. **Acoustic pre-filter** (CPU): enhances only clips with `SNR <= 38 dB`,
     10th-percentile noise floor `>= -55 dB`, or clipping `>= 0.05%`.
  2. **`omniASR-CTC-300M-v2` phoneme-preservation gate**: keeps the enhanced WAV
     under `<lang>/<content_type>/enhanced_chunks/chunks/` only if `sim_after >= sim_before - 0.03`
     and `lp_after >= lp_before - 0.35`; otherwise deletes the enhanced copy and keeps
     the original WAV untouched.
- With `--apply-metadata`, atomically updates `chunk_audio` for kept clips while
  preserving `status`, appends `enhanced:reuse(...)` to `review_note`, writes
  `enhancement_report.csv`, and deletes stale `.segments.csv` files for re-segmentation.
- First full run on Fulfuldé (`1,540` usable `candidate` + `accepted` clips):
  - `561` already-clean studio clips skipped; `979` enhanced and gated: **`785` kept
    (80.2%)**, `194` rejected by the ASR gate, `785` stale segment CSVs cleared and
    re-segmented.
  - Per-catalog gains on kept clips:
    - `fulfulde-contes-vol1` (382 kept): SNR `31.0 → 70.8 dB`, noise `-46.6 → -87.3 dB`,
      `omniASR` sim `0.813 → 0.871`, logp `-0.93 → -0.64`.
    - `fulfulde-contes-vol2` (298 kept): SNR `33.6 → 67.0 dB`, noise `-50.4 → -87.0 dB`,
      `omniASR` sim `0.739 → 0.773`, logp `-1.23 → -1.12`.
    - `fulfulde-proverbes-vol1` (105 kept): SNR `36.5 → 93.6 dB`, noise `-48.4 → -109.5 dB`,
      `omniASR` sim `0.935 → 0.947`, logp `-0.27 → -0.23`.
