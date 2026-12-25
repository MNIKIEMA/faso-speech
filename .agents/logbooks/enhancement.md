# Enhancement logbook

Selective, ASR-gated speech enhancement (`src/faso_speech/enhancement.py`,
`faso-speech preprocess enhance`).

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
