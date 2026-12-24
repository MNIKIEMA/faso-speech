# Segmentation logbook

Speech / music / noise / gender segmentation (`src/faso_speech/processing/segment.py`,
`src/faso_speech/processing/segment_processed.py`, `faso-speech preprocess segments`).

## 2026-12-24 (3) — Known failure mode: short speech misclassified as music

- Audited `moore-devinettes-06-B006-001_032_1af` (6.27 s, transcript `M rãnd-vãoogo.`):
  the clip contains a 3.86 s instrumental jingle (`0.00–3.86 s`), silence (`3.86–4.48 s`),
  clean solo speech (`4.48–5.68 s`), and trailing silence (`5.68–6.26 s`), yet
  `OnnxSpeechSegmenter` labels both active spans `music` (0 s speech detected).
- Ruled out FFmpeg seeking, model engine (`smn` vs `sm`), missing surrounding context
  (5–1000 s from source MP3), and acoustic bleed from the jingle: slicing from `3.86 s`
  onward produces identical frame-level probabilities on the speech span.
- Root cause: over the 60-frame (1.20 s) utterance, the 21-band mel CNN assigns high
  `music` probability (`0.72–0.94`, `P(speech) = 0.01–0.05`) to the sustained, pitched
  syllabic nasal onset (`4.48–5.08 s`) before recognizing `speech` (`0.52–0.80`) on the
  later frames (`5.18–5.58 s`, 20 / 60 frames). Because Viterbi applies a `-184.21`
  log-transition penalty inside an active energy region, it cannot switch mid-utterance
  and collapses the entire 1.20 s speech span to `music`.
- Export impact & scope: when a `.segments.csv` has no `speech`,
  `scripts/export_hf_audio_arrow.py` keeps the entire WAV untouched, leaking leading
  music jingles into exported ASR clips. Across `data/processed/metadata_merged.csv`,
  508 chunks currently have zero detected speech (455 with `music`), concentrated in
  `moore/devinettes` (263; 18 / 49 in `moore-devinettes-06-B006-001` alone) and
  `moore/contes` (158). Open limitation: needs a dedicated speech VAD comparison or
  handling for zero-speech chunks with music before final export.

## 2026-12-24 (2) — Refresh segments after repairing MP3 clip starts

- Reran ONNX segmentation on 1,472 repaired WAVs. Of these, 1,277 matched the
  previous segments, 194 changed, and one had no prior segment file.
- Nine clips gained speech detection and five lost it. Replaying all five pairs
  with the same CPU model reproduced the old and new results. Of 85 clips with
  no detected speech, 75 are candidates. The Arrow exporter keeps the full WAV
  when it finds no speech ranges. Check these clips before export.
- Preserved review decisions and unrelated segmentation log entries. Default
  export ranges changed on 102 clips, including 98 candidates.

## 2026-12-24

- Switched the segmentation backend from TensorFlow `inaSpeechSegmenter` to the
  standalone MIT-licensed [`OnnxSpeechSegmenter`](https://github.com/MNIKIEMA/OnnxSpeechSegmenter)
  package (ONNX models auto-downloaded from `madoss/onnx-speech-segmenter`).
- Evaluated `inaVAMOS` first and rejected it due to its non-commercial research-only
  Pantagruel license and lack of gender detection.
- Verified **160 / 160 (100.00%)** exact segment-for-segment parity against the existing
  TensorFlow `.segments.csv` files across all four languages (`moore`, `fulfulde`,
  `dioula`, `french`).
- Drops TensorFlow, Keras, PyTorch, `scikit-image`, and LGPL `sidekit` code from the
  project environment; adds an optional `gpu` extra (`uv sync --extra gpu`) for CUDA 12 /
  cuDNN 9 execution (~15× faster on RTX 3050, ~3.7× faster on CPU) and a `--device` flag
  (`auto`, `cpu`, `cuda`) on `faso-speech preprocess segments`.
