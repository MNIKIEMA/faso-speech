# Segmentation logbook

Speech / music / noise / gender segmentation (`src/faso_speech/processing/segment.py`,
`src/faso_speech/processing/segment_processed.py`, `faso-speech preprocess segments`).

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
