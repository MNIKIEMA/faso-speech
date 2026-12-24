# Hugging Face export (`scripts/export_hf_audio_arrow.py`)

Builds `madoss/faso-speech` from `data/processed/metadata.csv` (or merged/filtered
metadata): embedded `Audio(decode=False)`, compact training columns, one config
per language, deterministic 90/10 train/validation split.

## 2026-12-24

- Published `madoss/faso-speech@v2.0.0` at HF commit `cf3f093b` from
  `data/processed/metadata_merged_filtered.csv` (after `extract timed` text
  cleanup, `merge-short`, `fulfulde-contes-vol2` drift audit, and
  `preprocess segments --refresh` over all 8,130 chunks with `gender`).
- Published totals across the 3 configs (`7,680` rows; `0` rows `< 1.5 s`):
  - `moore`: `5,152` rows (`4,637 / 515`), raw `05:40:41.550`, segmented `04:14:05.570`
  - `fulfulde`: `1,623` rows (`1,461 / 162`), raw `02:16:40.420`, segmented `01:45:24.250`
  - `dioula`: `905` rows (`815 / 90`), raw `00:50:15.010`, segmented `00:46:51.270`
  - Total published: `7,680` rows, raw `08:47:36.980`, segmented `06:46:21.090`.
- Excluded from `v2.0.0`: 271 `timing_mismatch` rows (6 drifted
  `fulfulde-contes-vol2` records: `01`, `02`, `03`, `07`, `14`, `15`) and 16
  `needs_review` rows.
- Updated Hub `README.md` via `DatasetCard` while preserving the Hub's
  auto-generated `dataset_info` / `configs` YAML, tagged `v2.0.0` on HF Hub,
  and matched it with Git tag/release `v2.0.0` (and backfilled Git tag `v1.0.0`
  at `6c86180` to match `madoss/faso-speech@v1.0.0` `fbc4118a`).
- Note: `inaSpeechSegmenter` ran on CPU (~75 min for 8,130 chunks) because TF
  CUDA libraries aren't installed in `.venv`. Exporting the two tiny MIT Keras
  CNNs (`3.1 MB` + `5.8 MB`) to ONNX (`onnxruntime`) is the planned follow-up
  to remove the TF dependency and cut runtime to a few minutes.

## 2026-10-02

- `gender` falls back to inaSpeechSegmenter when `speakers.csv` has none: the
  segmenter labels speech `male`/`female`, which `normalize_segment_label`
  used to collapse to `speech` before writing, so the 8,862 existing segment
  CSVs carry no gender. Segment CSVs now keep a `gender` column; the export
  takes the dominant gender over speech time if it covers >=
  `--gender-min-share` (0.8). Old CSVs without the column give null. Needs a
  re-run: `uv run faso-speech preprocess segments --refresh`.
- Speaker IDs cannot come from inaSpeechSegmenter (no speaker embedding /
  diarization); they stay manual in `metadata/speakers.csv`.
- `preprocess segments --dry-run` still writes `segmentation_log.csv` (default
  `data/processed/`), overwriting the previous run's log. Pass `--log` to a
  scratch path when only inspecting.
- Tagged the Hub repo `v1.0.0` at `fbc4118a` before adding columns.
- Export now joins `metadata/speakers.csv` on `catalog_id` and adds
  `speaker_id` and `gender` to the training columns (null when unknown).
  `--speakers PATH` overrides the file, `--no-speakers` restores the old
  schema. Any non-empty `speaker_id` is exported regardless of `status`, so
  the CSV is the only gate. Verified on the real metadata: 8,053 of 9,291
  rows get a speaker ID.
- Not yet re-published with the new columns; next release tag `v1.1.0`.
- License decided: CC-BY-4.0 for the faso-speech and dioula-digits cards (the Hub already said `cc-by-4.0`;
  the local card had `other`). Card now credits mooreburkina.com.
  faso-speech-plus stays `other` because it mixes licenses.

## 2026-06-14

- Segmentation is applied at export time: when an
  `inaSpeechSegmenter` segments CSV exists for a chunk, only padded speech
  ranges are embedded (defaults documented in `dataset_cards/faso-speech.md`); otherwise the
  original chunk audio is kept. Duration is recomputed from the kept ranges.
- Default export keeps only training columns; `--include-all-metadata` keeps
  everything.
