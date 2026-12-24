---
license: cc-by-4.0
language:
  - mos
  - dyu
  - ff
  - fr
task_categories:
  - automatic-speech-recognition
task_ids:
  - speech-recognition
pretty_name: Faso Speech
tags:
  - audio
  - speech
  - asr
  - burkina-faso
  - moore
  - dioula
  - fulfulde
configs:
  - config_name: moore
  - config_name: dioula
  - config_name: fulfulde
---

# Faso Speech

Faso Speech is a speech dataset built for Burkina Faso languages, starting with
paired audio and text from Moore Burkina resources.

The current target languages are:

- Moore
- Dioula
- Fulfulde

French rows are preserved when they appear in the processed source material,
mostly as translation or supporting content.

## Dataset Summary

The dataset contains short audio chunks paired with transcripts. Source pages
were archived separately, then processed into timed candidate chunks for ASR
training and review.

The first source family is Moore Burkina. Many records embed or link IPS
app-builder pages hosted on `media.ipsapps.org`; those pages expose timing
arrays, text blocks, audio URLs, and next-page links used during extraction.

## Current Processed Totals (`v2.0.0`)

These totals describe the merged, cleaned, and filtered metadata
(`metadata_merged_filtered.csv`) used for `v2.0.0`:

| Language | Rows | Train / Validation | Raw Duration | Exported (Segmented) Duration | Rows shorter than 1.5s |
| --- | ---: | ---: | ---: | ---: | ---: |
| moore | 5,152 | 4,637 / 515 | 05:40:41.550 | 04:14:05.570 | 0 |
| fulfulde | 1,623 | 1,461 / 162 | 02:16:40.420 | 01:45:24.250 | 0 |
| dioula | 905 | 815 / 90 | 00:50:15.010 | 00:46:51.270 | 0 |
| **Total published** | **7,680** | **6,913 / 767** | **08:47:36.980** | **06:46:21.090** | **0** |
| french *(not published as a config)* | 187 | — | 00:12:40.670 | 00:11:36.290 | 0 |

### Changes since `v1.0.0`

- **Short-chunk merging (`preprocess merge-short`)**: consecutive same-language
  blocks under 1.5 s are merged (gap `<= 0.5 s`, total `<= 30 s`) using
  punctuation-aware closing-clause attachment, hard barriers across dropped and
  other-language blocks, overlap detection, and IPS 0.25 s trim-collapsed block
  absorption.
- **Text & bookend cleanup**: fixed inline `<span>` word splitting across 526
  blocks from archived `app.html`, stripped 677 unpronounced leading item
  numbers, reclassified French glosses in Mooré records, and dropped silent
  unspoken titles (`8`) and `p_Conteur` storyteller credits (`15`).
- **Quality filtering**: excluded 271 rows from 6 `fulfulde-contes-vol2`
  records (`01`, `02`, `03`, `07`, `14`, `15`) whose source `app.html` timings
  drifted against the audio (marked `timing_mismatch` for future forced
  re-alignment), plus 16 remaining `needs_review` chunks.
- **Speaker metadata**: added `speaker_id` and `gender` columns from
  `metadata/speakers.csv`, with `inaSpeechSegmenter` dominant-gender fallback
  (`>= 0.8` speech share) for catalogs without manual gender labels.

## Configurations

Use one configuration per primary language:

- `moore`
- `dioula`
- `fulfulde`

Each configuration has deterministic `train` and `validation` splits. The
split ratio is 90% train and 10% validation.

## Data Fields

The dataset uses a compact ASR-oriented schema:

| Column | Description |
| --- | --- |
| `audio` | Embedded Hugging Face `Audio(decode=False)` value with `bytes` and `path` |
| `text` | Transcript |
| `language` | Language label |
| `duration` | Chunk duration from metadata |
| `chunk_id` | Stable chunk identifier |
| `record_id` | Source record identifier |
| `content_type` | Source content type |
| `speaker_id` | Opaque per-speaker identifier from `metadata/speakers.csv`, or null when the reader is unknown |
| `gender` | Speaker gender (`male`/`female`): from `metadata/speakers.csv` when the speaker is known, otherwise predicted by inaSpeechSegmenter when one gender covers at least 80% of the chunk's speech; null otherwise |

## Usage

```python
from datasets import Audio, load_dataset

ds = load_dataset("madoss/faso-speech", "moore")
ds = ds.cast_column("audio", Audio(decode=False))

print(ds["train"][0]["text"])
print(ds["train"][0]["audio"])
```

## Audio Preparation

The dataset is distributed as embedded Hugging Face `Audio(decode=False)`
examples. When segment metadata was available during preparation, only detected
speech ranges were embedded, with small padding around speech to avoid clipping
words. Rows without segment metadata keep their original chunk audio.

Preparation used the following default padding and merge behavior:

| Option | Default |
| --- | ---: |
| `--segment-start-padding` | 0.15 |
| `--segment-end-padding` | 0.25 |
| `--music-start-padding` | 0.05 |
| `--music-end-padding` | 0.05 |
| `--max-intra-segment-gap` | 0.50 |
| `--max-music-gap` | 0.05 |

## Source Data And Provenance

The source archive preserves raw source artifacts separately from processed
training examples, including source URLs, app-builder HTML, optional wrapper
HTML, audio URLs, downloaded audio, extracted text blocks, timing metadata,
language labels, content type, and metadata.

This separation keeps the processed dataset traceable to the original source
material.

## Licensing And Attribution

Faso Speech is released under the
[Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)
license.

The audio and texts come from [mooreburkina.com](https://mooreburkina.com).
When you use or redistribute the dataset, credit both Faso Speech and
mooreburkina.com, and keep the per-record provenance where possible.
