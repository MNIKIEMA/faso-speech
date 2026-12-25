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

## Current Processed Totals (`v2.1.0`)

These totals describe the merged, cleaned, alignment-audited, and filtered
metadata (`metadata_merged_filtered.csv`) used for `v2.1.0`:

| Language | Rows | Train / Validation | Raw Duration | Exported (Segmented) Duration | Rows shorter than 1.5s (raw) |
| --- | ---: | ---: | ---: | ---: | ---: |
| moore | 5,019 | 4,517 / 502 | 05:29:02.979 | 03:52:41.799 | 34 |
| fulfulde | 1,540 | 1,386 / 154 | 02:11:15.785 | 01:37:55.884 | 5 |
| dioula | 843 | 759 / 84 | 00:47:24.599 | 00:44:08.639 | 0 |
| **Total published** | **7,402** | **6,662 / 740** | **08:27:43.363** | **06:14:46.322** | **39** |
| french *(not published as a config)* | 186 | — | 00:12:31.440 | — | 0 |

### Changes since `v2.0.0`

- **Sample-accurate MP3 cutting**: fixed FFmpeg seeking in `cut_audio()` (`-ss`
  after `-i`) and regenerated 1,472 locally affected WAVs (median leading
  artificial silence `54.94 ms → 0.00 ms`) with refreshed segmentation.
- **CTC forced-alignment audit & recovery (`preprocess align` / `realign`)**:
  audited all 179 archived recordings (8,154 chunks) using
  `aadel4/omniASR-CTC-300M-v2` + `easyaligner`, flagging previously unflagged
  drifted/mismatched `candidate` clips (`312` out-of-bounds shifts, `185`
  low-match clips). Re-cut `305` high-confidence drifted clips from archived
  source MP3s and synced `261` human review decisions (`218` `accepted`, `41`
  `timing_mismatch`, `2` `rejected`) — keeping `7,402` verified rows across the
  three published configs.
- **Zero-speech music-jingle fallback trimming**: updated export to fall back
  to high-confidence `alignment_report.csv` speech spans whenever
  `OnnxSpeechSegmenter` detects zero speech (e.g., short Mooré riddles after
  instrumental jingles), removing ~19.5 minutes of leaked music/silence across
  443 zero-speech clips.
- **Selective, `omniASR`-gated Fulfuldé enhancement (`preprocess enhance`)**:
  screened usable Fulfuldé clips acoustically (`561` clean studio clips
  untouched) and denoised degraded recordings with
  `nvidia/NVIDIA-NemotronLabs-RE-USE` gated by before/after `omniASR` similarity
  and CTC log-probability (`785` kept, `194` rejected to protect phonemes; mean
  SNR `+33` to `+57 dB` and higher `omniASR` similarity across all 3 Fulfuldé
  catalogs), followed by re-segmentation.
- **Manual transcript fixes**: applied 4 Mooré orthography fixes from human
  review.

### Changes in `v2.0.0` (from `v1.0.0`)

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
words. When segment metadata detected zero speech on a chunk (such as short
utterances preceded by instrumental jingles), export fell back to
high-confidence forced-alignment spans from `alignment_report.csv`
(`char_similarity >= 0.40`, `mean_log_prob >= -3.5`, `>= 0.25 s`). Degraded
Fulfuldé clips (`SNR <= 38 dB`, noise floor `>= -55 dB`, or clipping) were
selectively enhanced with `nvidia/NVIDIA-NemotronLabs-RE-USE` only when
before/after `omniASR` similarity and log-probability passed the phoneme gate.
Rows without segment or alignment ranges keep their original chunk audio.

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
