# Logbooks

These track how the datasets evolved: decisions made, what real data revealed,
fixes applied, and limitations left open. The goal is that the next session
(human or agent) doesn't have to re-derive a source quirk we already found.

## Convention: one logbook per pipeline stage or published dataset, not per language

Findings are almost always driven by a source format or a build step, which
cuts across Mooré, Dioula and Fulfulde. Splitting by stage mirrors the
scripts, so "which logbook do I update" has one obvious answer: whichever
script or metadata file you just touched.

- [`alignment.md`](alignment.md) -- `src/faso_speech/alignment.py`, `preprocess align` / `preprocess realign` (CTC forced alignment, drift scores, re-cutting, zero-speech export fallback).
- [`data.md`](data.md) -- Structured data quality logbook from manual audio/text review (transcript typos, speech spans, source artifacts).
- [`enhancement.md`](enhancement.md) -- `src/faso_speech/enhancement.py`, `preprocess enhance` (selective `RE-USE` denoising + `omniASR` preservation gate).
- [`extraction.md`](extraction.md) -- `src/faso_speech/extraction.py` and `parsers/app_builder.py`, timed text extraction and cleaning.
- [`hf-export.md`](hf-export.md) -- `scripts/export_hf_audio_arrow.py`, building and publishing `madoss/faso-speech`.
- [`faso-speech-plus.md`](faso-speech-plus.md) -- `scripts/build_faso_speech_plus.py`, the `MANIFEST` of external sources, `madoss/faso-speech-plus`.
- [`merging.md`](merging.md) -- `src/faso_speech/merging.py`, `preprocess merge-short` grouping, barriers, and overlap flags.
- [`segmentation.md`](segmentation.md) -- `src/faso_speech/processing/segment.py` and `segment_processed.py`, `preprocess segments` (`OnnxSpeechSegmenter`).
- [`speakers.md`](speakers.md) -- `metadata/speakers.csv`, speaker identification across both datasets.

Add a new logbook when a new source family or pipeline stage is added, not a
new language.

## Language coverage index

| Language | ISO | Logbooks |
| --- | --- | --- |
| Mooré | `mos` | hf-export, faso-speech-plus, speakers |
| Dioula / Jula | `dyu` | hf-export, faso-speech-plus, speakers |
| Bambara | `bam` | faso-speech-plus |
| Fulfulde (Burkina) | `fuh` | hf-export, faso-speech-plus, speakers |
| Other Fula varieties | `fuf`, `fuc`, `ful`, ... | faso-speech-plus, speakers |

## Dataset cards

Hub `README.md` files live in `dataset_cards/`, named after the Hub repo:
`faso-speech.md`, `faso-speech-plus.md`, `faso-speech-dioula-digits.md`.
Edit them here, then upload as `README.md`. Note that `push_to_hub`
regenerates the `dataset_info`/`configs` YAML on the Hub, so the Hub copy can
drift from this one in the front matter.

## Hub releases

| Repo | Tag | Commit | Meaning |
| --- | --- | --- | --- |
| `madoss/faso-speech` | `v2.1.0` | `18c187ff` | CTC forced-alignment audit + 305 realigned clips, zero-speech alignment fallback, 785 selectively enhanced Fulfuldé clips, 4 Mooré text fixes (`7,402` rows, Git `v2.1.0` at `0712667`) |
| `madoss/faso-speech` | `v2.0.0` | `cf3f093b` | Merged/cleaned chunks, `speaker_id`/`gender`, drift audit (`7,680` rows) |
| `madoss/faso-speech` | `v1.0.0` | `fbc4118a` | Last release before `speaker_id`/`gender` and `merge-short` (Git `v1.0.0` at `6c86180`) |
| `madoss/faso-speech-plus` | `v0.1.0` | `a8ee7fba` | Last release before `speaker_id`/`gender` columns |

## Entry format

Dated, terse, newest entry on top. Prefer "what we learned / decided" over
"what the diff was" -- `git log` already has the diff.

```markdown
## 2026-10-02

- Finding or decision, one or two sentences.
- Why it matters / what to check next.
```
