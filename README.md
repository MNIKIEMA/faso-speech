# faso-speech

Tools for collecting and preparing speech data from Burkina Faso language
resources.

Initial focus:

- Mooré
- Dioula
- Fulfuldé

Gulimancema/Goulma remains a language of interest, especially for future Bible
source work, but it is not in the first implementation target set. The first
processing target is paired audio+text data.

The project separates scraping from processing:

1. Save raw source data from websites.
2. Process, validate, chunk, and filter the data later.

This makes the corpus reproducible. If alignment logic improves, the raw data
can be processed again without scraping the source websites again.

## Sources

The first source family is Moore Burkina. Moore Burkina pages often embed or
link IPS app-builder pages hosted on `media.ipsapps.org`. For those records,
the resolved app-builder page is the required extraction artifact:

```text
app.html
```

That page contains the timing array, text blocks, audio URL, and next-page
links. The Moore Burkina wrapper page can be saved as optional provenance, but
it is not required for chunk extraction.

Bible sources are planned after the Moore Burkina pipeline is stable. `jw.org`
and `bible.com` are modeled as separate source adapters under the shared
`bible` content type because language and audio coverage differ by site.
Webonary lexical audio is out of scope for the first version.

## Raw Data

The raw scraper should preserve:

- source page URL
- app page URL
- resolved app-builder HTML as `app.html`
- optional source/wrapper HTML as `source.html`
- audio URL
- downloaded audio
- extracted text blocks
- site-provided timing metadata
- language
- content type
- metadata

Example layout:

```text
data/raw_sources/
  moore/
    contes/
      co2/
        source.html
        01-B021-001/
          app.html
          audio.mp3
          timings.csv
          text.csv
          metadata.json
  index.csv
  failures.csv
```

## Processing

Processing should happen after scraping:

- use site timings when available
- validate chunks with VAD
- fall back to VAD when timings are missing
- mark suspicious examples for review

Example layout:

```text
data/processed/
  moore/
    contes/
      timed_chunks/
      vad_chunks/
      reviewed_chunks/
      metadata.csv
```

## Development

Create the environment with uv:

```bash
uv sync
```

Run commands inside the project environment:

```bash
uv run python --version
```

List known catalog entries:

```bash
uv run faso-speech catalog list
uv run faso-speech catalog list --filter "language=moore content_type=contes"
```

Archive one Moore Burkina app-builder page without downloading audio:

```bash
uv run faso-speech archive \
  --catalog-id moore-contes-vol2 \
  --output-dir data/raw_sources \
  --no-audio \
  --max-pages 1
```

Archive and download audio:

```bash
uv run faso-speech archive \
  --catalog-id moore-contes-vol2 \
  --output-dir data/raw_sources \
  --max-pages 1
```

Summarize archived records:

```bash
uv run faso-speech status --input-index data/raw_sources/index.csv
```

Extract timed candidate chunks from the raw archive:

```bash
uv run faso-speech extract timed \
  --input-index data/raw_sources/index.csv \
  --output-dir data/processed
```

Review extracted candidate chunks in the local Dash UI:

```bash
uv run faso-speech review data/processed/metadata.csv
```

The older prototype commands are still present for compatibility:

```bash
uv run faso-extract-timed-contes --max-pages-per-volume 1
uv run faso-scrape-raw --use-default-seeds --max-pages-per-seed 1
```

Run the VAD/segment CSV fallback aligner:

```bash
uv run faso-align-contes-segments \
  --segments path/to/file.segments.csv \
  --text path/to/file.txt
```

Run segmentation for a processed tree:

```bash
uv run faso-speech preprocess segments \
  --input-dir data/processed \
  --language moore
```

This reads `data/processed/metadata.csv`, segments each unique `chunk_audio`,
and writes reusable segment CSVs under
`data/processed/<language>/<content_type>/segments/`. Use `--language` and
`--content-type` to scope a run, and `--dry-run` to preview the jobs first.

Merge short chunks (`< 1.5 s`) with same-language neighbours (gap `<= 0.5 s`,
total `<= 30 s`) and drop broken (`<= 0.1 s`) timings into `metadata_merged.csv`:

```bash
uv run faso-speech preprocess merge-short \
  --input-dir data/processed
```

### Forced alignment and timing-drift audit (`align` extra)

Alignment and selective speech enhancement use PyTorch and live behind the
optional `align` extra so the default CPU install stays lightweight:

```bash
uv sync --extra align
```

Run CTC forced alignment (`aadel4/omniASR-CTC-300M-v2` + `easyaligner` word-span
mapping) across archived recordings (`--mode record`, default, `±5 s` padding)
or individual chunk WAVs (`--mode chunk`):

```bash
uv run faso-speech preprocess align \
  --metadata data/processed/metadata_merged.csv \
  --output-report data/processed/alignment_report.csv
```

How alignment runs: audio is sliced with FFmpeg output seek (`16 kHz` mono),
encoded in unpadded `30 s` windows with `log_softmax`, aligned via
`torchaudio.functional.forced_align` using a synthetic wildcard token at
`vocab_size` (`star_log_prob = -2.5`), and mapped back to timestamps with
`easyaligner.alignment.pytorch.get_word_spans`.

Key scores written to `alignment_report.csv`:

| Score | Definition | Default threshold / flag |
| --- | --- | --- |
| `start_drift`, `end_drift`, `max_drift` | `aligned - orig` boundaries and peak absolute drift (s) | Combined with `iou` for `in_bounds_margin` |
| `boundary_spill` | `max(0, orig_start - aligned_start, aligned_end - orig_end)` (s outside chunk) | `>= 1.0 s` (or `iou == 0`) → `timing_shift` |
| `iou` | Temporal intersection-over-union of `[orig_start, orig_end]` and `[aligned_start, aligned_end]` | `< 0.5` when in-bounds → informational `in_bounds_margin` |
| `mean_log_prob` | Frame-length-weighted average CTC `forced_align` log-probability across the block | `< -4.0` → `low_score` |
| `char_similarity` | `SequenceMatcher` ratio (`0..1`) between normalized reference `text` and greedy CTC decode over `[first_frame - 2 : last_frame + 2]` | `< 0.35` (`>= 4` chars) → `low_similarity` |

Pass `--flag-metadata` to flag `candidate` rows (`timing_shift` →
`timing_mismatch`, `low_score`/`low_similarity` → `needs_review`) while keeping
human review decisions intact. High-confidence `timing_mismatch` clips
(`char_similarity >= 0.70`, `mean_log_prob >= -2.5`, `0.4–30.0 s`) can then be
re-cut non-destructively from `data/raw_sources/` into `realigned_chunks/`:

```bash
uv run faso-speech preprocess realign \
  --metadata data/processed/metadata_merged.csv \
  --report data/processed/alignment_report.csv \
  --output-dir data/processed
```

### Selective ASR-gated speech enhancement (`align` extra)

`preprocess enhance` denoises only degraded clips with
`nvidia/NVIDIA-NemotronLabs-RE-USE` (10 s overlap-add chunking, automatic
Triton Mamba-1 fallback when `mamba-ssm` is absent) and verifies every enhanced
WAV against `omniASR-CTC-300M-v2` before accepting it:

```bash
uv run faso-speech preprocess enhance \
  --metadata data/processed/metadata_merged.csv \
  --language fulfulde \
  --apply-metadata
```

Two-stage gating written to `enhancement_report.csv`:

1. **Acoustic pre-filter (CPU, 50 ms frames on PCM16 mono normalized to `[-1, 1]`)**:
   - `noise_floor_db` = `20 * log10(P10(frame_rms) + 1e-9)` (`>= -55 dB` triggers `high_noise_floor`)
   - `speech_level_db` = `20 * log10(P90(frame_rms) + 1e-9)`
   - `snr_db` = `speech_level_db - noise_floor_db` (`<= 38 dB` triggers `low_snr`)
   - `clip_pct` = `mean(|x| >= 0.99) * 100` (`>= 0.05%` triggers `clipping`)
   Clean clips matching none of these are skipped untouched (`skipped_clean`).
2. **`omniASR` phoneme-preservation gate**: keeps the enhanced WAV under
   `enhanced_chunks/chunks/` only if `sim_after >= sim_before - 0.03` and
   `lp_after >= lp_before - 0.35`; otherwise deletes it and preserves the original.
   With `--apply-metadata`, kept clips update `chunk_audio` (preserving `status`)
   and delete stale `.segments.csv` files for re-segmentation.

See [`.agents/logbooks/alignment.md`](.agents/logbooks/alignment.md) and
[`.agents/logbooks/enhancement.md`](.agents/logbooks/enhancement.md) for full
implementation details and corpus run results.

Current processed audio totals from `data/processed/metadata.csv`:

| Language | Rows | Duration | < 0.72s rows |
| --- | ---: | ---: | ---: |
| moore | 5,746 | 05:41:41.870 | 88 |
| fulfulde | 2,260 | 02:41:47.140 | 103 |
| dioula | 1,073 | 00:49:45.910 | 26 |
| french | 212 | 00:12:23.400 | 4 |

To build an embedded Hugging Face `Audio(decode=False)` dataset without
TorchCodec, use the optional Arrow export helper. It can read either an export
folder with `file_name` metadata or `data/processed` with `chunk_audio`
metadata:

```bash
uv run scripts/export_hf_audio_arrow.py data/processed \
  --language moore \
  --output-parquet data/hf/moore/parquet
```

The helper reads `file_name` or `chunk_audio` paths from `metadata.csv`, stores
each audio as `{"bytes": ..., "path": ...}`, and writes a deterministic 90%
`train` / 10% `validation` split by default. It can also push directly with
`--repo-id`.

When a matching segment CSV exists, the helper applies it in memory during
export: only `speech` ranges are embedded in the Hugging Face audio bytes, and
the source audio file is left unchanged. Rows without segment CSVs are still
exported with their original audio. When a segment CSV finds zero speech and
`alignment_report.csv` has a matching span (`char_similarity >= 0.40`,
`mean_log_prob >= -3.5`, `>= 0.25 s`), the exporter falls back to the padded
aligned speech span (disable with `--no-alignment-fallback`). Use
`--no-apply-segments` to ignore segment CSVs.

Segment-aware export keeps real audio padding around speech by default:
`--segment-start-padding 0.15` and `--segment-end-padding 0.25`. Padding into
music is limited to `--music-start-padding 0.05` and `--music-end-padding 0.05`
to avoid clipping words without retaining music beds. Speech ranges separated
by short non-music gaps are merged with `--max-intra-segment-gap 0.50`; music
gaps are merged only when tiny, with `--max-music-gap 0.05`.

The default export is intentionally small for ASR training:

| Column | Purpose |
| --- | --- |
| `audio` | Embedded `Audio(decode=False)` value with `bytes` and `path` |
| `text` | Transcript |
| `language` | Language label |
| `duration` | Chunk duration from metadata |
| `chunk_id` | Stable chunk identifier |
| `record_id` | Source record identifier |
| `content_type` | Source content type |

To add specific metadata columns, repeat `--column`:

```bash
uv run scripts/export_hf_audio_arrow.py data/processed \
  --language moore \
  --column text \
  --column language \
  --column duration \
  --column source_url
```

For a provenance/debug export with every metadata column, use:

```bash
uv run scripts/export_hf_audio_arrow.py data/processed \
  --language moore \
  --include-all-metadata
```

Use one Hugging Face config per dataset:

```bash
uv run scripts/export_hf_audio_arrow.py data/processed \
  --repo-id madoss/faso-speech \
  --config-name moore \
  --language moore

uv run scripts/export_hf_audio_arrow.py data/processed \
  --repo-id madoss/faso-speech \
  --config-name dioula \
  --language dioula

uv run scripts/export_hf_audio_arrow.py data/processed \
  --repo-id madoss/faso-speech \
  --config-name fulfulde \
  --language fulfulde
```

Add dependencies with:

```bash
uv add package-name
```

Add development dependencies with:

```bash
uv add --dev package-name
```

Run checks:

```bash
just lint
just pre-commit
```
