# AGENTS.md

Notes for coding agents (and humans) working on `faso-speech`: collecting and preparing paired audio + text speech data for Burkina Faso languages (Mooré, Dioula, Fulfuldé; French appears as glosses and translations). Read this first, then the module's logbook in [`.agents/logbooks/`](.agents/logbooks/) before changing that module.

## Layout

| Path | What it is |
| --- | --- |
| `src/faso_speech/cli.py` | Typer app `faso-speech`: `catalog`, `discover`, `archive`, `status`, `extract timed`, `preprocess segments`, `preprocess merge-short`, `preprocess align`, `preprocess realign`, `preprocess enhance`, `review` |
| `src/faso_speech/archive.py`, `scraping/`, `parsers/`, `sources/` | Fetching and parsing source pages (Moore Burkina, IPS app-builder pages on `media.ipsapps.org`) |
| `src/faso_speech/extraction.py` | Timed chunk extraction. `METADATA_COLUMNS` defines the `metadata.csv` schema |
| `src/faso_speech/language.py` | Rule-based French detection: `looks_french` (general) and `looks_french_in_moore` (stricter, for Mooré records) |
| `src/faso_speech/merging.py` | `merge-short`: merge chunks under 1.5 s, drop broken timings, keep review decisions |
| `src/faso_speech/alignment.py` | `preprocess align` / `preprocess realign`: CTC forced alignment (`easyaligner` + `omniASR-CTC-300M-v2`) to detect timing drifts and re-cut high-confidence shifted clips (optional `align` extra for `align`) |
| `src/faso_speech/enhancement.py` | `preprocess enhance`: selective, `omniASR`-gated speech enhancement (`nvidia/NVIDIA-NemotronLabs-RE-USE`) for degraded clips into `enhanced_chunks/` (uses optional `align` extra) |
| `src/faso_speech/processing/` | inaSpeechSegmenter segmentation and the older prototype scripts |
| `src/faso_speech/review_ui.py` | Dash review app; writes decisions back into the CSV it opened |
| `scripts/` | Builders and exporters (`export_hf_audio_arrow.py`, `build_faso_speech_plus.py`, ...), run with `uv run scripts/<name>.py` |
| `dataset_cards/` | Hugging Face dataset cards (arrives with the `add-speaker-ids` branch) |
| `metadata/` | Tracked hand-made metadata, e.g. `speakers.csv` (arrives with `add-speaker-ids`) |
| `.agents/logbooks/` | One logbook per module: decisions, quirks, fixes, open limitations (existing ones are on `add-speaker-ids`; create the folder if it is missing) |
| `docs/` | [`DESIGN.md`](docs/DESIGN.md) (architecture, schemas, CLI), [`PLAN.md`](docs/PLAN.md) (phases), [`NOTES.md`](docs/NOTES.md), [`data-source.md`](docs/data-source.md) |
| `tests/` | pytest suite (CPU only, no network) |

The repo root also has untracked personal notes (`*.md` drafts, `hf_quicktest.py`, ...). Leave them alone and never commit them; stage files explicitly.

## Setup and commands

```bash
uv sync --all-groups     # dev env (just install)
uvx prek install         # hooks (uv-lock, ruff, merge conflicts, line endings)

just format      # uvx ruff format src
just lint        # uvx ruff check src --fixable all
just typecheck   # uvx ty check
just test        # uv run pytest
```

- Ruff line length is 100. Older code still has lint errors: fix the files you touch, don't mass-fix others.
- **ty**: compare the diagnostics on the files you touch before and after a change, rather than expecting a clean run.
- Run `just test` locally before every PR. CI (`.github/workflows/prek.yml`) only runs prek, not pytest.
- Audio work needs `ffmpeg` / `ffprobe` on `PATH`; tests that touch audio should not shell out to them.

## Communication & Commits

- **Branch from `main`**, with a prefix: `feature/` (or `feat/`), `fix/`, `docs/`, `test/`, `chore/`, `refactor/`, `data/`. Don't stack unrelated work on another feature branch.
- **Commit messages**: Conventional Commits (`feat(merging): ...`, `fix(language): ...`). No AI attribution lines.
- When an agent creates a PR or issue, add the `agent-generated` label.
- Comments by agents on PRs/issues must begin with 🤖, unless the user has explicitly approved the exact text. This only applies to comments — never use a 🤖 marker in a commit message or PR/issue body.
- When using gh to inspect issues or PRs, use the `--json <fields>` flag or an explicit narrowing flag, such as `--comments`. Avoid plain `gh issue view` / `gh pr view`.
- **PRs are squash-merged** with the branch deleted (`gh pr merge <n> --squash --delete-branch`). PR descriptions end with a test plan saying what was run and what wasn't (e.g. "full re-extraction not rerun", "HF export not run").
- **Logbooks**: when a change reveals a data quirk or makes a decision, add a dated entry (newest on top) to the module's logbook under `.agents/logbooks/`.

## Data

- `data/`, `tmp/` and all audio (`*.wav`, `*.mp3`, `*.flac`) are gitignored. **Never commit data**; regenerated CSVs and chunks stay local.
- Don't read or print `.env`.
- `data/raw_sources/` is the immutable source of truth (`index.csv`, one folder per record with `app.html`, `audio.mp3`, `timings.csv`, `text.csv`, `metadata.json`). Fix problems in processing code, never by editing raw files.
- `data/processed/metadata.csv` and `metadata_merged.csv` can hold human review decisions (`status`, `review_note`). Back them up or preserve those fields before any bulk rewrite. `merge-short` carries them over by `chunk_id` unless `--discard-reviews` is given.
- To inspect Hugging Face datasets, use the dataset viewer API or README metadata, not parquet downloads.

## Pipeline

1. **Archive**: `faso-speech archive` saves raw pages, timings, text and audio to `data/raw_sources/`.
2. **Extract**: `faso-speech extract timed` cuts one chunk per timed text block into `data/processed/<lang>/<type>/timed_chunks/` and writes `metadata.csv`. French glosses in Mooré records are relabelled here.
3. **Preprocess**: `preprocess segments` writes inaSpeechSegmenter CSVs; `preprocess merge-short` writes `merged_chunks/`, `metadata_merged.csv` and `merge_report.csv`; `preprocess align` (optional `--extra align`) writes `alignment_report.csv` and optionally flags drifted candidates; `preprocess realign` re-cuts high-confidence drifted clips into `realigned_chunks/` and clears stale segment CSVs; `preprocess enhance` selectively denoises degraded clips into `enhanced_chunks/` gated by `omniASR` similarity.
4. **Review**: `faso-speech review <metadata csv>`.
5. **Export**: `scripts/export_hf_audio_arrow.py` (reads `chunk_audio`; applies segment CSVs in memory unless `--no-apply-segments`, falling back to `alignment_report.csv` spans on zero-speech chunks unless `--no-alignment-fallback`).

## Data quirks

- Source pages time each text block separately, so quote lead-ins ("X said :") and interjections become ~1 s clips. `merge-short` merges same-language neighbours (gap ≤ 0.5 s, total ≤ 30 s).
- Some timings are broken (≤ 0.1 s, often a stray `.`). When the block has real text, the words are usually inside a neighbouring clip: `merge-short` drops the block and flags both neighbours `needs_review`.
- Source language tags are not always right: French gloss fragments in Mooré records can be tagged Mooré. Mooré shares short words with French (`la`, `ne`, `a`, `sa`, `ma`) and sometimes uses circumflex letters (`Ând`), so plain French word matching misfires on Mooré. Run any language-rule change over the whole `metadata.csv` and list what it relabels before enabling it.
