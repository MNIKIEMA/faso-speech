# Data quality logbook

Manual listening notes, transcript fixes, approximate trim spans, and deferred merge
candidates observed during chunk review (`data/processed/metadata_merged.csv`).

## 2026-12-25 — Human review of realigned clips (`metadata_305.csv`) and spot-checks

Synced **261 / 305** human review decisions from `tmp/verify-recuts/metadata_305.csv`
into `data/processed/metadata_merged.csv` (`218` `accepted`, `41` `timing_mismatch`,
`2` `rejected`, `44` remaining `needs_review` in `fulfulde-contes-vol2`).

### Transcript / orthography fixes (applied in `v2.1.0`)

| Chunk ID | Current text | Suggested fix |
| --- | --- | --- |
| `moore-contes-vol3-01-B001-001_060_1bh` | `Tɩ pʋg-yãangã le leoke:` | `Tɩ pʋg-yãangã le leoka:` |
| `moore-contes-vol3-01-B001-001_048_1av` | `T’a Yamne leoke:` | `T’a Yamne leoka:` |
| `moore-contes-vol4-01-B001-001_074_1bv` | `Sõadgã soab sẽn wa n ta pis-nii la a tãabã,` | `Sõadgã soab sẽn wa n ta pis-nii la a tãabo,` |
| `moore-contes-vol5-39-B023-001_076_bx` | `T'a sɩd maan boto.` | `T'a sɩd maan woto.` |

- Pronunciation note: `"yeelame"` is pronounced with a French nasal `"in"` sound in some
  Mooré recordings.

### Audio quality issues

- `moore-contes-vol3-01-B001-001_014_1n-1p` (`"B sẽn tar weoogã kakrã, n tar sõasgã la b baood raadã, b wa n menmame."`): audible breaks in the audio.

### Approximate speech intervals on stretched recuts (`timing_mismatch`)

Intervals below are **approximate UI readings** (not exact cut boundaries) on re-cut
clips where record-mode alignment pulled a boundary across a silence gap or adjacent
utterance. Snap to forced-alignment / silence boundaries inside these windows before
re-cutting.

- **Mooré proverbs (`moore-proverbes-vol1`, 7 clips)**:
  - `moore-proverbes-vol1-01-001-007_004_7d`: `~0–3 s`
  - `moore-proverbes-vol1-01-001-031_006_31f`: `~0–3 s`
  - `moore-proverbes-vol1-01-001-032_005_32e`: `~0–1.5+ s`
  - `moore-proverbes-vol1-01-001-033_003_33c`: `~0–3 s`
  - `moore-proverbes-vol1-01-001-034_003_34c`: `~0–3 s`
  - `moore-proverbes-vol1-01-001-037_003_37c`: `~0–3 s`
  - `moore-proverbes-vol1-01-001-038_003_38c`: `~0–3 s`
- **Mooré devinettes (1 clip)**:
  - `moore-devinettes-15-B015-001_025_1y`: `~0–2 s`
- **Dioula contes (8 clips)**:
  - `dioula-contes-vol1-02-B002-001_003_1c`: `~2–4 s`
  - `dioula-contes-vol1-02-B002-001_015_1o`: `~1.3–3 s`
  - `dioula-contes-vol1-03-B003-001_003_1c`: `~1.2–3 s`
  - `dioula-contes-vol1-05-B005-001_012_1l`: `~0–3 s`
  - `dioula-contes-vol1-05-B005-001_020_1t-1u`: `~1.2–5 s`
  - `dioula-contes-vol2-01-B001-001_095_1cq`: `~1+ s`
  - `dioula-contes-vol2-01-B001-001_134_1ed`: `~1.8+ s`
  - `dioula-contes-vol2-11-B011-001_047_1au-1av`: `~0–3.5 s`
- **Fulfuldé contes & proverbs (6 clips)**:
  - `fulfulde-contes-vol1-05-B005-001_052_1az`: `~0–2.5 s`
  - `fulfulde-contes-vol1-07-B007-001_015_1o`: `~2.5+ s`
  - `fulfulde-contes-vol1-07-B007-001_190_1gh-1gi`: `~1.8+ s`
  - `fulfulde-contes-vol1-11-B011-001_031_1ae`: `~1.8+ s`
  - `fulfulde-contes-vol1-12-B012-001_076_1bx-1by`: `~0–3 s`
  - `fulfulde-proverbes-vol1-01-B001-001_008_1h`: `~6+ s`

### Deferred short / join candidates

Deferred for a later merging pass:

- `moore-contes-vol4-01-B001-001_045_1as` — can be joined with the previous chunk (not merged by current `merge-short` rules).
- `moore-contes-vol4-01-B001-001_080_1cb`, `moore-contes-vol4-01-B001-001_081_1cc` — correct but short; candidates to join with neighbours.
- `moore-contes-vol4-01-B001-001_098_1ct` + `moore-contes-vol4-01-B001-001_099_1cu` — join pair.
- `moore-contes-vol5-15-B057-001_050_ax`, `_051_ay`, `_059_bg` — short clips.
- `moore-contes-vol5-15-B057-001` sentence-completion join pairs (acceptable as-is, nicer joined):
  - `_061_bi-bj` + `_063_bk`
  - `_064_bl` + `_065_bm`
  - `_066_bn` + `_067_bo`
  - `_068_bp` + `_069_bq`
