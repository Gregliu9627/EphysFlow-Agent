# Mandatory Human SUA Curation, Group-Blind Taxonomy & MUA Fallback

## 1. Mandatory Manual SUA Review Gate (`review.py`)
- Automatic screening (`strict_sua`, `usable_responsive`, `excluded`) is triage only — NEVER confirmed single-unit isolation.
- `ephys upstream` generates BOTH a single unified **`derivatives/cohort_unit_review.html`** (recommended for multi-recording cohorts — exports one combined `curation_overrides.csv` with explicit `recording_id` on every row including empty-cohort sentinels) AND per-recording `unit_review.html` + `curation_overrides_template.csv`.
- Every unit review card renders:
  - Mean ± 10–90% waveform envelope with **`0 µV` dashed baseline**, **explicit `µV` y-axis scale ticks**, and **`P2P µV` badge**;
  - Inline **`0–25 ms` ISI histogram SVG** highlighting refractory-period (`< 2 ms`) bins in red (`isi_hist_0_25ms_json`).
- **Rules**: Review can ONLY remove units (never promote excluded units); zero-candidate recordings require explicit `decision=confirm_empty` + reviewer; `ephys resume` verifies SHA-256 bindings on quality table, policy, overrides CSV, `experiment_sheet.xlsx`, `qc`/`lfp` config, and curated export before freezing `bundle_lock.json`.

## 2. Optional Channel-Level MUA Fallback (`enable_channel_mua: true`)
- When strict manual SUA curation leaves 0 single units on low-SNR microwire recordings, enabling `sorting.enable_channel_mua: true` (or Hardware `enable_channel_mua=true`) extracts threshold-crossing channel MUA inside clean spans (`channel_mua_spikes.parquet` & `channel_mua_summary.parquet`), SHA-256 locked in `bundle_lock.json`.
- Standard recipes (`evoked-psth`, `repeated-stim`, `phase-pharmacology`) accept `--use-mua-fallback` to fall back explicitly (never silently!) to locked channel MUA when curated SUA is 0, clearly labeling `entity_type = channel_mua`.

## 3. Anonymous Core Taxonomy (`taxonomy.py`) & Quality Sentinel Exclusion
- Core clustering is strictly **group-blind** and **row-order-invariant** (sorted by `unit_key`).
- `K > 1` (`W1`, `W2`, ...) requires BIC improvement over `K = 1` (`single_waveform_continuum`), min cluster size, silhouette, 80% subsample ARI, Ward agreement, AND **Leave-One-Animal-Out ARI (`leave_one_animal_out_ari >= 0.70`)** so a single outlier animal cannot manufacture fake cell types.
- `SubjectInferenceEngine.aggregate_composition` excludes quality sentinels (`waveform_invalid`, `waveform_ambiguous`) from biological phenotype composition denominators & BH-FDR tests (`n_excluded_quality_units` reported transparently).
- Exploratory `putative_rs_fs_exploratory` width proxies (`<= 0.40 ms` vs `>= 0.45 ms`) remain clearly separated secondary outputs.
