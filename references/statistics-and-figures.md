# Animal-Level Statistics, Small-N Power Diagnostics & Publication Figures Guide

## 1. Statistical Contracts (`SubjectInferenceEngine`)
1. **Animal-level primary inference + retained sub-animal exploratory sensitivity with mandatory caution**:
   - **Primary (recommended)**: Aggregate `entity -> recording_id -> animal_id` (`level="animal"`, default) so biological replicates (`animal_id`) are strictly independent.
   - **Retained sub-animal exploratory mode**: Because small-N in-vivo electrophysiology cohorts can be underpowered at the animal level, sub-animal statistical units (neurons `unit_key`/`unit_id`, electrodes `channel_id`, channel pairs `channel_i`/`channel_j`, or `recording_id`) are **allowed and retained** via `aggregate_to_inference_units(..., level="entity" | "recording")` or direct sub-animal tables in `compare_groups` / `paired_contrasts` (and `--inference-level both|sub_animal` in `ephys analyze`).
   - Whenever sub-animal statistical units are tested, `SubjectInferenceEngine` attaches `statistical_unit_level`, `pseudoreplication_caution=True`, and `caution_note`, emits a `UserWarning`, and `validate_custom_analysis.py` passes (`valid=True`) with a non-blocking **`PSEUDOREPLICATION_CAUTION`** warning. Always present these p/q values as exploratory sensitivity results alongside animal-level summaries and highlight within-animal non-independence (pseudoreplication risk).
2. **Strict 2-stage aggregation (animal-level primary)**: Aggregate `entity -> recording_id` first (using integer sum for `n_entities_aggregated`), then equal-weight `recording_id -> animal_id`.
3. **Complete 0%-preserving composition grids**: Use `aggregate_composition(..., exclude_labels=("waveform_invalid", "waveform_ambiguous"))` so every `(animal_id, cluster_id)` cell exists with `0.0` for absent clusters while quality sentinels never pollute biological denominators.
4. **Small-N power gate & nonparametric power diagnostics**:
   - Below `minimum_n_for_test` (default `6`), report descriptive effect sizes with `p_value = NaN` and `test_status = descriptive_underpowered`.
   - Every statistical table reports `sd`, `sem`, `iqr`, `ci95_low`, `ci95_high`, **`min_achievable_p_value`**, and **`alpha_0p05_achievable`** (explicitly flagging e.g. 3 vs 3 Mann-Whitney where minimum exact p = `0.10 > 0.05`!).
   - Under `paired` 2-group comparisons, `mean_A` and `mean_B` are computed on the exact shared-animal cohort so `mean_B - mean_A == effect_size`; `paired_contrasts` is strictly stratified by `group` under both independent and paired designs.
5. **Single primary test + BH-FDR**: Emit one prespecified primary test per family and report `fdr_q_value`.
6. **Finite-sample repeated-factor omnibus**:
   - `N < 6`: `descriptive_underpowered`.
   - `paired` 2 × M within-subject: exact enumeration of all $2^N$ sign flips ($2^N \le 5000$), else Monte Carlo sign flips.
   - `independent` `6 <= N < 10`: exact animal permutation ($\binom{N}{n_1} \le 5000$), else Monte Carlo.
   - `independent` `10 <= N < 30`: small-sample finite-cluster $F$ (`df_denom = n_animals - n_groups`, `animal_clustered_GEE_bias_reduced_F`) with explicit `fit.converged` verification; `N >= 30`: `robust` GEE.

## 2. Publication Figures & Exit-Contract Manifest
- Use `CustomAnalysisWriter` to atomically pair `.parquet` + `.csv` source tables, non-empty `figures/*.png`/`*.svg`, `produced_files`, `output_fingerprints`, `script_path`, and `bundle_lock.json` SHA-256 in `run_manifest.json`.
- Validate EVERY custom directory (and optionally `--script <custom.py>` for Zero-Fork AST auditing) with `scripts/validate_custom_analysis.py` before reporting results.
