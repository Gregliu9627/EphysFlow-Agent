# `ephysflow.downstream` Guardrailed Primitives & `CustomAnalysisWriter` API Reference

Every bespoke downstream Python script authored by the agent MUST load frozen upstream data via `load_canonical_bundle()` (which requires zero `spikeinterface` imports on CPU!) and write outputs transactionally via `CustomAnalysisWriter`:

```python
from ephysflow.downstream import (
    load_canonical_bundle,
    bundle_lock_path,
    CustomAnalysisWriter,
    ExposureClock,
    EventEpochEngine,
    SubjectInferenceEngine,
    PhenotypeTaxonomyEngine,
    assert_inference_unit_table,
    bh_fdr,
    hedges_g,
)
```

## 1. `load_canonical_bundle(derivatives_dir, verify_hashes=True)`
- Verifies SHA-256 of `recordings.csv`, `events.csv`, optional `epochs.csv`/`regions.csv`/`geometry.csv`, and every locked per-recording QC, bad-interval, manual curation, spike-train, template, and LFP artifact against `derivatives/bundle_lock.json`.
- **Core accessors**: `bundle.recording_ids`, `bundle.recordings`, `bundle.events`, `bundle.epochs`, `bundle.regions`, `bundle.curated_units(rec_id)`, `bundle.unit_spike_trains(rec_id)` (preserves 0-spike curated units!), `bundle.bad_intervals(rec_id)`, `bundle.clean_interval_map(rec_id)`, `bundle.lfp_band_power(rec_id)`, `bundle.lfp_aperiodic(rec_id)`, `bundle.lfp_coupling(rec_id)`, `bundle.event_pre_onset_phases(rec_id)`.
- **Section B locked-bundle accessors & Zero-Fork on-demand methods**:
  - `bundle.lfp_traces(rec_id)` -> `{"traces_uV", "fs_hz", "channel_ids", "start_time_s", "rereference_mode"}` (from locked `lfp_trace_1khz.npz`).
  - `bundle.lfp_epoch_band_power(rec_id)`, `bundle.lfp_state_windows(rec_id)`, `bundle.spike_field_ppc(rec_id)`.
  - `bundle.channel_mua_summary(rec_id)` & `bundle.channel_mua_spike_trains(rec_id)` (optional MUA fallback stream when `enable_channel_mua=true`).
  - `bundle.compute_event_pre_onset_phases(rec_id, band_hz=(6.0, 10.0), event_name=None)` — strictly causal FIR+AR pre-onset phase on ANY custom frequency band directly from locked `lfp_trace_1khz.npz` + `bad_intervals` (Zero-Fork!).
  - `bundle.compute_spike_field_ppc(rec_id, bands={"theta": (6.0, 10.0)}, min_spikes=10)` — unbiased Vinck Spike-Field PPC on ANY custom bands directly from locked `lfp_trace_1khz.npz` + `unit_spike_trains`.

## 2. `CustomAnalysisWriter(bundle, output_dir, command="custom:my_analysis", config=..., extra=...)`
Transactional context manager that stages writes in a temp directory, automatically pairs every table as `.parquet` + `.csv`, saves figures under `figures/`, computes `produced_files` + `output_fingerprints` SHA-256 maps, binds `bundle.pinned_input_fingerprints`, writes `run_manifest.json`, and atomically commits (or rolls back cleanly on exception!):
```python
with CustomAnalysisWriter(
    bundle, output_dir, command="custom:my_analysis",
    config={"event_name": "stim", "minimum_n_for_test": 6},
    extra={"expected_analysis_labels": ["baseline", "treatment"], "script_path": str(Path(__file__).resolve())},
) as writer:
    writer.write_table("unit_rates", unit_df)
    writer.write_table("animal_summary", animal_df)
    writer.write_table("group_statistics", stats_df)
    writer.save_figure("summary_plot", fig)  # saves PNG + SVG under figures/
```

## 3. `ExposureClock.from_bundle(bundle, rec_id, domain="WBC")`
- Automatically honors `GLOBAL + WBC` masks AND per-unit `clean_interval_map` seam-guarded `analysis_*` spans.
- `clock.build_sliding_windows(start_s, stop_s, window_s, step_s=..., min_valid_fraction=0.5, phase=...)`
- `clock.measure_spike_trains(trains, windows, entity_column="unit_key", window_id_column="window_id", mask_key_by_entity=..., min_valid_fraction=0.0, min_valid_duration_s=0.0)` — returns `valid_fraction` and gates underexposed windows to `NaN`.
- **Anti-pattern (PROHIBITED)**: `len(spikes) / (stop - start)` or `spikes_df.groupby("unit_key")` (drops silent `0.0 Hz` units and ignores masks!).

## 4. `EventEpochEngine(clock, overlap_policy="exclude", min_valid_fraction=0.75)`
- Anchors PSTH bin edges at `t = 0.0` (whenever `pre_s >= bin_s`), guards partial-sliver bins via `min_bin_valid_fraction=0.20` / `min_bin_valid_s=0.005`, emits `early_phasic_window_blanked` audit column, and preserves 0-valid-trial curated units in `unit_psth_curves` (`n_trials_valid=0`, `NaN` rates).

## 5. `SubjectInferenceEngine(bundle.recordings, experimental_design=bundle.experimental_design, minimum_n_for_test=6)`
- `aggregate_to_inference_units(df, label_column=..., level="animal"|"recording"|"entity")`: default `level="animal"` enforces strict `entity -> recording -> animal_id` equal-weight hierarchy (supports `unit_key`, `channel_id`, and pairwise `(channel_i, channel_j)` / `(source, target)`). Passing `level="entity"` or `level="recording"` retains sub-animal statistical units with explicit `pseudoreplication_caution=True` and `caution_note` (passing `validate_custom_analysis.py` with non-blocking `PSEUDOREPLICATION_CAUTION` warning).
- `aggregate_composition(unit_assignments, cluster_column="waveform_cluster", exclude_labels=("waveform_invalid", "waveform_ambiguous"))`: excludes quality sentinels from biological denominators and builds complete 0%-preserving `animal x cluster` grid.
- `compare_groups`, `paired_contrasts` (group-stratified under both independent & paired designs!), `difference_in_differences`, and `repeated_factor_omnibus` (exact permutation `6 <= N < 10`, finite-cluster F `bias_reduced` GEE `10 <= N < 30` with `fit.converged` check, robust GEE `N >= 30`), all emitting `sd`, `sem`, `iqr`, `ci95_low`, `ci95_high`, `min_achievable_p_value`, and `alpha_0p05_achievable`.

## 6. `PhenotypeTaxonomyEngine(random_seed=1729)`
- `assigned, diag, meta = tax.fit_waveform_strata(units_df, recordings_df=bundle.recordings)` — deterministic row-order-invariant `W1, W2, ...` or `single_waveform_continuum`, gated by BIC, silhouette, 80% subsample ARI, Ward agreement, AND Leave-One-Animal-Out ARI (`leave_one_animal_out_ari >= 0.70`).
