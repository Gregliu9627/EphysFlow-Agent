# `ephysflow.downstream` Guardrailed Primitives & `CustomAnalysisWriter` Exact API Reference

Every bespoke downstream Python script authored by the agent MUST load frozen upstream data via `load_canonical_bundle()` (zero `spikeinterface` imports on CPU!) and write outputs transactionally via `CustomAnalysisWriter`.

> **Parameter Naming Convention**: Python APIs use `_s` suffixes (`pre_s`, `post_s`, `baseline_start_s`, `bin_s`, `window_s`, `step_s`), while `ephys analyze` CLI flags use `--*-sec` (`--pre-sec`, `--post-sec`, `--baseline-start-sec`, `--bin-sec`). Notice keyword-only `*` separators below!

```python
from ephysflow.downstream import (
    BUNDLE_LOCK_NAME,
    SUB_ANIMAL_CAUTION_MESSAGE,
    CanonicalEphysBundle,
    CustomAnalysisWriter,
    ExposureClock,
    EventEpochEngine,
    SubjectInferenceEngine,
    PhenotypeTaxonomyEngine,
    assert_inference_unit_table,
    bh_fdr,
    bundle_lock_path,
    compute_unit_adaptation_slopes,
    extract_trial_number,
    fit_centered_slope,
    freeze_canonical_bundle,
    has_sufficient_valid_duration,
    hedges_g,
    load_canonical_bundle,
    resolve_ordered_epoch_phases,
    sort_trial_labels,
    trial_label_sort_key,
    validate_min_valid_fraction,
)
```

---

## 1. Bundle Loading & Accessors (`CanonicalEphysBundle`)

### `load_canonical_bundle(derivatives: str | Path, *, verify_hashes: bool = True) -> CanonicalEphysBundle`
- Verifies SHA-256 of `recordings.csv`, `events.csv`, optional `epochs.csv`/`regions.csv`/`geometry.csv`/`hardware_topology.json`, and every locked per-recording QC, bad-interval, manual curation, `clean_interval_map`, spike-train, template, and LFP artifact against `derivatives/bundle_lock.json`.
- Also available: `bundle_lock_path(derivatives: str | Path) -> Path` and `freeze_canonical_bundle(derivatives, *, experimental_design, electrode_type, sorting_mode, sorter, curation_cfg, recording_is_animal=False, hardware_cfg=None, pipeline_cfg=None) -> CanonicalEphysBundle`.

### Properties & Methods on `CanonicalEphysBundle`
- **Metadata attributes**: `bundle.derivatives`, `bundle.lock_path`, `bundle.lock_sha256`, `bundle.pinned_input_fingerprints`, `bundle.experimental_design`, `bundle.recording_ids`, `bundle.recordings`, `bundle.events`, `bundle.epochs`, `bundle.regions`, `bundle.geometry`.
- **Per-recording accessors**:
  - `bundle.entry(recording_id: str) -> dict[str, Any]`
  - `bundle.recording_duration_s(recording_id: str) -> float`
  - `bundle.stream_coverage_s(recording_id: str, *, domain: str = "WBC") -> tuple[float, float]`
  - `bundle.lfp_source_domain(recording_id: str) -> str` (`"WBC"` or `"LFP"`)
  - `bundle.channel_qc(recording_id: str) -> pd.DataFrame`
  - `bundle.bad_intervals(recording_id: str) -> pd.DataFrame`
  - `bundle.clean_interval_map(recording_id: str) -> pd.DataFrame`
  - `bundle.curated_units(recording_id: str) -> pd.DataFrame`
  - `bundle.unit_spike_trains(recording_id: str) -> dict[str, np.ndarray]` (preserves 0-spike curated units!)
  - `bundle.waveform_templates(recording_id: str) -> pd.DataFrame`
  - `bundle.drift_summary(recording_id: str) -> dict[str, Any] | None`
  - `bundle.lfp_notch_sensitivity(recording_id: str) -> pd.DataFrame | None` returns the optional locked comparison of spectral estimates across notch settings.
  - `bundle.lfp_band_power(recording_id: str) -> pd.DataFrame | None`
  - `bundle.lfp_aperiodic(recording_id: str) -> pd.DataFrame | None`
  - `bundle.lfp_coupling(recording_id: str) -> pd.DataFrame | None`
  - `bundle.lfp_epoch_band_power(recording_id: str) -> pd.DataFrame | None`
  - `bundle.lfp_state_windows(recording_id: str) -> pd.DataFrame | None`
  - `bundle.event_pre_onset_phases(recording_id: str) -> pd.DataFrame | None`
  - `bundle.spike_field_ppc(recording_id: str) -> pd.DataFrame | None`
  - `bundle.channel_mua_summary(recording_id: str) -> pd.DataFrame | None`
  - `bundle.channel_mua_spike_trains(recording_id: str) -> dict[str, np.ndarray]`
- **Locked decimated trace & Zero-Fork on-demand methods**:
  - `bundle.lfp_traces(recording_id: str) -> dict[str, Any] | None`: returns `{"traces_uV", "fs_hz", "channel_ids", "start_time_s", "rereference_mode", "causal_traces_uV", "causal_nonfinite_mask", "causal_fs_hz", "raw_fs_hz", "decimation_step", "causal_aa_delay_samples", "notch_mode", "fixed_notches_hz", "auto_notch_candidates_hz"}`.
  - `bundle.compute_event_pre_onset_phases(recording_id: str, *, band_hz: tuple[float, float] = (6.0, 10.0), event_name: str | None = None, filter_cycles: float = 3.0) -> pd.DataFrame`: strictly causal odd-reflected FIR + AR forecast pre-onset phase on any custom band directly from `lfp_trace_1khz.npz` (`causal_traces_uV` + `causal_nonfinite_mask`).
  - `bundle.compute_spike_field_ppc(recording_id: str, *, bands: dict[str, tuple[float, float]] | None = None, edge_trim_sec: float = 2.0, min_spikes: int = 10, prefer_other_channel_in_region: bool = True) -> pd.DataFrame`: unbiased Vinck Spike-Field PPC on default 6 bands (including `high_gamma_55_90`) or custom bands, with bipolar constituent region lookup, single-channel (`cap=1`) Euclidean-nearest LFP pairing (eliminating laminar dipole cancellation), and single-band streaming RAM efficiency.

---

### Publication and advanced analysis

Use `from ephysflow.downstream import publication` for the 183 mm publication API. Call `publication.save(writer, stem, draw, *args, sources=[...])` with the source table stems. Draw functions include `population`, `examples`, `phases` and `phenotype`. Example and population plates accept one or two distinct events. More comparisons need separate plates. See the [preset guide](publication-presets.md).

Use `from ephysflow.downstream.advanced import run_advanced`. The function accepts derivatives and an optional output directory followed by keyword arguments for tier, events, windows, thresholds, target labels, probe axis and seed. Use `script_path=Path(__file__)` when invoking from a custom playbook. The [advanced guide](advanced-analysis.md) documents input and output contracts. Run in a separate directory per review scope.

## 2. `CustomAnalysisWriter`

An external label file may be pinned with `auxiliary_inputs={str(path.resolve()): input_fingerprint(path)}` using `ephysflow.provenance.input_fingerprint`. Use paths outside the output directory. These additional fingerprints cannot replace locked inputs.

```python
CustomAnalysisWriter(
    bundle: CanonicalEphysBundle,
    output_dir: str | Path,
    *,
    command: str,
    config: Mapping[str, Any] | None = None,
    extra: Mapping[str, Any] | None = None,
    script_path: str | Path | None = None,
    legacy_owned_files: Sequence[str] = (),
    auxiliary_inputs: Mapping[str, Mapping[str, Any]] | None = None,
)
```
Transactional context manager that stages files in a temp directory, pairs every table as `.parquet` + `.csv`, saves figures under `figures/`, computes POSIX `produced_files` + `output_fingerprints` SHA-256 maps, pins `bundle.pinned_input_fingerprints`, writes `run_manifest.json`, and atomically commits (or rolls back on exception):
- `writer.write_table(stem: str, df: pd.DataFrame) -> tuple[Path, Path]`
- `writer.write_json(filename: str, payload: Any) -> Path`
- `writer.save_figure(stem: str, fig: Any, *, formats: Sequence[str] = ("png", "svg"), dpi: int = 200, close: bool = True) -> list[Path]`
- `writer.write_figure_svg(filename: str, svg_text: str) -> Path`
- `writer.register_file(staged_path: str | Path, *, is_figure: bool = False) -> Path`
- `writer.set_extra(key: str, value: Any) -> None`

```python
from pathlib import Path
with CustomAnalysisWriter(
    bundle, output_dir,
    command="custom:my_analysis",
    config={"event_name": "stim", "minimum_n_for_test": 6},
    extra={"expected_analysis_labels": ["baseline", "treatment"]},
    script_path=Path(__file__).resolve(),
) as writer:
    writer.write_table("unit_rates", unit_df)
    writer.write_table("animal_summary", animal_df)
    writer.write_table("group_statistics", stats_df)
    writer.save_figure("summary_plot", fig)
```

---

## 3. `ExposureClock`

```python
ExposureClock(
    recording_id: str,
    total_duration_s: float,
    *,
    bad_intervals: pd.DataFrame | None = None,
    domain: str = "WBC",
    channel_ids: Sequence[str] | None = None,
    pad_s: float = 0.0,
    analysis_spans_by_mask_key: Mapping[str, Sequence[tuple[float, float]]] | None = None,
    active_start_s: float = 0.0,
    active_stop_s: float | None = None,
)
```
- **Recommended constructor**: `ExposureClock.from_bundle(bundle: Any, recording_id: str, *, domain: str = "WBC", pad_s: float | None = None) -> ExposureClock` — automatically loads `GLOBAL + domain` masks (inheriting the locked `bundle.lock_payload["qc_mask_padding_sec"]` when `pad_s=None`) AND per-unit `clean_interval_map` seam-guarded spans.
- `clock.clean_spans(start_s: float, stop_s: float, *, mask_key: str | None = None, stream_wide_only: bool = False) -> list[tuple[float, float]]`
- `clock.valid_duration(start_s: float, stop_s: float, *, mask_key: str | None = None, stream_wide_only: bool = False) -> float`
- `clock.build_sliding_windows(start_s: float, stop_s: float, window_s: float, *, step_s: float | None = None, min_valid_fraction: float = 0.5, phase: str = "custom", prefix: str = "win", mask_key: str | None = None) -> pd.DataFrame`
- `clock.measure_spike_trains(entity_spikes: Mapping[str, np.ndarray], windows: pd.DataFrame, *, entity_column: str = "unit_key", window_id_column: str = "window_id", mask_key_by_entity: Mapping[str, str] | None = None, burst_isi_s: float = 0.015, min_valid_fraction: float | None = None, min_valid_duration_s: float | None = None) -> pd.DataFrame`
  - Returns `valid_duration_s`, `valid_fraction`, `n_spikes`, `firing_rate_hz`, `burst_rate_per_min`, `isi_median_s`, `isi_cv`, `isi_cv2`, `isi_lv`, `burst_isi_fraction`; gates underexposed windows to `NaN` when `min_valid_fraction` / `min_valid_duration_s` are supplied.
- **Anti-pattern (PROHIBITED)**: `len(spikes) / (stop - start)` or `spikes_df.groupby("unit_key")` (drops silent `0.0 Hz` units and ignores masks!).

---

## 4. `EventEpochEngine`

```python
EventEpochEngine(
    clock: ExposureClock,
    *,
    overlap_policy: str = "exclude",
    min_valid_fraction: float = 0.75,
)
```
- `ev_engine.audit_event_overlaps(events: pd.DataFrame, *, event_name: str, baseline_start_s: float, baseline_stop_s: float, response_start_s: float, response_stop_s: float, check_cross_event_names: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]`
- `ev_engine.build_onset_relative_epochs(events: pd.DataFrame, *, event_name: str, rules: Mapping[str, tuple[float, float]]) -> pd.DataFrame`
- `ev_engine.measure_event_responses(entity_spikes: Mapping[str, np.ndarray], events: pd.DataFrame, *, event_name: str, pre_s: float, post_s: float, baseline_start_s: float, baseline_stop_s: float, response_start_s: float, response_stop_s: float, bin_s: float = 0.25, min_bin_valid_fraction: float = 0.2, min_bin_valid_s: float = 0.005, entity_column: str = "unit_key", mask_key_by_entity: Mapping[str, str] | None = None, reject_blanked_early_phasic: bool = False, check_cross_event_names: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]`
  - Returns `(trials_df, unit_summary_df, psth_curves_df)`. Anchors PSTH bin edges at `t = 0.0` (when `pre_s >= bin_s`), guards partial-sliver bins, emits `early_phasic_window_blanked` / `early_phasic_blanked_trials`, computes width-weighted PSTH `baseline_z_rate` (with across-trial SEM fallback for short `<2`-bin baselines), and preserves 0-valid-trial curated units.

---

## 5. `SubjectInferenceEngine`

```python
SubjectInferenceEngine(
    recordings: pd.DataFrame,
    *,
    experimental_design: str = "independent",
    minimum_n_for_test: int = 6,
    random_seed: int = 1729,
)
```
- `inf.aggregate_to_inference_units(entity_or_recording_table: pd.DataFrame, *, label_column: str | None = None, default_label: str = "overall", entity_agg: str = "mean", passthrough_recording_cols: Sequence[str] = ("treatment_arm",), level: str = "animal") -> pd.DataFrame`
  - Default `level="animal"` enforces strict `entity -> recording_id -> animal_id` equal recording weight. Passing `level="entity"` or `level="recording"` retains sub-animal units with `pseudoreplication_caution=True` + `SUB_ANIMAL_CAUTION_MESSAGE`.
- `inf.aggregate_composition(unit_assignments: pd.DataFrame, *, cluster_column: str, clusters: Sequence[str] | None = None, entity_column: str = "unit_key", exclude_labels: Sequence[str] = ("waveform_invalid", "waveform_ambiguous")) -> pd.DataFrame`
  - `cluster_column` is required (keyword-only). Excludes quality sentinels from biological denominators (even if 100% of units are quality sentinels, raising ValueError rather than testing sentinels!) and builds a complete 0%-preserving `animal x cluster` grid.
- `inf.compare_groups(inference_table: pd.DataFrame, *, value_column: str, group_order: Sequence[str] | None = None, primary_test: str = "auto") -> pd.DataFrame`
- `inf.paired_contrasts(inference_table: pd.DataFrame, contrasts: Sequence[tuple[str, str]], *, value_column: str, group_filter: str | None = None, stratify_by_group: bool | None = None, primary_test: str = "wilcoxon_paired", fdr_scope: str = "within_group") -> pd.DataFrame`
  - **Direction convention**: each contrast tuple `(ref_label, comp_label)` computes **`comp_label - ref_label`** (formatted as `f"{comp_label}_vs_{ref_label}"`). When multiple `group` arms are present, BH-FDR (`fdr_q_value`) defaults to per-arm `fdr_scope="within_group"` (or `"global"` across all arms jointly).
- `inf.difference_in_differences(inference_table: pd.DataFrame, *, pre_label: str, post_label: str, value_column: str, arm_column: str = "group", vehicle_arm: str = "Vehicle", treatment_arm: str = "Drug") -> pd.DataFrame`
- `inf.repeated_factor_omnibus(inference_table: pd.DataFrame, *, value_column: str, n_permutations: int = 1000, exact_max_perms: int = 5000) -> pd.DataFrame`
  - Exact sign-flip / animal permutation for paired or small-N (`6 <= N < 10`, including multinomial enumeration for `>2` groups), and Hotelling-adjusted finite-cluster GEE F-test (`use_f=False`, `p_within = M - 1`, `df_denom = N - G - p_within + 1 >= 4` and `q < N - G`, falling back to animal permutation otherwise) for `N >= 10`.

---

## 6. `PhenotypeTaxonomyEngine`

```python
PhenotypeTaxonomyEngine(
    *,
    k_max: int = 4,
    min_cluster_size: int = 5,
    min_silhouette: float = 0.25,
    min_bic_improvement: float = 10.0,
    min_subsample_ari: float = 0.75,
    min_loao_ari: float = 0.7,
    min_method_agreement_ari: float = 0.7,
    min_posterior: float = 0.8,
    n_subsamples: int = 40,
    random_seed: int = 1729,
)
```
- `tax.fit_feature_strata(units_df, features, *, family, recordings_df)` returns the assignment table, diagnostics and selection information for `activity` or `response`. Pass finite numeric features excluding subject, treatment and unit identifiers. The advanced presets run separate fits on both halves and evaluate replication.
- `tax.fit_waveform_strata(units_df: pd.DataFrame, *, recordings_df: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]`
  - Group-blind, row-order-invariant `W1, W2, ...` or `single_waveform_continuum`. Accepts canonical feature column aliases (`negative_half_width_ms_upsampled`/`half_width_ms_upsampled`, `peak_to_trough_ratio_upsampled`/`peak_to_trough_ratio`), uses per-fold `StandardScaler`, requires post-posterior `min_confident_cluster_size >= min_cluster_size`, never prefers strictly worse-BIC higher $K$, enforces multi-animal occupancy for `>= 2` animals, and worst-case `min(loao_aris)` for `>= 3` animals.
- `PhenotypeTaxonomyEngine.annotate_exploratory_rs_fs(units_df: pd.DataFrame, *, narrow_max_ms: float = 0.4, broad_min_ms: float = 0.45) -> pd.DataFrame`

---

## 7. Standalone Downstream Helpers (`ephysflow.downstream.__all__`)

- `assert_inference_unit_table(table: pd.DataFrame, *, unit_column: str = "inference_unit_id", label_column: str = "analysis_label", strict_animal_only: bool = False) -> list[str]`
- `bh_fdr(values: Sequence[float]) -> np.ndarray`
- `hedges_g(x_treatment: np.ndarray, x_control: np.ndarray) -> float`
- `fit_centered_slope(xs: Sequence[float] | np.ndarray, ys: Sequence[float] | np.ndarray) -> float`
- `compute_unit_adaptation_slopes(trials_df: pd.DataFrame) -> pd.DataFrame`
- `resolve_ordered_epoch_phases(epochs: pd.DataFrame, *, baseline_phase: str | None = None, treatment_phase: str | None = None) -> list[str]`
- `extract_trial_number(label: Any) -> int | None`
- `trial_label_sort_key(label: Any) -> tuple[int, str, int, str]`
- `sort_trial_labels(labels: Iterable[Any]) -> list[str]`
- `has_sufficient_valid_duration(valid_duration_s: float, nominal_duration_s: float, min_valid_fraction: float = 0.5) -> bool`
- `validate_min_valid_fraction(min_valid_fraction: Any) -> float`

Use `ephysflow.downstream.quality.reviewed_overlaps(bundle, recording_id)` for a read-only coincidence screen within the retained roster on simultaneous clean WBC spans. Its table contains flagged pairs only. A zero count cannot rule out excluded partners, low-count pairs or other sorting errors. Only upstream processing has access to every sorted cluster.
