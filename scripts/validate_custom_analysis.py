#!/usr/bin/env python3
"""Mandatory Exit-Contract Validator for AI-Authored & Personalized Downstream Ephys Analyses.

Every custom analysis directory produced under `EphysFlow-Agent` MUST pass all 6
scientific & provenance contracts before results are reported to the researcher:

1. Locked `CanonicalEphysBundle` (`derivatives/bundle_lock.json`) exists & passes SHA-256 verification.
2. `run_manifest.json` exists in `<output_dir>`, binds the current SHA-256 of `bundle_lock.json`,
   and has zero stale inputs.
3. Pseudoreplication transparency & caution: inferential tables (`p_value` / `fdr_q_value` /
   `q_value` / `p_adj`) at sub-animal level (`unit_id`, `unit_key`, `channel_id`, `electrode_id`,
   `recording_id`, `pseudoreplication_caution=True`, etc.) are RETAINED (non-blocking) with an
   explicit `PSEUDOREPLICATION_CAUTION` warning reminding researchers of within-animal
   non-independence alongside primary animal-level summaries.
4. Value-level Parquet/CSV parity: paired `.parquet` and `.csv` tables sharing a stem MUST match
   not only in row count & columns, but in ACTUAL cell values (numeric within 1e-5, strings exact).
5. Protocol, grid, region & denominator fidelity recomputed from the locked bundle:
   - Non-sparse recording tables cover every recording in `bundle.recording_ids`.
   - Subject/animal summary tables (`inference_unit_id`, `analysis_label`) have no duplicate keys,
     cover all expected `animal_id` replicates, and preserve complete `(animal_id, label)` grids
     when `expected_analysis_labels` is declared or table is multi-label per cohort.
   - Rate tables carrying `firing_rate_hz` / `burst_rate_per_min` at `(entity, window)` granularity
     carry `valid_duration_s`, emit `NaN` whenever `valid_duration_s <= 0`, preserve complete
     rectangular `entity x window` grids retaining every curated silent `0.0 Hz` unit, AND their
     `valid_duration_s` values are RECOMPUTED against `ExposureClock.from_bundle(bundle, rid)`!
   - Any channel table carrying `(recording_id, channel_id, region)` is verified against
     `bundle.regions` per `(recording_id, channel_id)` (catching cross-recording region corruption!).
6. Non-empty figure files (`figures/*.png`, `*.svg`, `*.pdf`) paired with non-empty `.csv` source data.
"""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import re
from typing import Any, Sequence

import numpy as np
import pandas as pd

from ephysflow.contracts import read_table
from ephysflow.downstream import (
    EventEpochEngine,
    ExposureClock,
    SubjectInferenceEngine,
    bundle_lock_path,
    compute_unit_adaptation_slopes,
    has_sufficient_valid_duration,
    load_canonical_bundle,
    resolve_ordered_epoch_phases,
    sort_trial_labels,
    validate_min_valid_fraction,
)
from ephysflow.intervals import mask_times_to_intervals, total_interval_duration
from ephysflow.lfp import pairwise_phase_consistency
from ephysflow.provenance import full_sha256, read_run_manifest, stale_manifest_inputs

_INFERENTIAL_COLS = frozenset(
    {
        "p_value", "fdr_q_value", "q_value", "p_adj", "wilcoxon_p", "welch_p", "mannwhitney_p",
        "p_val", "pval", "q_val", "qval", "padj", "p_fdr", "ttest_p", "anova_p",
        "kruskal_p", "friedman_p", "perm_p", "lmm_p", "gee_p",
    }
)
_FORBIDDEN_ENTITY_COLS = frozenset(
    {
        "unit_id", "unit_key", "channel_id", "electrode_id", "spike_index", "source", "target",
        "channel_i", "channel_j", "pair_key", "unit_a", "unit_b", "trial_index",
        "event_id", "epoch_id", "window_id", "bin_index", "recording_id", "session_id",
        "shank_id", "tetrode_id", "cluster_id",
    }
)
_RATE_COLS = ("firing_rate_hz", "burst_rate_per_min")
_GRID_ENTITY_COLS = ("unit_key", "unit_id", "channel_id")
_GRID_WINDOW_COLS = ("window_id", "epoch_id", "event_id")

_PIPELINE_METRIC_COLS = frozenset(
    {
        "firing_rate_hz",
        "burst_rate_per_min",
        "delta_rate_hz",
        "baseline_rate_hz",
        "response_rate_hz",
        "valid_duration_s",
        "baseline_valid_duration_s",
        "response_valid_duration_s",
        "band_power",
        "band_power_fraction",
        "covered_band_power_fraction",
        "aperiodic_exponent",
        "coherence",
        "wpli_debiased",
        "ppc",
        "plv",
        "orth_amplitude_envelope_correlation",
        "spike_field_ppc",
        "phase_ppc",
        "evoked_response_probability",
        "adaptation_slope_hz_per_trial",
        "adaptation_slope_hz_per_min",
        "own_last_minus_first_delta_hz",
        "t50_onset_s",
        "steady_state_rate_hz",
        "steady_state_delta_hz",
        "plateau_iqr_hz",
        "cluster_fraction",
        "inference_unit_id",
    }
)
_KNOWN_ARTIFACT_PREFIXES = (
    "unit_",
    "animal_",
    "lfp_",
    "group_x_",
    "phase_",
    "kinetics_",
    "steady_state_",
    "adaptation_",
    "first_vs_last_",
    "vehicle_did",
    "recording_sua_",
    "waveform_",
    "phenotype_",
    "paired_",
    "spike_field_",
)
_KNOWN_ARTIFACT_SUFFIXES = (
    "_statistics",
    "_omnibus",
    "_contrasts",
    "_paired",
    "_kinetics",
    "_timecourse",
    "_trajectory",
    "_slopes",
    "_rates",
    "_responses",
    "_coupling",
    "_bands",
    "_aperiodic",
    "_coverage",
    "_ppc",
)


def _is_manual_companion_file(path: Path, *, out_dir: Path) -> bool:
    """Return True if `path` is a human/manual note file (e.g. `manual_notes.csv`) rather than an analysis output."""
    if path.parent.resolve() != out_dir.resolve() or path.suffix.lower() not in {".csv", ".tsv"}:
        return False
    if (out_dir / f"{path.stem}.parquet").exists():
        return False
    stem_l = path.stem.lower()
    if stem_l.startswith(_KNOWN_ARTIFACT_PREFIXES) or stem_l.endswith(_KNOWN_ARTIFACT_SUFFIXES):
        return False
    if stem_l.endswith("_summary") and not stem_l.startswith(("manual_", "user_", "note")):
        return False
    try:
        probe_df = read_table(path)
    except Exception:
        return False
    cols = set(probe_df.columns)
    if (_INFERENTIAL_COLS & cols) or (_PIPELINE_METRIC_COLS & cols):
        return False
    return True


def _issue(code: str, path: Path, message: str) -> dict[str, str]:
    return {"code": code, "severity": "error", "path": str(path), "message": message}


def _warning(code: str, path: Path, message: str) -> dict[str, str]:
    return {"code": code, "severity": "warning", "path": str(path), "message": message}


def _is_sub_animal_table(df: pd.DataFrame) -> bool:
    """Return True if `df` explicitly uses sub-animal entity columns or sub-animal caution metadata."""
    cols = set(df.columns)
    if _FORBIDDEN_ENTITY_COLS & cols:
        return True
    if not df.empty:
        if "pseudoreplication_caution" in cols and df["pseudoreplication_caution"].fillna(False).astype(bool).any():
            return True
        if "inference_unit_type" in cols:
            iut_vals = {str(v).strip() for v in df["inference_unit_type"].dropna().tolist() if str(v).strip()}
            if iut_vals and not (iut_vals <= {"animal"}):
                return True
        if "statistical_unit_level" in cols:
            if df["statistical_unit_level"].fillna("").astype(str).str.startswith("sub_animal").any():
                return True
    return False


def _discover_tables(out_dir: Path) -> tuple[list[Path], list[tuple[Path, Path]]]:
    pq = {p.stem: p for p in sorted(out_dir.glob("*.parquet"))}
    csv = {p.stem: p for p in sorted(out_dir.glob("*.csv"))}
    stems = sorted(set(pq) | set(csv))
    unique = [pq.get(s, csv.get(s)) for s in stems]  # type: ignore[misc]
    pairs = [(pq[s], csv[s]) for s in stems if s in pq and s in csv]
    return unique, pairs


def _load_opt_table(out_dir: Path, stem: str) -> pd.DataFrame | None:
    for ext in ("parquet", "csv"):
        cand = out_dir / f"{stem}.{ext}"
        if cand.is_file():
            try:
                return read_table(cand)
            except Exception:
                return None
    return None


def _resolve_declared_group_order(
    stem: str,
    df_obs: pd.DataFrame,
    *,
    manifest_cfg: dict[str, Any],
    manifest_extra: dict[str, Any],
    known_groups: Sequence[str],
    allow_effect_name_inference: bool,
    allow_global_list: bool = True,
) -> list[str] | None:
    """Return the `group_order` used for a `compare_groups` table.

    Priority: explicit `run_manifest.json` declaration (`config.group_order` / `extra.group_order`,
    either a list or a `{table_stem: [...]}` mapping) -> (custom tables only) the order encoded in
    the exported `effect_size_name` (`hedges_g_<g2>_vs_<g1>` / `paired_mean_diff_<g2>_minus_<g1>`).
    Built-in tables (computed by playbooks in default order) honour ONLY a per-table mapping entry.
    """
    for src in (manifest_cfg, manifest_extra):
        raw = src.get("group_order") if isinstance(src, dict) else None
        if isinstance(raw, dict):
            raw = raw.get(stem)
        elif not allow_global_list:
            raw = None
        if isinstance(raw, (list, tuple)) and len(raw) >= 2:
            cleaned = [str(g).strip() for g in raw]
            kg_set = {str(g).strip() for g in known_groups if str(g).strip()}
            if (
                all(cleaned)
                and len(cleaned) == len(set(cleaned))
                and (not kg_set or all(g in kg_set for g in cleaned))
            ):
                return cleaned
            return None
    if not allow_effect_name_inference or df_obs.empty or "effect_size_name" not in df_obs.columns:
        return None
    names = {str(x).strip() for x in df_obs["effect_size_name"].dropna().tolist() if str(x).strip()}
    kg = [str(g).strip() for g in known_groups if str(g).strip()]
    for g1 in kg:
        for g2 in kg:
            if g1 == g2:
                continue
            if names & {f"hedges_g_{g2}_vs_{g1}", f"paired_mean_diff_{g2}_minus_{g1}"}:
                return [g1, g2]
    return None


def _recompute_expected_inferential_table(
    stem: str,
    df_obs: pd.DataFrame,
    *,
    out_dir: Path,
    bundle: Any,
    manifest_cfg: dict[str, Any],
    anim_tables: Sequence[pd.DataFrame],
    manifest_extra: dict[str, Any] | None = None,
    override_anim_tables: dict[str, pd.DataFrame] | None = None,
) -> pd.DataFrame | None:
    min_n_v = int(manifest_cfg.get("minimum_n_for_test", 6))
    inf_v = SubjectInferenceEngine(
        bundle.recordings,
        experimental_design=bundle.experimental_design,
        minimum_n_for_test=min_n_v,
    )
    extra_v = dict(manifest_extra or {})
    overrides = dict(override_anim_tables or {})
    known_groups = list(dict.fromkeys(bundle.recordings["group"].astype(str).str.strip().tolist()))

    def _src_table(anim_stem: str) -> pd.DataFrame | None:
        if anim_stem in overrides and overrides[anim_stem] is not None:
            cand = overrides[anim_stem]
            if not df_obs.empty and "analysis_label" in df_obs.columns:
                obs_l = {str(x).strip() for x in df_obs["analysis_label"].dropna().tolist() if str(x).strip()}
                alt_key = (
                    "animal_lfp_bands_only"
                    if anim_stem == "animal_lfp_region_bands"
                    else ("animal_lfp_coupling_bands_only" if anim_stem == "animal_lfp_coupling" else None)
                )
                if alt_key and alt_key in overrides and overrides[alt_key] is not None and not overrides[alt_key].empty:
                    alt_df = overrides[alt_key]
                    alt_l = {str(x).strip() for x in alt_df["analysis_label"].dropna().tolist() if str(x).strip()}
                    if obs_l and obs_l <= alt_l:
                        return alt_df
            return cand
        return _load_opt_table(out_dir, anim_stem)

    builtin_order = _resolve_declared_group_order(
        stem,
        df_obs,
        manifest_cfg=manifest_cfg,
        manifest_extra=extra_v,
        known_groups=known_groups,
        allow_effect_name_inference=False,
        allow_global_list=False,
    )
    compare_map: dict[str, tuple[str, str]] = {
        "phase_evoked_statistics": ("animal_phase_evoked_summary", "evoked_response_probability"),
        "phase_evoked_modulation_statistics": ("animal_phase_evoked_summary", "phase_modulation_depth_prob"),
        "lfp_region_band_statistics": ("animal_lfp_region_bands", "band_power_fraction"),
        "lfp_aperiodic_statistics": ("animal_lfp_aperiodic", "aperiodic_exponent"),
        "lfp_aperiodic_region_statistics": ("animal_lfp_aperiodic_by_region", "aperiodic_exponent"),
        "lfp_coupling_statistics": ("animal_lfp_coupling", "coherence"),
        "lfp_wpli_coupling_statistics": ("animal_lfp_coupling", "wpli_debiased"),
        "adaptation_slope_statistics": ("animal_adaptation_slopes", "adaptation_slope_hz_per_trial"),
        "adaptation_time_slope_statistics": ("animal_adaptation_slopes", "adaptation_slope_hz_per_min"),
        "kinetics_group_statistics": ("animal_phase_kinetics", "t50_onset_s"),
        "steady_state_delta_statistics": ("animal_phase_kinetics", "steady_state_delta_hz"),
        "spike_field_ppc_statistics": ("animal_spike_field_ppc", "spike_field_ppc"),
    }
    omnibus_map: dict[str, tuple[str, str]] = {
        "group_x_band_omnibus": ("animal_lfp_region_bands", "band_power_fraction"),
        "group_x_trial_omnibus": ("animal_trial_trajectory", "delta_rate_hz"),
    }
    try:
        if stem == "lfp_epoch_band_power_statistics":
            src = _src_table("lfp_epoch_band_power_animal")
            if src is not None and not src.empty:
                ep_col = (
                    str(df_obs["endpoint"].dropna().iloc[0]).strip()
                    if (not df_obs.empty and "endpoint" in df_obs.columns and df_obs["endpoint"].notna().any())
                    else ("band_power_fraction" if ("band_power_fraction" in src.columns and src["band_power_fraction"].notna().any()) else "band_power")
                )
                if ep_col in src.columns:
                    return inf_v.compare_groups(src, value_column=ep_col, group_order=builtin_order)
            return None
        if stem == "lfp_region_band_abs_statistics":
            src = _src_table("animal_lfp_region_bands")
            if src is not None and not src.empty:
                nyq = (
                    pd.to_numeric(src["nyquist_hz"], errors="coerce").dropna().to_numpy(float)
                    if "nyquist_hz" in src.columns
                    else np.empty(0, dtype=float)
                )
                uniform_nyq = bool(nyq.size > 0 and (float(np.max(nyq)) - float(np.min(nyq))) <= 0.5)
                alt_col = (
                    "covered_band_power_fraction"
                    if (
                        uniform_nyq
                        and "covered_band_power_fraction" in src.columns
                        and pd.to_numeric(src["covered_band_power_fraction"], errors="coerce").notna().any()
                    )
                    else "band_power"
                )
                if alt_col in src.columns:
                    return inf_v.compare_groups(src, value_column=alt_col, group_order=builtin_order)
            return None
        if stem in compare_map:
            anim_stem, val_col = compare_map[stem]
            src = _src_table(anim_stem)
            if src is not None and not src.empty and val_col in src.columns:
                return inf_v.compare_groups(src, value_column=val_col, group_order=builtin_order)
            return None
        if stem in omnibus_map:
            anim_stem, val_col = omnibus_map[stem]
            src = _src_table(anim_stem)
            if src is not None and not src.empty and val_col in src.columns:
                return inf_v.repeated_factor_omnibus(src, value_column=val_col)
            return None
        if stem == "first_vs_last_trial_paired":
            src = _load_opt_table(out_dir, "animal_trial_trajectory")
            if src is not None and not src.empty and {"analysis_label", "delta_rate_hz"} <= set(src.columns):
                tr_labs = sort_trial_labels(src["analysis_label"])
                if len(tr_labs) >= 2:
                    obs_pt = (
                        str(df_obs["primary_test"].dropna().iloc[0]).strip().lower()
                        if ("primary_test" in df_obs.columns and not df_obs["primary_test"].dropna().empty)
                        else "wilcoxon_paired"
                    )
                    if obs_pt not in {"wilcoxon_paired", "paired_t"}:
                        obs_pt = "wilcoxon_paired"
                    return inf_v.paired_contrasts(
                        src, [(tr_labs[0], tr_labs[-1])], value_column="delta_rate_hz", primary_test=obs_pt
                    )
            return None
        if stem in {"phase_paired_statistics", "paired_phase_contrasts"}:
            src = _load_opt_table(out_dir, "animal_phase_summary")
            if src is not None and not src.empty and not bundle.epochs.empty and "firing_rate_hz" in src.columns:
                ph_ord = resolve_ordered_epoch_phases(
                    bundle.epochs,
                    baseline_phase=manifest_cfg.get("baseline_phase"),
                    treatment_phase=manifest_cfg.get("treatment_phase"),
                )
                if len(ph_ord) >= 2:
                    obs_pt = (
                        str(df_obs["primary_test"].dropna().iloc[0]).strip().lower()
                        if ("primary_test" in df_obs.columns and not df_obs["primary_test"].dropna().empty)
                        else "wilcoxon_paired"
                    )
                    if obs_pt not in {"wilcoxon_paired", "paired_t"}:
                        obs_pt = "wilcoxon_paired"
                    return inf_v.paired_contrasts(
                        src, [(ph_ord[0], p) for p in ph_ord[1:]], value_column="firing_rate_hz", primary_test=obs_pt
                    )
            return None
        if stem == "vehicle_did_statistics":
            src = _load_opt_table(out_dir, "animal_phase_summary")
            v_arm = manifest_cfg.get("vehicle_arm") or (
                str(df_obs["vehicle_arm"].iloc[0]).strip() if ("vehicle_arm" in df_obs.columns and not df_obs.empty) else None
            )
            t_arm = manifest_cfg.get("treatment_arm") or (
                str(df_obs["treatment_arm"].iloc[0]).strip() if ("treatment_arm" in df_obs.columns and not df_obs.empty) else None
            )
            if (
                src is not None
                and not src.empty
                and not bundle.epochs.empty
                and v_arm
                and t_arm
                and "firing_rate_hz" in src.columns
            ):
                ph_ord = resolve_ordered_epoch_phases(
                    bundle.epochs,
                    baseline_phase=manifest_cfg.get("baseline_phase"),
                    treatment_phase=manifest_cfg.get("treatment_phase"),
                )
                if len(ph_ord) >= 2:
                    return inf_v.difference_in_differences(
                        src,
                        pre_label=ph_ord[0],
                        post_label=ph_ord[1],
                        value_column="firing_rate_hz",
                        vehicle_arm=str(v_arm),
                        treatment_arm=str(t_arm),
                    )
            return None

        # Generic fallback for any custom `SubjectInferenceEngine.compare_groups` output paired with an animal summary table
        obs_cols = set(df_obs.columns)
        if {"analysis_label", "endpoint", "primary_test", "test_status", "p_value"} <= obs_cols and not df_obs.empty:
            ep_vals = {str(x).strip() for x in df_obs["endpoint"].dropna().tolist() if str(x).strip()}
            obs_labs = {str(x).strip() for x in df_obs["analysis_label"].dropna().tolist() if str(x).strip()}
            if len(ep_vals) == 1:
                ep_col = next(iter(ep_vals))
                pt_declared = manifest_cfg.get("primary_test") or extra_v.get("primary_test")
                pt_set = {str(x).strip() for x in df_obs["primary_test"].dropna().tolist()}
                pt_mode = (
                    str(pt_declared).strip().lower()
                    if str(pt_declared or "").strip().lower()
                    in {
                        "auto",
                        "parametric",
                        "nonparametric",
                        "wilcoxon",
                        "wilcoxon_paired",
                        "paired_t",
                        "welch_t",
                        "mannwhitney_u",
                        "one_way_anova",
                        "kruskal_wallis",
                        "friedman_repeated",
                    }
                    else (
                        "nonparametric"
                        if pt_set & {"mannwhitney_u", "kruskal_wallis"}
                        else ("wilcoxon_paired" if "wilcoxon_paired" in pt_set else "auto")
                    )
                )
                custom_order = _resolve_declared_group_order(
                    stem,
                    df_obs,
                    manifest_cfg=manifest_cfg,
                    manifest_extra=extra_v,
                    known_groups=known_groups,
                    allow_effect_name_inference=True,
                )
                if (
                    ep_col in {"aperiodic_exponent", "aperiodic_offset", "r_squared"}
                    and "animal_lfp_aperiodic" in overrides
                    and overrides["animal_lfp_aperiodic"] is not None
                    and ep_col in overrides["animal_lfp_aperiodic"].columns
                ):
                    return inf_v.compare_groups(
                        overrides["animal_lfp_aperiodic"],
                        value_column=ep_col,
                        primary_test=pt_mode,
                        group_order=custom_order,
                    )
                if ep_col in {"band_power_fraction", "band_power", "total_power_1_100"}:
                    bp_override = overrides.get("animal_lfp_region_bands")
                    bp_band_override = overrides.get("animal_lfp_bands_only")
                    if (
                        bp_band_override is not None
                        and not bp_band_override.empty
                        and ep_col in bp_band_override.columns
                        and obs_labs <= {str(x).strip() for x in bp_band_override["analysis_label"].dropna().tolist()}
                    ):
                        bp_override = bp_band_override
                    if bp_override is not None and not bp_override.empty and ep_col in bp_override.columns:
                        return inf_v.compare_groups(
                            bp_override,
                            value_column=ep_col,
                            primary_test=pt_mode,
                            group_order=custom_order,
                        )
                if ep_col in {
                    "coherence",
                    "imaginary_coherence",
                    "wpli_debiased",
                    "plv",
                    "ppc",
                    "amplitude_envelope_correlation",
                    "orth_amplitude_envelope_correlation",
                }:
                    cpl_override = overrides.get("animal_lfp_coupling")
                    cpl_band_override = overrides.get("animal_lfp_coupling_bands_only")
                    if (
                        cpl_band_override is not None
                        and not cpl_band_override.empty
                        and ep_col in cpl_band_override.columns
                        and obs_labs <= {str(x).strip() for x in cpl_band_override["analysis_label"].dropna().tolist()}
                    ):
                        cpl_override = cpl_band_override
                    if cpl_override is not None and not cpl_override.empty and ep_col in cpl_override.columns:
                        return inf_v.compare_groups(
                            cpl_override,
                            value_column=ep_col,
                            primary_test=pt_mode,
                            group_order=custom_order,
                        )
                for cand_anim in anim_tables:
                    if ep_col in cand_anim.columns and "analysis_label" in cand_anim.columns:
                        cand_labs = {str(x).strip() for x in cand_anim["analysis_label"].dropna().tolist()}
                        if cand_labs == obs_labs:
                            return inf_v.compare_groups(
                                cand_anim, value_column=ep_col, primary_test=pt_mode, group_order=custom_order
                            )
    except Exception:
        return None
    return None


def _circular_mean_phase_rad_safe(series: pd.Series) -> float:
    """Circular mean phase returning NaN when anti-phase channels cancel (resultant length <= 1e-6)."""
    arr = pd.to_numeric(series, errors="coerce").dropna().to_numpy(float)
    if arr.size == 0:
        return float("nan")
    z = np.mean(np.exp(1j * arr))
    if not np.isfinite(z.real) or not np.isfinite(z.imag) or float(np.abs(z)) <= 1.0e-6:
        return float("nan")
    return float(np.angle(z))


def _extract_declared_channel_filter(
    manifest_cfg: dict[str, Any],
    manifest_extra: dict[str, Any],
) -> tuple[set[str] | None, dict[str, set[str]] | None, bool]:
    """Return `(global_channel_set, per_recording_channel_map, is_explicit_lfp_key)` declared in `run_manifest.json`.

    Respects `stream_domain`: when `stream_domain` is explicitly `'WBC'` or `'SPKC'`, generic
    `channel_id`/`channel_ids`/`channels` keys belong to WBC/SPKC and are NEVER applied to LFP!
    """
    lfp_keys = ("lfp_channel_ids", "lfp_channels", "lfp_channel_id")
    generic_keys = (
        "channel_ids",
        "channels",
        "channel_id",
        "selected_channel_ids",
        "selected_channels",
        "selected_channel",
    )
    containers: list[dict[str, Any]] = []
    declared_domain = ""
    for src in (manifest_cfg, manifest_extra):
        if isinstance(src, dict):
            containers.append(src)
            if not declared_domain and src.get("stream_domain"):
                declared_domain = str(src.get("stream_domain")).strip().upper()
            if isinstance(src.get("filters"), dict):
                containers.append(src["filters"])
                if not declared_domain and src["filters"].get("stream_domain"):
                    declared_domain = str(src["filters"].get("stream_domain")).strip().upper()

    def _parse_ch_list(val: Any) -> set[str]:
        if isinstance(val, str):
            parts = [p.strip() for p in val.split(",") if p.strip()]
            return set(parts)
        if isinstance(val, (list, tuple, set)):
            return {str(c).strip() for c in val if str(c).strip()}
        return set()

    # Check explicit LFP keys first, then generic keys ONLY when stream_domain is not WBC/SPKC
    key_groups: list[tuple[tuple[str, ...], bool]] = [(lfp_keys, True)]
    if declared_domain not in {"WBC", "SPKC"}:
        key_groups.append((generic_keys, False))

    for key_tuple, is_lfp_specific in key_groups:
        for cont in containers:
            for key in key_tuple:
                raw = cont.get(key)
                if raw is None:
                    continue
                if isinstance(raw, dict):
                    per_rec: dict[str, set[str]] = {}
                    for rid_k, ch_v in raw.items():
                        parsed = _parse_ch_list(ch_v)
                        if parsed:
                            per_rec[str(rid_k).strip()] = parsed
                    if per_rec:
                        return None, per_rec, is_lfp_specific
                else:
                    parsed = _parse_ch_list(raw)
                    if parsed:
                        return parsed, None, is_lfp_specific
    return None, None, False


def _extract_declared_band_filter(
    manifest_cfg: dict[str, Any],
    manifest_extra: dict[str, Any],
) -> set[str] | None:
    """Return an explicitly declared LFP band subset from `run_manifest.json` (e.g., `band='theta_4_8'`
    or `bands=['theta_4_8']`), or `None` if all locked bands are in scope."""
    band_keys = (
        "lfp_bands",
        "lfp_band",
        "target_bands",
        "target_band",
        "selected_bands",
        "selected_band",
        "bands",
        "band",
    )
    containers: list[dict[str, Any]] = []
    for src in (manifest_cfg, manifest_extra):
        if isinstance(src, dict):
            containers.append(src)
            if isinstance(src.get("filters"), dict):
                containers.append(src["filters"])
    for cont in containers:
        for key in band_keys:
            raw = cont.get(key)
            if raw is None:
                continue
            if isinstance(raw, str):
                parts = {p.strip() for p in raw.split(",") if p.strip()}
                if parts:
                    return parts
            elif isinstance(raw, dict):
                parts = {str(k).strip() for k in raw.keys() if str(k).strip()}
                if parts:
                    return parts
            elif isinstance(raw, (list, tuple, set)):
                parts = {str(x).strip() for x in raw if str(x).strip()}
                if parts:
                    return parts
    return None


def _tables_values_equal(df_pq: pd.DataFrame, df_csv: pd.DataFrame) -> tuple[bool, str]:
    """FIX (P1): Value-level comparison between Parquet and CSV (not just row/col counts!)."""
    if len(df_pq) != len(df_csv) or list(df_pq.columns) != list(df_csv.columns):
        return False, f"shape/column mismatch ({df_pq.shape} vs {df_csv.shape})"
    for col in df_pq.columns:
        s_pq = df_pq[col]
        s_csv = df_csv[col]
        if pd.api.types.is_bool_dtype(s_pq):
            b_pq = s_pq.astype(bool).to_numpy()
            b_csv = s_csv.astype(str).str.strip().str.lower().isin({"true", "1"}).to_numpy()
            if not np.array_equal(b_pq, b_csv):
                return False, f"boolean column {col!r} differs between parquet and csv"
        elif pd.api.types.is_numeric_dtype(s_pq):
            v_pq = pd.to_numeric(s_pq, errors="coerce").to_numpy(float)
            v_csv = pd.to_numeric(s_csv, errors="coerce").to_numpy(float)
            if not np.allclose(v_pq, v_csv, rtol=1e-5, atol=1e-6, equal_nan=True):
                return False, f"numeric column {col!r} values differ between parquet and csv"
        else:
            t_pq = s_pq.fillna("").astype(str).str.strip().to_numpy()
            t_csv = s_csv.fillna("").astype(str).str.strip().to_numpy()
            if not np.array_equal(t_pq, t_csv):
                return False, f"string column {col!r} values differ between parquet and csv"
    return True, ""


def _build_bundle_region_lookup(
    regions_df: pd.DataFrame, *, stream_id: str = "LFP", allow_wbc_fallback: bool = False
) -> tuple[dict[tuple[str, str], str], dict[str, str]]:
    per_rec: dict[tuple[str, str], str] = {}
    glob: dict[str, str] = {}
    if regions_df is None or regions_df.empty or not {"channel_id", "region"} <= set(regions_df.columns):
        return per_rec, glob
    target = str(stream_id).strip().upper()
    order = ["WBC", "", target] if (target == "LFP" and allow_wbc_fallback) else ["", target]
    df = regions_df.copy()
    if "stream_id" in df.columns:
        df["_s"] = df["stream_id"].fillna("").astype(str).str.strip().str.upper()
    else:
        df["_s"] = ""
    for s_pref in order:
        sub = df.loc[df["_s"] == s_pref]
        for row in sub.itertuples(index=False):
            cid = str(row.channel_id).strip()
            reg = str(row.region).strip()
            rid = str(getattr(row, "recording_id", "") or "").strip() if hasattr(row, "recording_id") else ""
            if rid.lower() == "nan":
                rid = ""
            if not cid or not reg:
                continue
            if rid:
                per_rec[(rid, cid)] = reg
            else:
                glob[cid] = reg
    return per_rec, glob


_FORBIDDEN_ZERO_FORK_IMPORTS: frozenset[str] = frozenset(
    {"spikeinterface", "neo", "h5py", "scipy.signal", "probeinterface"}
)
_FORBIDDEN_RAW_FILE_PAT = re.compile(
    r"(?:^|[/\\])[^/\\]+\.(?:npy|bin|dat|raw|plx|pl2|nwb|rhd|rhs|edf|bdf|rec|ncs|ns[1-6])$|sorted_spikes_raw\.parquet",
    re.IGNORECASE,
)


def validate_script_zero_fork(script_path: str | Path) -> list[dict[str, str]]:
    """Static AST audit enforcing Zero-Fork: downstream scripts must consume locked `CanonicalEphysBundle`,
    never importing raw signal/sorting libraries or reading raw recording files / uncurated spikes."""
    sp = Path(script_path).expanduser().resolve()
    if not sp.is_file():
        return [_issue("ZERO_FORK_VIOLATION", sp, f"Declared analysis script does not exist: {sp}")]
    try:
        tree = ast.parse(sp.read_text(encoding="utf-8"), filename=str(sp))
    except SyntaxError as exc:
        return [_issue("ZERO_FORK_VIOLATION", sp, f"Analysis script has Python syntax error: {exc}")]

    found: list[dict[str, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = str(alias.name or "")
                for bad in _FORBIDDEN_ZERO_FORK_IMPORTS:
                    if name == bad or name.startswith(bad + "."):
                        found.append(
                            _issue(
                                "ZERO_FORK_VIOLATION",
                                sp,
                                f"Line {node.lineno}: forbidden upstream/raw-signal import {name!r} in downstream script.",
                            )
                        )
                        break
        elif isinstance(node, ast.ImportFrom):
            mod = str(node.module or "")
            for bad in _FORBIDDEN_ZERO_FORK_IMPORTS:
                if mod == bad or mod.startswith(bad + "."):
                    found.append(
                        _issue(
                            "ZERO_FORK_VIOLATION",
                            sp,
                            f"Line {node.lineno}: forbidden upstream/raw-signal import from {mod!r} in downstream script.",
                        )
                    )
                    break
            if mod == "scipy":
                for alias in node.names:
                    if str(alias.name or "") == "signal":
                        found.append(
                            _issue(
                                "ZERO_FORK_VIOLATION",
                                sp,
                                f"Line {node.lineno}: forbidden 'from scipy import signal' raw DSP import in downstream script.",
                            )
                        )
        elif isinstance(node, ast.Call):
            # Detect np.load / np.fromfile / open / read_parquet on raw recording files or uncurated sorted_spikes_raw.parquet
            fn_name = ""
            if isinstance(node.func, ast.Attribute):
                fn_name = str(node.func.attr)
            elif isinstance(node.func, ast.Name):
                fn_name = str(node.func.id)
            if fn_name in {"load", "fromfile", "memmap", "open", "read_parquet", "read_csv", "open_stream_recording"}:
                for arg in list(node.args) + [kw.value for kw in node.keywords]:
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                        if _FORBIDDEN_RAW_FILE_PAT.search(arg.value.strip()):
                            found.append(
                                _issue(
                                    "ZERO_FORK_VIOLATION",
                                    sp,
                                    f"Line {node.lineno}: downstream script directly reads forbidden raw/uncurated file {arg.value!r}.",
                                )
                            )
    return found


def validate_custom_analysis_dir(
    output_dir: str | Path,
    derivatives_dir: str | Path,
    *,
    script_path: str | Path | None = None,
) -> tuple[bool, list[dict[str, str]]]:
    out = Path(output_dir).expanduser().resolve()
    deriv = Path(derivatives_dir).expanduser().resolve()
    issues: list[dict[str, str]] = []

    if not out.is_dir():
        return False, [_issue("MISSING_OUTPUT_DIR", out, f"Output directory does not exist: {out}")]

    # 1. Verify CanonicalEphysBundle integrity
    lock_file = bundle_lock_path(deriv)
    try:
        bundle = load_canonical_bundle(deriv, verify_hashes=True)
    except Exception as exc:
        return False, [_issue("INVALID_CANONICAL_BUNDLE", lock_file, f"Canonical bundle check failed: {exc}")]

    # 2. Verify run_manifest.json binds current bundle_lock.json SHA-256
    manifest_path = out / "run_manifest.json"
    manifest = read_run_manifest(manifest_path)
    extra: dict[str, Any] = {}
    manifest_cfg: dict[str, Any] = {}
    if manifest is None:
        issues.append(_issue("MISSING_RUN_MANIFEST", manifest_path, "Missing run_manifest.json"))
    else:
        extra = dict(manifest.get("extra") or {})
        manifest_cfg = dict(manifest.get("config") or {})
        fps = manifest.get("input_fingerprints")
        lock_key = str(lock_file.resolve())
        if not isinstance(fps, dict) or lock_key not in fps:
            issues.append(_issue("UNBOUND_BUNDLE_LOCK", manifest_path, f"run_manifest.json does not bind {lock_key}"))
        else:
            rec_fp = fps[lock_key]
            if not isinstance(rec_fp, dict) or rec_fp.get("sha256") != full_sha256(lock_file):
                issues.append(_issue("STALE_BUNDLE_LOCK_HASH", manifest_path, "bundle_lock.json SHA-256 mismatch"))
        for prob in stale_manifest_inputs(manifest_path):
            issues.append(_issue("STALE_MANIFEST_INPUT", Path(prob["path"]), prob["reason"]))

        # Validate declared group_order entries (reject blanks, duplicates, or unknown cohort groups)
        known_cohort_groups_m = {
            str(g).strip()
            for g in bundle.recordings["group"].dropna().tolist()
            if str(g).strip()
        }
        for src_label, src_obj in (("config", manifest_cfg), ("extra", extra)):
            raw_go = src_obj.get("group_order") if isinstance(src_obj, dict) else None
            if raw_go is None:
                continue
            go_entries: list[tuple[str, Any]] = (
                [(f"{src_label}.group_order[{k!r}]", v) for k, v in raw_go.items()]
                if isinstance(raw_go, dict)
                else [(f"{src_label}.group_order", raw_go)]
            )
            for go_key, go_val in go_entries:
                if not isinstance(go_val, (list, tuple)) or not go_val:
                    issues.append(
                        _issue(
                            "INVALID_GROUP_ORDER",
                            manifest_path,
                            f"run_manifest.json {go_key}={go_val!r} must be a non-empty list of unique group names.",
                        )
                    )
                else:
                    cleaned_go = [str(g).strip() for g in go_val]
                    if any(not g for g in cleaned_go) or len(cleaned_go) != len(set(cleaned_go)):
                        dups_go = sorted({g for g in cleaned_go if cleaned_go.count(g) > 1})
                        issues.append(
                            _issue(
                                "INVALID_GROUP_ORDER",
                                manifest_path,
                                f"run_manifest.json {go_key}={list(go_val)!r} contains blank or duplicate group name(s) {dups_go}.",
                            )
                        )
                    else:
                        unk_go = [g for g in cleaned_go if known_cohort_groups_m and g not in known_cohort_groups_m]
                        if unk_go:
                            issues.append(
                                _issue(
                                    "INVALID_GROUP_ORDER",
                                    manifest_path,
                                    f"run_manifest.json {go_key}={list(go_val)!r} contains unknown group name(s) {unk_go} "
                                    f"absent from locked bundle.recordings['group'] ({sorted(known_cohort_groups_m)}).",
                                )
                            )

    valid_evoked_win_ms: tuple[float, float] | None = None
    has_invalid_evoked_win_cfg = False
    if "evoked_window_ms" in manifest_cfg and manifest_cfg["evoked_window_ms"] is not None:
        raw_ew = manifest_cfg["evoked_window_ms"]
        ew_ok = False
        if isinstance(raw_ew, (list, tuple)) and len(raw_ew) == 2:
            try:
                ew0, ew1 = float(raw_ew[0]), float(raw_ew[1])
                if np.isfinite(ew0) and np.isfinite(ew1) and 0.0 <= ew0 < ew1:
                    valid_evoked_win_ms = (ew0, ew1)
                    ew_ok = True
            except (TypeError, ValueError):
                ew_ok = False
        if not ew_ok:
            has_invalid_evoked_win_cfg = True
            issues.append(
                _issue(
                    "INVALID_CAUSAL_EVOKED_WINDOW",
                    manifest_path,
                    f"run_manifest.json evoked_window_ms={raw_ew!r} violates causal post-onset constraint (finite 0.0 <= start_ms < stop_ms).",
                )
            )

    safe_manifest_mvf = 0.5
    if "min_valid_fraction" in manifest_cfg and manifest_cfg["min_valid_fraction"] is not None:
        raw_mvf = manifest_cfg["min_valid_fraction"]
        try:
            safe_manifest_mvf = validate_min_valid_fraction(raw_mvf)
        except ValueError:
            safe_manifest_mvf = 0.5
            issues.append(
                _issue(
                    "INVALID_MIN_VALID_FRACTION",
                    manifest_path,
                    f"run_manifest.json min_valid_fraction={raw_mvf!r} must be a finite number in [0.0, 1.0].",
                )
            )

    has_invalid_sliding_cfg = False
    for sw_key in ("window_s", "step_s"):
        if sw_key in manifest_cfg and manifest_cfg[sw_key] is not None:
            raw_sw = manifest_cfg[sw_key]
            sw_ok = False
            if not isinstance(raw_sw, bool):
                try:
                    sw_f = float(raw_sw)
                    if np.isfinite(sw_f) and sw_f > 0.0:
                        sw_ok = True
                except (TypeError, ValueError):
                    sw_ok = False
            if not sw_ok:
                has_invalid_sliding_cfg = True
                issues.append(
                    _issue(
                        "INVALID_SLIDING_WINDOW_CONFIG",
                        manifest_path,
                        f"run_manifest.json {sw_key}={raw_sw!r} must be a finite positive number.",
                    )
                )
    expected_recordings = set(bundle.recording_ids)
    rec_to_animal = {
        str(r.recording_id).strip(): str(r.animal_id).strip()
        for r in bundle.recordings.itertuples(index=False)
    }
    rec_to_group = {
        str(r.recording_id).strip(): str(r.group).strip()
        for r in bundle.recordings.itertuples(index=False)
    }
    rec_to_animal_group: dict[str, tuple[str, str]] = {
        str(r.recording_id).strip(): (str(r.animal_id).strip(), str(r.group).strip())
        for r in bundle.recordings.itertuples(index=False)
    }
    expected_animals = set(rec_to_animal.values())
    expected_all_animal_groups = set(rec_to_animal_group.values())
    pure_sua_trains_by_rec = {rid: bundle.unit_spike_trains(rid) for rid in bundle.recording_ids}
    pure_sua_recordings = {rid for rid, tr_d in pure_sua_trains_by_rec.items() if tr_d}
    use_mua_fb = bool(manifest_cfg.get("use_mua_fallback", False)) or bool(extra.get("mua_fallback_recordings"))
    decl_mua_recs = {
        str(r).strip() for r in (extra.get("mua_fallback_recordings") or ()) if str(r).strip()
    }
    for rid_fb in sorted(decl_mua_recs):
        if pure_sua_trains_by_rec.get(rid_fb):
            issues.append(
                _issue(
                    "UNWARRANTED_MUA_FALLBACK",
                    manifest_path,
                    f"Recording {rid_fb!r} declared MUA fallback despite having "
                    f"{len(pure_sua_trains_by_rec[rid_fb])} curated SUA unit(s).",
                )
            )
    trains_by_rec: dict[str, dict[str, np.ndarray]] = {}
    mua_fallback_used_recs: set[str] = set()
    for rid in bundle.recording_ids:
        if pure_sua_trains_by_rec[rid]:
            trains_by_rec[rid] = pure_sua_trains_by_rec[rid]
        elif (
            use_mua_fb
            and (not decl_mua_recs or rid in decl_mua_recs)
            and hasattr(bundle, "channel_mua_spike_trains")
        ):
            mua_tr_r = bundle.channel_mua_spike_trains(rid)
            trains_by_rec[rid] = mua_tr_r
            if mua_tr_r:
                mua_fallback_used_recs.add(rid)
        else:
            trains_by_rec[rid] = {}
    expected_units_by_rec = {rid: set(trains_by_rec[rid].keys()) for rid in bundle.recording_ids}
    expected_sua_recordings = {rid for rid, uset in expected_units_by_rec.items() if uset}
    expected_sua_animals = {
        str(r.animal_id).strip()
        for r in bundle.recordings.itertuples(index=False)
        if expected_units_by_rec.get(str(r.recording_id).strip())
    }
    expected_sua_animal_groups: set[tuple[str, str]] = {
        rec_to_animal_group[rid]
        for rid in expected_sua_recordings
        if rid in rec_to_animal_group
    }
    expected_sua_groups: set[str] = {g for _, g in expected_sua_animal_groups}

    req_ev_filter = str(manifest_cfg.get("event_name") or "").strip() or None
    raw_pb_cfg = manifest_cfg.get("phase_band_hz")
    custom_phase_band_v: tuple[float, float] | None = None
    if isinstance(raw_pb_cfg, (list, tuple)) and len(raw_pb_cfg) == 2:
        try:
            pb0, pb1 = float(raw_pb_cfg[0]), float(raw_pb_cfg[1])
            if np.isfinite(pb0) and np.isfinite(pb1) and 0.0 < pb0 < pb1:
                custom_phase_band_v = (pb0, pb1)
        except (TypeError, ValueError):
            custom_phase_band_v = None

    expected_pe_recordings: set[str] = set()
    expected_pe_animal_groups: set[tuple[str, str]] = set()
    for rid in pure_sua_recordings:
        if custom_phase_band_v is not None and hasattr(bundle, "compute_event_pre_onset_phases"):
            try:
                ph_probe = bundle.compute_event_pre_onset_phases(rid, band_hz=custom_phase_band_v, event_name=req_ev_filter)
            except Exception:
                ph_probe = None
        else:
            ph_probe = bundle.event_pre_onset_phases(rid)
        if ph_probe is None or ph_probe.empty or "phase_rad" not in ph_probe.columns:
            continue
        if req_ev_filter and "event_name" in ph_probe.columns:
            ph_probe = ph_probe.loc[ph_probe["event_name"].fillna("").astype(str).str.strip() == req_ev_filter]
        ph_clean = ph_probe.dropna(subset=["phase_rad"])
        if not ph_clean.empty and {"event_id", "event_time_s"} <= set(ph_clean.columns):
            ev_ph_chk = (
                ph_clean.groupby(["event_id", "event_time_s"], as_index=False)["phase_rad"]
                .agg(_circular_mean_phase_rad_safe)
                .dropna(subset=["phase_rad"])
            )
            if not ev_ph_chk.empty:
                expected_pe_recordings.add(rid)
                if rid in rec_to_animal_group:
                    expected_pe_animal_groups.add(rec_to_animal_group[rid])
        elif not ph_clean.empty:
            expected_pe_recordings.add(rid)
            if rid in rec_to_animal_group:
                expected_pe_animal_groups.add(rec_to_animal_group[rid])

    expected_cpl_recordings: set[str] = {
        rid
        for rid in bundle.recording_ids
        if (cpl_p := bundle.lfp_coupling(rid)) is not None and not cpl_p.empty
    }
    expected_cpl_animal_groups: set[tuple[str, str]] = {
        rec_to_animal_group[rid] for rid in expected_cpl_recordings if rid in rec_to_animal_group
    }
    expected_ap_recordings: set[str] = {
        rid
        for rid in bundle.recording_ids
        if (ap_p := bundle.lfp_aperiodic(rid)) is not None and not ap_p.empty
    }
    expected_ap_animal_groups: set[tuple[str, str]] = {
        rec_to_animal_group[rid] for rid in expected_ap_recordings if rid in rec_to_animal_group
    }
    expected_lfp_bp_recordings: set[str] = {
        rid
        for rid in bundle.recording_ids
        if (bp_p := bundle.lfp_band_power(rid)) is not None and not bp_p.empty
    }
    expected_lfp_bp_animal_groups: set[tuple[str, str]] = {
        rec_to_animal_group[rid] for rid in expected_lfp_bp_recordings if rid in rec_to_animal_group
    }

    clocks_by_rec = {rid: ExposureClock.from_bundle(bundle, rid, domain="WBC") for rid in bundle.recording_ids}
    dur_by_rec = {rid: bundle.recording_duration_s(rid) for rid in bundle.recording_ids}
    mask_key_by_rec_unit: dict[tuple[str, str], str] = {}
    for rid in bundle.recording_ids:
        udf = bundle.curated_units(rid)
        if not udf.empty and {"unit_key", "mask_key"} <= set(udf.columns):
            for uk, mk in zip(udf["unit_key"].astype(str), udf["mask_key"].astype(str)):
                mask_key_by_rec_unit[(rid, uk)] = mk
        if rid in mua_fallback_used_recs:
            mua_s_r = bundle.channel_mua_summary(rid) if hasattr(bundle, "channel_mua_summary") else None
            if mua_s_r is not None and not mua_s_r.empty and "channel_id" in mua_s_r.columns:
                for r_m in mua_s_r.itertuples(index=False):
                    cid_m = str(getattr(r_m, "channel_id", "")).strip()
                    mk_m = str(getattr(r_m, "mask_key", "") or "").strip() or f"mua__{cid_m}"
                    if cid_m:
                        mask_key_by_rec_unit[(rid, cid_m)] = mk_m
            for cid_k in trains_by_rec.get(rid, {}):
                mask_key_by_rec_unit.setdefault((rid, str(cid_k)), f"mua__{cid_k}")

    ev_time_by_rec_id: dict[tuple[str, str], float] = {}
    ev_name_by_rec_id: dict[tuple[str, str], str] = {}
    if not bundle.events.empty and {"recording_id", "event_id", "event_time_s"} <= set(bundle.events.columns):
        for er in bundle.events.itertuples(index=False):
            key_ev = (str(er.recording_id).strip(), str(er.event_id).strip())
            ev_time_by_rec_id[key_ev] = float(er.event_time_s)
            ev_name_by_rec_id[key_ev] = str(getattr(er, "event_name", "") or "").strip()

    lfp_strict_reg = _build_bundle_region_lookup(bundle.regions, stream_id="LFP", allow_wbc_fallback=False)
    lfp_wbc_reg = _build_bundle_region_lookup(bundle.regions, stream_id="LFP", allow_wbc_fallback=True)
    has_any_regions = bool(lfp_strict_reg[0] or lfp_strict_reg[1] or lfp_wbc_reg[0] or lfp_wbc_reg[1])
    declared_sliding = extra.get("declared_windows_by_recording") if isinstance(extra.get("declared_windows_by_recording"), dict) else None
    expected_labels_list = (
        [str(x) for x in extra["expected_analysis_labels"]]
        if isinstance(extra.get("expected_analysis_labels"), (list, tuple, set))
        else None
    )
    expected_labels = set(expected_labels_list) if expected_labels_list is not None else None

    # Pre-derive authoritative retained target events, sliding windows, and animal x group x label grids from locked bundle!
    b0_m = manifest_cfg.get("baseline_start_s")
    b1_m = manifest_cfg.get("baseline_stop_s")
    r0_m = manifest_cfg.get("response_start_s")
    r1_m = manifest_cfg.get("response_stop_s")
    ov_m = str(manifest_cfg.get("overlap_policy", "exclude"))
    protocol_retained_events_by_rec: dict[str, list[tuple[str, int]]] = {}
    if not bundle.events.empty:
        for rid_k in bundle.recording_ids:
            if req_ev_filter and all(v is not None for v in (b0_m, b1_m, r0_m, r1_m)):
                try:
                    ret_k, _ = EventEpochEngine(clocks_by_rec[rid_k], overlap_policy=ov_m).audit_event_overlaps(
                        bundle.events,
                        event_name=req_ev_filter,
                        baseline_start_s=float(b0_m),
                        baseline_stop_s=float(b1_m),
                        response_start_s=float(r0_m),
                        response_stop_s=float(r1_m),
                    )
                    protocol_retained_events_by_rec[rid_k] = [
                        (str(er_k.event_id).strip(), int(er_k.trial_index))
                        for er_k in ret_k.itertuples(index=False)
                    ]
                except Exception:
                    protocol_retained_events_by_rec[rid_k] = []
            else:
                sub_ev_k = bundle.events.loc[bundle.events["recording_id"].astype(str).str.strip() == rid_k]
                if req_ev_filter and "event_name" in sub_ev_k.columns:
                    sub_ev_k = sub_ev_k.loc[sub_ev_k["event_name"].astype(str).str.strip() == req_ev_filter]
                sub_ev_k = sub_ev_k.sort_values("event_time_s")
                protocol_retained_events_by_rec[rid_k] = [
                    (str(er_k.event_id).strip(), ti_k)
                    for ti_k, er_k in enumerate(sub_ev_k.itertuples(index=False))
                ]
    expected_event_recordings: set[str] = {rid for rid, evs in protocol_retained_events_by_rec.items() if evs}
    expected_sua_event_recordings: set[str] = expected_sua_recordings & expected_event_recordings
    expected_sua_event_animal_groups: set[tuple[str, str]] = {
        rec_to_animal_group[rid] for rid in expected_sua_event_recordings if rid in rec_to_animal_group
    }
    expected_sua_event_groups: set[str] = {g for _, g in expected_sua_event_animal_groups}

    bundle_phases_set: set[str] = (
        set(bundle.epochs["phase"].astype(str).str.strip())
        if (not bundle.epochs.empty and "phase" in bundle.epochs.columns)
        else set()
    )
    expected_epoch_recordings: set[str] = (
        (set(bundle.epochs["recording_id"].astype(str).str.strip()) & expected_recordings)
        if not bundle.epochs.empty
        else set()
    )
    if not has_invalid_sliding_cfg and "window_s" in manifest_cfg and manifest_cfg["window_s"] is not None and not bundle.epochs.empty:
        win_s_cfg = float(manifest_cfg["window_s"])
        step_s_cfg = float(manifest_cfg["step_s"]) if manifest_cfg.get("step_s") is not None else win_s_cfg
        mvf_cfg = safe_manifest_mvf
        protocol_sliding_recordings: set[str] = set()
        for rid_k in expected_epoch_recordings:
            rec_ep_k = bundle.epochs.loc[bundle.epochs["recording_id"].astype(str).str.strip() == rid_k]
            for ep_k in rec_ep_k.itertuples(index=False):
                sw_k = clocks_by_rec[rid_k].build_sliding_windows(
                    float(ep_k.start_s),
                    float(ep_k.stop_s),
                    window_s=win_s_cfg,
                    step_s=step_s_cfg,
                    min_valid_fraction=mvf_cfg,
                    phase=str(ep_k.phase),
                )
                if not sw_k.empty:
                    protocol_sliding_recordings.add(rid_k)
                    break
    else:
        protocol_sliding_recordings = set(expected_epoch_recordings)
    expected_sua_sliding_recordings: set[str] = expected_sua_recordings & protocol_sliding_recordings
    expected_sua_sliding_animal_groups: set[tuple[str, str]] = {
        rec_to_animal_group[rid] for rid in expected_sua_sliding_recordings if rid in rec_to_animal_group
    }
    expected_sua_epoch_recordings: set[str] = expected_sua_recordings & expected_epoch_recordings
    expected_sua_epoch_animal_groups: set[tuple[str, str]] = {
        rec_to_animal_group[rid] for rid in expected_sua_epoch_recordings if rid in rec_to_animal_group
    }

    expected_animal_group_trial_triples: set[tuple[str, str, str]] | None = None
    ordered_protocol_trials: list[str] = []
    manifest_cmd = str((manifest or {}).get("command", "") or "")
    is_repeated_trial_context = bool(
        not bundle.events.empty
        and (
            manifest_cmd == "playbook:repeated_stim_adaptation"
            or (expected_labels and all(re.match(r"^trial_\d+$", lab) for lab in expected_labels))
        )
    )
    if is_repeated_trial_context:
        derived_t_triples: set[tuple[str, str, str]] = {
            (rec_to_animal[rid_k], rec_to_group[rid_k], f"trial_{ti_k + 1:02d}")
            for rid_k in expected_sua_event_recordings
            for (_, ti_k) in protocol_retained_events_by_rec.get(rid_k, ())
            if rid_k in rec_to_animal_group
        }
        expected_animal_group_trial_triples = derived_t_triples
        ordered_protocol_trials = sort_trial_labels(t for _, _, t in derived_t_triples)
        if isinstance(extra.get("expected_analysis_labels"), list) and ordered_protocol_trials:
            decl_list = [str(x) for x in extra["expected_analysis_labels"]]
            if not decl_list:
                issues.append(
                    _issue(
                        "MISSING_ANALYSIS_LABELS",
                        manifest_path,
                        f"run_manifest.json expected_analysis_labels is empty ([]), "
                        f"but locked protocol expects {len(ordered_protocol_trials)} trial label(s) "
                        f"({ordered_protocol_trials[0]}..{ordered_protocol_trials[-1]}).",
                    )
                )
            elif all(re.match(r"^trial_\d+$", s) for s in decl_list) and decl_list != ordered_protocol_trials:
                issues.append(
                    _issue(
                        "FIRST_LAST_TRIAL_ENDPOINT_MISMATCH",
                        manifest_path,
                        f"run_manifest.json expected_analysis_labels order/endpoints ({decl_list[0]}..{decl_list[-1]}) "
                        f"disagree with numeric trial order ({ordered_protocol_trials[0]}..{ordered_protocol_trials[-1]}).",
                    )
                )

    expected_animal_group_epoch_triples: set[tuple[str, str, str]] | None = None
    if not bundle.epochs.empty and "phase" in bundle.epochs.columns:
        target_epoch_phases = (
            expected_labels
            if (expected_labels and expected_labels <= bundle_phases_set)
            else (bundle_phases_set if manifest_cmd == "playbook:phase_sliding_dynamics" else None)
        )
        if target_epoch_phases:
            expected_animal_group_epoch_triples = {
                (rec_to_animal[str(ep.recording_id).strip()], rec_to_group[str(ep.recording_id).strip()], str(ep.phase).strip())
                for ep in bundle.epochs.itertuples(index=False)
                if str(ep.recording_id).strip() in expected_sua_sliding_recordings
                and str(ep.recording_id).strip() in rec_to_animal_group
                and str(ep.phase).strip() in target_epoch_phases
            }

    # 2b. Optional Zero-Fork AST audit on custom analysis script (`--script` or `run_manifest.json['extra']['script_path']`)
    eff_script_path: Path | None = None
    if script_path is not None:
        eff_script_path = Path(script_path).expanduser().resolve()
    elif isinstance(extra.get("script_path"), str) and extra["script_path"].strip():
        cand_sp = Path(extra["script_path"].strip()).expanduser()
        if cand_sp.is_file():
            eff_script_path = cand_sp.resolve()
    if eff_script_path is not None:
        issues.extend(validate_script_zero_fork(eff_script_path))

    # 4. Inspect tables & output directory inventory against run_manifest.json
    tables, stem_pairs = _discover_tables(out)
    csv_files = sorted(out.glob("*.csv"))
    pq_files = sorted(out.glob("*.parquet"))
    json_files_probe = sorted(p for p in out.glob("*.json") if p.name != "run_manifest.json")
    fig_dir_probe = out / "figures"
    fig_files_probe = (
        sorted(p for p in fig_dir_probe.iterdir() if p.is_file() and p.suffix.lower() in {".png", ".svg", ".pdf"})
        if fig_dir_probe.is_dir()
        else []
    )
    actual_rel_files = {
        str(p.resolve().relative_to(out.resolve()))
        for p in (*pq_files, *csv_files, *json_files_probe, *fig_files_probe)
    }

    manual_companion_paths: set[Path] = set()
    if isinstance(extra.get("produced_files"), (list, tuple, set)):
        declared_rel_files = {str(x) for x in extra["produced_files"]}
        raw_extra = sorted(actual_rel_files - declared_rel_files)
        stale_extra: list[str] = []
        for rel_f in raw_extra:
            cand_f = (out / rel_f).resolve()
            if _is_manual_companion_file(cand_f, out_dir=out):
                manual_companion_paths.add(cand_f)
            else:
                stale_extra.append(rel_f)
        missing_decl = sorted(declared_rel_files - actual_rel_files)
        for rel_f in stale_extra:
            issues.append(
                _issue(
                    "UNDECLARED_STALE_OUTPUT_FILE",
                    out / rel_f,
                    f"File {rel_f!r} exists on disk in output_dir but was NOT produced by the current run_manifest.json.",
                )
            )
        for rel_f in missing_decl:
            issues.append(
                _issue(
                    "MISSING_DECLARED_OUTPUT_FILE",
                    out / rel_f,
                    f"File {rel_f!r} declared in run_manifest.json is missing from output_dir.",
                )
            )

    if manual_companion_paths:
        tables = [t for t in tables if t.resolve() not in manual_companion_paths]
        csv_files = [c for c in csv_files if c.resolve() not in manual_companion_paths]

    if isinstance(extra.get("output_fingerprints"), dict):
        fp_map: dict[str, Any] = extra["output_fingerprints"]
        if isinstance(extra.get("produced_files"), (list, tuple, set)):
            for rel_f in sorted({str(x) for x in extra["produced_files"]} - set(map(str, fp_map.keys()))):
                issues.append(
                    _issue("MISSING_OUTPUT_FINGERPRINT", out / rel_f, f"Produced file {rel_f!r} lacks SHA-256 in output_fingerprints.")
                )
        for rel_f, exp_sha in sorted(fp_map.items()):
            cand_p = out / str(rel_f)
            if cand_p.is_file():
                act_sha = full_sha256(cand_p)
                if act_sha != str(exp_sha):
                    issues.append(
                        _issue(
                            "OUTPUT_FINGERPRINT_MISMATCH",
                            cand_p,
                            f"File {rel_f!r} SHA-256 ({act_sha[:16]}...) does not match run_manifest.json output_fingerprints ({str(exp_sha)[:16]}...).",
                        )
                    )

    for flag_key, token in (
        ("has_phase_evoked", "phase_evoked"),
        ("has_coupling", "coupling"),
        ("has_kinetics", "kinetics"),
        ("has_vehicle_did", "did"),
        ("has_spike_field_ppc", "spike_field_ppc"),
    ):
        if extra.get(flag_key) is False:
            tok_re = re.compile(rf"(?:^|_){re.escape(token)}(?:_|$)")
            bad_leftovers = sorted(rf for rf in actual_rel_files if tok_re.search(Path(rf).stem.lower()))
            for rf in bad_leftovers:
                issues.append(
                    _issue(
                        "MANIFEST_FLAG_FILE_MISMATCH",
                        out / rf,
                        f"run_manifest.json declares {flag_key}=false, but leftover artifact {rf!r} is present.",
                    )
                )

    if not tables:
        issues.append(_issue("NO_OUTPUT_TABLES", out, "No .parquet or .csv tables found"))

    if manifest_cmd == "playbook:repeated_stim_adaptation" and len(ordered_protocol_trials) >= 2:
        if not any(t.stem == "first_vs_last_trial_paired" for t in tables):
            issues.append(
                _issue(
                    "MISSING_FIRST_VS_LAST_CONTRAST",
                    out / "first_vs_last_trial_paired.parquet",
                    f"Protocol has {len(ordered_protocol_trials)} retained trials "
                    f"({ordered_protocol_trials[0]}..{ordered_protocol_trials[-1]}), but first_vs_last_trial_paired is missing.",
                )
            )

    traj_ref_df: pd.DataFrame | None = None
    for traj_cand in (out / "animal_trial_trajectory.parquet", out / "animal_trial_trajectory.csv"):
        if traj_cand.is_file():
            try:
                traj_ref_df = read_table(traj_cand)
            except Exception:
                traj_ref_df = None
            break

    unit_trials_ref_df: pd.DataFrame | None = None
    for ut_cand in (
        out / "unit_trial_responses.parquet",
        out / "unit_trial_responses.csv",
        out / "unit_repeated_trials.parquet",
        out / "unit_repeated_trials.csv",
    ):
        if ut_cand.is_file():
            try:
                unit_trials_ref_df = read_table(ut_cand)
            except Exception:
                unit_trials_ref_df = None
            break

    unit_ev_sum_ref_df: pd.DataFrame | None = None
    for ues_cand in (out / "unit_event_summary.parquet", out / "unit_event_summary.csv"):
        if ues_cand.is_file():
            try:
                unit_ev_sum_ref_df = read_table(ues_cand)
            except Exception:
                unit_ev_sum_ref_df = None
            break

    unit_kin_ref_df: pd.DataFrame | None = None
    for uk_cand in (out / "unit_phase_kinetics.parquet", out / "unit_phase_kinetics.csv"):
        if uk_cand.is_file():
            try:
                unit_kin_ref_df = read_table(uk_cand)
            except Exception:
                unit_kin_ref_df = None
            break

    discovered_anim_tables: list[pd.DataFrame] = []
    for t_probe in tables:
        try:
            d_probe = read_table(t_probe)
        except Exception:
            continue
        p_cols = set(d_probe.columns)
        if (
            not d_probe.empty
            and {"inference_unit_id", "group", "analysis_label"} <= p_cols
            and not (_INFERENTIAL_COLS & p_cols)
            and not _is_sub_animal_table(d_probe)
        ):
            discovered_anim_tables.append(d_probe)

    # Re-derive per-unit adaptation slopes from the (separately spike-validated) unit trial table, then
    # aggregate unit -> recording -> animal exactly like the playbook. Exported animal slopes and their
    # group statistics are checked against THIS chain, never against the exported animal table alone.
    recomputed_anim_slopes: pd.DataFrame | None = None
    if (
        unit_trials_ref_df is not None
        and not unit_trials_ref_df.empty
        and {"recording_id", "unit_key", "trial_index", "delta_rate_hz", "included_for_paired_response"}
        <= set(unit_trials_ref_df.columns)
    ):
        try:
            u_slopes_v = compute_unit_adaptation_slopes(unit_trials_ref_df)
            if not u_slopes_v.empty:
                recomputed_anim_slopes = SubjectInferenceEngine(
                    bundle.recordings,
                    experimental_design=bundle.experimental_design,
                ).aggregate_to_inference_units(u_slopes_v, label_column="analysis_scope")
        except Exception:
            recomputed_anim_slopes = None

    # Re-derive animal-level aperiodic 1/f summaries strictly from locked `bundle.lfp_aperiodic(rid)`
    # with verified per-recording fit ranges (`resolve_aperiodic_fit_labels(..., bundle=bundle)`),
    # honoring any LFP channel subset explicitly declared in `run_manifest.json` (and validating both
    # global AND per-recording LFP channels only when the analysis actually targets LFP aperiodic data!).
    _ap_metric_cols = {"aperiodic_exponent", "aperiodic_offset", "r_squared"}
    has_ap_output_table = any(
        "aperiodic" in t_p.stem.lower()
        for t_p in tables
    ) or any(
        bool(_ap_metric_cols & set(d_p.columns))
        for d_p in discovered_anim_tables
    )
    recomputed_anim_ap: pd.DataFrame | None = None
    ap_global_ch_filter, ap_per_rec_ch_filter, ap_filter_is_lfp_specific = _extract_declared_channel_filter(
        manifest_cfg, extra
    )
    apply_lfp_ch_filter = (ap_global_ch_filter is not None or ap_per_rec_ch_filter is not None) and (
        has_ap_output_table or ap_filter_is_lfp_specific
    )
    locked_ap_filtered_v: pd.DataFrame | None = None
    locked_ap_parts_v = []
    for rid_ap_v in bundle.recording_ids:
        ap_r_v = bundle.lfp_aperiodic(rid_ap_v)
        if ap_r_v is not None and not ap_r_v.empty:
            locked_ap_parts_v.append(ap_r_v)
    if locked_ap_parts_v:
        try:
            from ephysflow.lfp import resolve_aperiodic_fit_labels

            locked_ap_all_v = pd.concat(locked_ap_parts_v, ignore_index=True)
            if apply_lfp_ch_filter and "channel_id" in locked_ap_all_v.columns:
                ch_col_s = locked_ap_all_v["channel_id"].astype(str).str.strip()
                avail_ap_ch = set(ch_col_s.tolist())
                if ap_per_rec_ch_filter is not None and "recording_id" in locked_ap_all_v.columns:
                    rid_col_s = locked_ap_all_v["recording_id"].astype(str).str.strip()
                    avail_by_rid: dict[str, set[str]] = {}
                    for r_k, grp_k in locked_ap_all_v.groupby(rid_col_s, sort=False):
                        avail_by_rid[str(r_k)] = set(grp_k["channel_id"].astype(str).str.strip().tolist())
                    bad_per_rec_ch: list[str] = []
                    for r_decl, ch_decl_set in sorted(ap_per_rec_ch_filter.items()):
                        if r_decl not in avail_by_rid:
                            bad_per_rec_ch.append(f"{r_decl}: unknown recording_id")
                        else:
                            miss_c = sorted(ch_decl_set - avail_by_rid[r_decl])
                            if miss_c:
                                bad_per_rec_ch.append(
                                    f"{r_decl}: unknown channel(s) {miss_c} (available: {sorted(avail_by_rid[r_decl])})"
                                )
                    if bad_per_rec_ch:
                        issues.append(
                            _issue(
                                "INVALID_CHANNEL_FILTER",
                                manifest_path,
                                "run_manifest.json per-recording LFP channel filter contains invalid entries: "
                                + "; ".join(bad_per_rec_ch[:5]),
                            )
                        )
                    keep_ch = [
                        ch_v in ap_per_rec_ch_filter.get(str(rid_v).strip(), set())
                        for rid_v, ch_v in zip(rid_col_s, ch_col_s)
                    ]
                    locked_ap_all_v = locked_ap_all_v.loc[keep_ch].copy()
                elif ap_global_ch_filter is not None:
                    missing_decl_ch = sorted(ap_global_ch_filter - avail_ap_ch)
                    if missing_decl_ch:
                        issues.append(
                            _issue(
                                "INVALID_CHANNEL_FILTER",
                                manifest_path,
                                f"run_manifest.json declared unknown channel(s) {missing_decl_ch} absent from locked "
                                f"lfp_aperiodic (available: {sorted(avail_ap_ch)}).",
                            )
                        )
                    locked_ap_all_v = locked_ap_all_v.loc[ch_col_s.isin(ap_global_ch_filter)].copy()
                if locked_ap_all_v.empty:
                    issues.append(
                        _issue(
                            "INVALID_CHANNEL_FILTER",
                            manifest_path,
                            "run_manifest.json channel filter matched 0 rows in locked lfp_aperiodic.",
                        )
                    )
            if not locked_ap_all_v.empty:
                locked_ap_all_v["aperiodic_fit_range"] = resolve_aperiodic_fit_labels(locked_ap_all_v, bundle=bundle)
                locked_ap_filtered_v = locked_ap_all_v.copy()
                inf_ap_v = SubjectInferenceEngine(
                    bundle.recordings,
                    experimental_design=bundle.experimental_design,
                )
                recomputed_anim_ap = inf_ap_v.aggregate_to_inference_units(
                    locked_ap_all_v, label_column="aperiodic_fit_range"
                )
        except Exception:
            recomputed_anim_ap = None

    # Re-derive animal-level LFP band power & pairwise coupling strictly from locked bundle artifacts
    # so swapped/tampered band labels or altered animal means can never slip past statistical checks!
    _bp_metric_cols = {"band_power_fraction", "band_power", "total_power_1_100"}
    _cpl_metric_cols = {
        "coherence", "imaginary_coherence", "wpli_debiased", "plv", "ppc",
        "amplitude_envelope_correlation", "orth_amplitude_envelope_correlation",
    }
    has_bp_output_table = any(
        ("band" in t_p.stem.lower() or "lfp" in t_p.stem.lower()) and "aperiodic" not in t_p.stem.lower()
        for t_p in tables
    ) or any(bool(_bp_metric_cols & set(d_p.columns)) for d_p in discovered_anim_tables)
    has_cpl_output_table = any("coupling" in t_p.stem.lower() for t_p in tables) or any(
        bool(_cpl_metric_cols & set(d_p.columns)) for d_p in discovered_anim_tables
    )
    apply_lfp_bp_filter = (ap_global_ch_filter is not None or ap_per_rec_ch_filter is not None) and (
        has_bp_output_table or ap_filter_is_lfp_specific
    )
    apply_lfp_cpl_filter = (ap_global_ch_filter is not None or ap_per_rec_ch_filter is not None) and (
        has_cpl_output_table or ap_filter_is_lfp_specific
    )
    declared_band_filter = _extract_declared_band_filter(manifest_cfg, extra)

    def _resolve_locked_lfp_region(rid_v: str, cid_v: str) -> str:
        use_wbc_fb = bundle.lfp_source_domain(rid_v) == "WBC"
        pr_map, gl_map = lfp_wbc_reg if use_wbc_fb else lfp_strict_reg
        return pr_map.get((rid_v, cid_v), gl_map.get(cid_v, "unmapped"))

    recomputed_anim_ap_region: pd.DataFrame | None = None
    if locked_ap_filtered_v is not None and not locked_ap_filtered_v.empty and {"recording_id", "channel_id", "aperiodic_fit_range"} <= set(locked_ap_filtered_v.columns):
        try:
            ap_reg_tmp = locked_ap_filtered_v.copy()
            ap_reg_tmp["region"] = [
                _resolve_locked_lfp_region(str(r_v).strip(), str(c_v).strip())
                for r_v, c_v in zip(ap_reg_tmp["recording_id"], ap_reg_tmp["channel_id"])
            ]
            ap_reg_mapped = ap_reg_tmp.loc[ap_reg_tmp["region"].astype(str) != "unmapped"].copy()
            if not ap_reg_mapped.empty:
                ap_reg_mapped["region_aperiodic"] = (
                    ap_reg_mapped["region"].astype(str) + "__" + ap_reg_mapped["aperiodic_fit_range"].astype(str)
                )
                recomputed_anim_ap_region = SubjectInferenceEngine(
                    bundle.recordings,
                    experimental_design=bundle.experimental_design,
                ).aggregate_to_inference_units(ap_reg_mapped, label_column="region_aperiodic")
        except Exception:
            recomputed_anim_ap_region = None

    recomputed_anim_lfp_bp: pd.DataFrame | None = None
    recomputed_anim_lfp_bp_band: pd.DataFrame | None = None
    locked_bp_filtered_v: pd.DataFrame | None = None
    locked_bp_parts_v = []
    for rid_bp_v in bundle.recording_ids:
        bp_r_v = bundle.lfp_band_power(rid_bp_v)
        if bp_r_v is not None and not bp_r_v.empty:
            locked_bp_parts_v.append(bp_r_v)
    if locked_bp_parts_v:
        try:
            locked_bp_all_v = pd.concat(locked_bp_parts_v, ignore_index=True)
            if apply_lfp_bp_filter and "channel_id" in locked_bp_all_v.columns:
                ch_bp_s = locked_bp_all_v["channel_id"].astype(str).str.strip()
                if ap_per_rec_ch_filter is not None and "recording_id" in locked_bp_all_v.columns:
                    rid_bp_s = locked_bp_all_v["recording_id"].astype(str).str.strip()
                    keep_bp = [
                        c_v in ap_per_rec_ch_filter.get(str(r_v).strip(), set())
                        for r_v, c_v in zip(rid_bp_s, ch_bp_s)
                    ]
                    locked_bp_all_v = locked_bp_all_v.loc[keep_bp].copy()
                elif ap_global_ch_filter is not None:
                    locked_bp_all_v = locked_bp_all_v.loc[ch_bp_s.isin(ap_global_ch_filter)].copy()
            if declared_band_filter is not None and has_bp_output_table and "band" in locked_bp_all_v.columns:
                band_s_bp = locked_bp_all_v["band"].astype(str).str.strip()
                avail_bp_bands = set(band_s_bp.tolist())
                unk_bp_bands = sorted(declared_band_filter - avail_bp_bands)
                if unk_bp_bands:
                    issues.append(
                        _issue(
                            "INVALID_BAND_FILTER",
                            manifest_path,
                            f"run_manifest.json declared unknown LFP band(s) {unk_bp_bands} absent from locked "
                            f"lfp_band_power (available: {sorted(avail_bp_bands)}).",
                        )
                    )
                locked_bp_all_v = locked_bp_all_v.loc[band_s_bp.isin(declared_band_filter)].copy()
                if locked_bp_all_v.empty:
                    issues.append(
                        _issue(
                            "INVALID_BAND_FILTER",
                            manifest_path,
                            "run_manifest.json band filter matched 0 rows in locked lfp_band_power.",
                        )
                    )
            if not locked_bp_all_v.empty and {"recording_id", "channel_id", "band"} <= set(locked_bp_all_v.columns):
                bp_regs = [
                    _resolve_locked_lfp_region(str(r_v).strip(), str(c_v).strip())
                    for r_v, c_v in zip(locked_bp_all_v["recording_id"], locked_bp_all_v["channel_id"])
                ]
                locked_bp_all_v["region"] = bp_regs
                locked_bp_filtered_v = locked_bp_all_v.copy()
                has_bp_regs = any(r != "unmapped" for r in bp_regs)
                inf_bp_v = SubjectInferenceEngine(
                    bundle.recordings,
                    experimental_design=bundle.experimental_design,
                )
                recomputed_anim_lfp_bp_band = inf_bp_v.aggregate_to_inference_units(locked_bp_all_v, label_column="band")
                if has_bp_regs:
                    locked_bp_all_v["region_band"] = (
                        locked_bp_all_v["region"].astype(str) + "__" + locked_bp_all_v["band"].astype(str)
                    )
                    recomputed_anim_lfp_bp = inf_bp_v.aggregate_to_inference_units(
                        locked_bp_all_v, label_column="region_band"
                    )
                else:
                    recomputed_anim_lfp_bp = recomputed_anim_lfp_bp_band
        except Exception:
            recomputed_anim_lfp_bp = None
            recomputed_anim_lfp_bp_band = None

    recomputed_anim_epoch_lfp_bp: pd.DataFrame | None = None
    if hasattr(bundle, "lfp_epoch_band_power"):
        ep_bp_parts_v = []
        for rid_ep_v in bundle.recording_ids:
            ep_r_v = bundle.lfp_epoch_band_power(rid_ep_v)
            if ep_r_v is not None and not ep_r_v.empty:
                ep_bp_parts_v.append(ep_r_v)
        if ep_bp_parts_v:
            try:
                ep_bp_all_v = pd.concat(ep_bp_parts_v, ignore_index=True)
                if apply_lfp_bp_filter and "channel_id" in ep_bp_all_v.columns:
                    ch_ep_s = ep_bp_all_v["channel_id"].astype(str).str.strip()
                    if ap_per_rec_ch_filter is not None and "recording_id" in ep_bp_all_v.columns:
                        rid_ep_s = ep_bp_all_v["recording_id"].astype(str).str.strip()
                        keep_ep = [
                            c_v in ap_per_rec_ch_filter.get(str(r_v).strip(), set())
                            for r_v, c_v in zip(rid_ep_s, ch_ep_s)
                        ]
                        ep_bp_all_v = ep_bp_all_v.loc[keep_ep].copy()
                    elif ap_global_ch_filter is not None:
                        ep_bp_all_v = ep_bp_all_v.loc[ch_ep_s.isin(ap_global_ch_filter)].copy()
                if declared_band_filter is not None and has_bp_output_table and "band" in ep_bp_all_v.columns:
                    ep_bp_all_v = ep_bp_all_v.loc[
                        ep_bp_all_v["band"].astype(str).str.strip().isin(declared_band_filter)
                    ].copy()
                if not ep_bp_all_v.empty and {"recording_id", "phase", "band"} <= set(ep_bp_all_v.columns):
                    ep_bp_all_v["phase_band"] = (
                        ep_bp_all_v["phase"].astype(str) + "__" + ep_bp_all_v["band"].astype(str)
                    )
                    recomputed_anim_epoch_lfp_bp = SubjectInferenceEngine(
                        bundle.recordings,
                        experimental_design=bundle.experimental_design,
                    ).aggregate_to_inference_units(ep_bp_all_v, label_column="phase_band")
            except Exception:
                recomputed_anim_epoch_lfp_bp = None

    recomputed_anim_lfp_cpl: pd.DataFrame | None = None
    recomputed_anim_lfp_cpl_band: pd.DataFrame | None = None
    locked_cpl_filtered_v: pd.DataFrame | None = None
    locked_cpl_filter_emptied = False
    locked_cpl_parts_v = []
    for rid_cp_v in bundle.recording_ids:
        cp_r_v = bundle.lfp_coupling(rid_cp_v)
        if cp_r_v is not None and not cp_r_v.empty:
            locked_cpl_parts_v.append(cp_r_v)
    if locked_cpl_parts_v:
        try:
            locked_cpl_all_v = pd.concat(locked_cpl_parts_v, ignore_index=True)
            had_pre_filter_cpl = not locked_cpl_all_v.empty
            if apply_lfp_cpl_filter and {"channel_i", "channel_j"} <= set(locked_cpl_all_v.columns):
                ci_s = locked_cpl_all_v["channel_i"].astype(str).str.strip()
                cj_s = locked_cpl_all_v["channel_j"].astype(str).str.strip()
                if ap_per_rec_ch_filter is not None and "recording_id" in locked_cpl_all_v.columns:
                    rid_cp_s = locked_cpl_all_v["recording_id"].astype(str).str.strip()
                    keep_cp = [
                        (ci_v in ap_per_rec_ch_filter.get(str(r_v).strip(), set()))
                        and (cj_v in ap_per_rec_ch_filter.get(str(r_v).strip(), set()))
                        for r_v, ci_v, cj_v in zip(rid_cp_s, ci_s, cj_s)
                    ]
                    locked_cpl_all_v = locked_cpl_all_v.loc[keep_cp].copy()
                elif ap_global_ch_filter is not None:
                    locked_cpl_all_v = locked_cpl_all_v.loc[
                        ci_s.isin(ap_global_ch_filter) & cj_s.isin(ap_global_ch_filter)
                    ].copy()
            if declared_band_filter is not None and has_cpl_output_table and "band" in locked_cpl_all_v.columns:
                band_s_cp = locked_cpl_all_v["band"].astype(str).str.strip()
                avail_cp_bands = set(band_s_cp.tolist())
                unk_cp_bands = sorted(declared_band_filter - avail_cp_bands)
                if unk_cp_bands and not has_bp_output_table:
                    issues.append(
                        _issue(
                            "INVALID_BAND_FILTER",
                            manifest_path,
                            f"run_manifest.json declared unknown LFP coupling band(s) {unk_cp_bands} "
                            f"(available: {sorted(avail_cp_bands)}).",
                        )
                    )
                locked_cpl_all_v = locked_cpl_all_v.loc[band_s_cp.isin(declared_band_filter)].copy()
            if had_pre_filter_cpl and locked_cpl_all_v.empty:
                locked_cpl_filter_emptied = True
                locked_cpl_filtered_v = locked_cpl_all_v.copy()
            elif not locked_cpl_all_v.empty and {"recording_id", "channel_i", "channel_j", "band"} <= set(locked_cpl_all_v.columns):
                reg_i_v = [
                    _resolve_locked_lfp_region(str(r_v).strip(), str(c_v).strip())
                    for r_v, c_v in zip(locked_cpl_all_v["recording_id"], locked_cpl_all_v["channel_i"])
                ]
                reg_j_v = [
                    _resolve_locked_lfp_region(str(r_v).strip(), str(c_v).strip())
                    for r_v, c_v in zip(locked_cpl_all_v["recording_id"], locked_cpl_all_v["channel_j"])
                ]
                has_cpl_regs = any(r != "unmapped" for r in reg_i_v) or any(r != "unmapped" for r in reg_j_v)
                locked_cpl_all_v["region_pair"] = ["|".join(sorted((a, b))) for a, b in zip(reg_i_v, reg_j_v)]
                locked_cpl_filtered_v = locked_cpl_all_v.copy()
                cpl_for_agg_v = locked_cpl_all_v.assign(
                    channel_id=locked_cpl_all_v["channel_i"].astype(str) + "|" + locked_cpl_all_v["channel_j"].astype(str)
                )
                inf_cp_v = SubjectInferenceEngine(
                    bundle.recordings,
                    experimental_design=bundle.experimental_design,
                )
                recomputed_anim_lfp_cpl_band = inf_cp_v.aggregate_to_inference_units(cpl_for_agg_v, label_column="band")
                if has_cpl_regs:
                    cpl_for_agg_v["pair_band_label"] = (
                        cpl_for_agg_v["region_pair"].astype(str) + "__" + cpl_for_agg_v["band"].astype(str)
                    )
                    recomputed_anim_lfp_cpl = inf_cp_v.aggregate_to_inference_units(
                        cpl_for_agg_v, label_column="pair_band_label"
                    )
                else:
                    recomputed_anim_lfp_cpl = recomputed_anim_lfp_cpl_band
        except Exception:
            recomputed_anim_lfp_cpl = None
            recomputed_anim_lfp_cpl_band = None

    locked_ap_is_empty = (not locked_ap_parts_v) or (locked_ap_filtered_v is None) or locked_ap_filtered_v.empty
    locked_bp_is_empty = (not locked_bp_parts_v) or (locked_bp_filtered_v is None) or locked_bp_filtered_v.empty
    locked_cpl_is_empty = (not locked_cpl_parts_v) or locked_cpl_filter_emptied or (locked_cpl_filtered_v is None) or locked_cpl_filtered_v.empty

    # Re-scope expected LFP recording / animal-group grids AFTER declared per-recording channel/band filters!
    # E.g., if 1 of 6 animals declares only 1 channel while 5 declare 2+ channels, only those 5 animals
    # have valid channel pairs and are expected in coupling outputs.
    if apply_lfp_ch_filter:
        expected_ap_recordings = (
            set(locked_ap_filtered_v["recording_id"].astype(str).str.strip())
            if (locked_ap_filtered_v is not None and not locked_ap_filtered_v.empty and "recording_id" in locked_ap_filtered_v.columns)
            else set()
        )
        expected_ap_animal_groups = {rec_to_animal_group[r] for r in expected_ap_recordings if r in rec_to_animal_group}
    if apply_lfp_bp_filter or (declared_band_filter is not None and has_bp_output_table):
        expected_lfp_bp_recordings = (
            set(locked_bp_filtered_v["recording_id"].astype(str).str.strip())
            if (locked_bp_filtered_v is not None and not locked_bp_filtered_v.empty and "recording_id" in locked_bp_filtered_v.columns)
            else set()
        )
        expected_lfp_bp_animal_groups = {
            rec_to_animal_group[r] for r in expected_lfp_bp_recordings if r in rec_to_animal_group
        }
    if apply_lfp_cpl_filter or (declared_band_filter is not None and has_cpl_output_table):
        expected_cpl_recordings = (
            set(locked_cpl_filtered_v["recording_id"].astype(str).str.strip())
            if (locked_cpl_filtered_v is not None and not locked_cpl_filtered_v.empty and "recording_id" in locked_cpl_filtered_v.columns)
            else set()
        )
        expected_cpl_animal_groups = {rec_to_animal_group[r] for r in expected_cpl_recordings if r in rec_to_animal_group}

    override_anim_map: dict[str, pd.DataFrame] = {}
    if recomputed_anim_slopes is not None:
        override_anim_map["animal_adaptation_slopes"] = recomputed_anim_slopes
    if recomputed_anim_ap is not None:
        override_anim_map["animal_lfp_aperiodic"] = recomputed_anim_ap
        override_anim_map["lfp_aperiodic_animal"] = recomputed_anim_ap
    if recomputed_anim_ap_region is not None:
        override_anim_map["animal_lfp_aperiodic_by_region"] = recomputed_anim_ap_region
    if recomputed_anim_lfp_bp is not None:
        override_anim_map["animal_lfp_region_bands"] = recomputed_anim_lfp_bp
        override_anim_map["lfp_band_power_animal"] = recomputed_anim_lfp_bp
    if recomputed_anim_lfp_bp_band is not None:
        override_anim_map["animal_lfp_bands_only"] = recomputed_anim_lfp_bp_band
    if recomputed_anim_epoch_lfp_bp is not None:
        override_anim_map["lfp_epoch_band_power_animal"] = recomputed_anim_epoch_lfp_bp
    if recomputed_anim_lfp_cpl is not None:
        override_anim_map["animal_lfp_coupling"] = recomputed_anim_lfp_cpl
    if recomputed_anim_lfp_cpl_band is not None:
        override_anim_map["animal_lfp_coupling_bands_only"] = recomputed_anim_lfp_cpl_band

    for pq_p, csv_p in stem_pairs:
        try:
            d_pq = read_table(pq_p)
            d_csv = read_table(csv_p)
            same, reason = _tables_values_equal(d_pq, d_csv)
            if not same:
                issues.append(_issue("PARQUET_CSV_MISMATCH", csv_p, f"{pq_p.name} vs {csv_p.name}: {reason}"))
        except Exception as exc:
            issues.append(_issue("UNREADABLE_TABLE_PAIR", csv_p, str(exc)))

    for tbl in tables:
        try:
            df = read_table(tbl)
        except Exception as exc:
            issues.append(_issue("UNREADABLE_TABLE", tbl, str(exc)))
            continue
        cols = set(df.columns)
        # Reject any +/-inf value in numeric metric or inferential columns (never valid observations!)
        if not df.empty:
            inf_bad_cols: list[str] = []
            for c_inf in df.columns:
                if pd.api.types.is_bool_dtype(df[c_inf]):
                    continue
                if pd.api.types.is_numeric_dtype(df[c_inf]):
                    arr_inf = pd.to_numeric(df[c_inf], errors="coerce").to_numpy(float)
                    if np.any(np.isinf(arr_inf)):
                        inf_bad_cols.append(str(c_inf))
            if inf_bad_cols:
                issues.append(
                    _issue(
                        "NON_FINITE_INF_VALUE",
                        tbl,
                        f"Table contains infinite (+/-inf) value(s) in column(s) {inf_bad_cols[:6]}; "
                        "non-finite infinities must not be counted as valid measurements or exported as statistics.",
                    )
                )
        inf_present = sorted(_INFERENTIAL_COLS & cols)
        is_sub_animal_tbl = _is_sub_animal_table(df)
        rate_cols = [c for c in _RATE_COLS if c in cols]
        ent_cols = [c for c in _GRID_ENTITY_COLS if c in cols]
        win_cols = [c for c in _GRID_WINDOW_COLS if c in cols]

        # Animal adaptation slopes MUST equal the unit -> recording -> animal aggregation of slopes re-fitted
        # from the exported unit trial rows (never trusted as an independent, freely editable table).
        if (
            recomputed_anim_slopes is not None
            and "adaptation_slope_hz_per_trial" in cols
            and {"inference_unit_id", "group", "analysis_label"} <= cols
            and not inf_present
            and not is_sub_animal_tbl
        ):
            exp_sl_map = {
                (str(r.inference_unit_id).strip(), str(r.group).strip(), str(r.analysis_label).strip()): r
                for r in recomputed_anim_slopes.itertuples(index=False)
            }
            obs_sl_keys = [
                (str(r.inference_unit_id).strip(), str(r.group).strip(), str(r.analysis_label).strip())
                for r in df.itertuples(index=False)
            ]
            sl_errs: list[str] = []
            miss_sl = sorted(set(exp_sl_map) - set(obs_sl_keys))
            extra_sl = sorted(set(obs_sl_keys) - set(exp_sl_map))
            if miss_sl:
                sl_errs.append(f"missing animal slope row(s) {miss_sl[:4]}")
            if extra_sl:
                sl_errs.append(f"unexpected animal slope row(s) {extra_sl[:4]}")
            for r_sl, k_sl in zip(df.itertuples(index=False), obs_sl_keys):
                exp_r_sl = exp_sl_map.get(k_sl)
                if exp_r_sl is None:
                    continue
                for c_sl in (
                    "adaptation_slope_hz_per_trial",
                    "adaptation_slope_hz_per_min",
                    "last_minus_first_delta_hz",
                    "own_last_minus_first_delta_hz",
                    "n_valid_trials",
                ):
                    if c_sl not in cols or not hasattr(exp_r_sl, c_sl):
                        continue
                    rv_sl = float(pd.to_numeric(pd.Series([getattr(r_sl, c_sl)]), errors="coerce").iloc[0])
                    ev_sl = float(pd.to_numeric(pd.Series([getattr(exp_r_sl, c_sl)]), errors="coerce").iloc[0])
                    if np.isfinite(rv_sl) != np.isfinite(ev_sl) or (
                        np.isfinite(ev_sl) and not np.isclose(rv_sl, ev_sl, rtol=1e-6, atol=1e-9)
                    ):
                        sl_errs.append(f"{k_sl}.{c_sl}={rv_sl:.6g} != re-fitted from unit trials {ev_sl:.6g}")
                if len(sl_errs) >= 5:
                    break
            if sl_errs:
                issues.append(
                    _issue(
                        "ADAPTATION_SLOPE_MISMATCH",
                        tbl,
                        "Animal adaptation slopes disagree with slopes re-fitted from unit trial responses: "
                        + "; ".join(sl_errs[:5]),
                    )
                )

        # 4a. Pseudoreplication caution & inferential statistics validity checks (including empty-table rejection!)
        if inf_present:
            stem_low_inf = tbl.stem.lower()
            leaked = sorted(_FORBIDDEN_ENTITY_COLS & cols)
            if is_sub_animal_tbl:
                sub_desc = leaked if leaked else ["sub_animal_statistical_unit"]
                issues.append(
                    _warning(
                        "PSEUDOREPLICATION_CAUTION",
                        tbl,
                        f"CAUTION (Pseudoreplication Risk): Table has inferential column(s) {inf_present} at sub-animal level "
                        f"({sub_desc}). Sub-animal statistics are retained for exploratory sensitivity, but observations "
                        "within the same animal are non-independent — interpret p/q values with caution alongside "
                        "animal-level summaries.",
                    )
                )
            is_first_last_tbl = tbl.stem == "first_vs_last_trial_paired" or (
                "contrast" in cols
                and not df.empty
                and df["contrast"].astype(str).str.strip().str.match(r"^trial_\d+_vs_trial_\d+$").any()
            )
            if df.empty:
                expect_nonempty_inf = False
                if tbl.stem == "first_vs_last_trial_paired":
                    expect_nonempty_inf = len(ordered_protocol_trials) >= 2 and bool(expected_sua_event_animal_groups)
                elif "adaptation" in stem_low_inf or "trial" in stem_low_inf or is_repeated_trial_context:
                    expect_nonempty_inf = bool(expected_sua_event_animal_groups)
                elif "phase_paired" in stem_low_inf or "paired_phase" in stem_low_inf or "kinetics" in stem_low_inf:
                    expect_nonempty_inf = len(bundle_phases_set) >= 2 and bool(expected_sua_sliding_animal_groups)
                elif "phase_evoked" in stem_low_inf:
                    expect_nonempty_inf = bool(expected_pe_animal_groups)
                elif "coupling" in stem_low_inf:
                    expect_nonempty_inf = bool(expected_cpl_animal_groups)
                elif "aperiodic" in stem_low_inf:
                    expect_nonempty_inf = bool(expected_ap_animal_groups)
                elif "lfp" in stem_low_inf or "band" in stem_low_inf:
                    expect_nonempty_inf = bool(expected_lfp_bp_animal_groups)
                else:
                    expect_nonempty_inf = bool(expected_sua_animal_groups or expected_all_animal_groups)

                if expect_nonempty_inf:
                    issues.append(
                        _issue(
                            "EMPTY_REQUIRED_OUTPUT_TABLE",
                            tbl,
                            f"Inferential table {tbl.name!r} has 0 rows even though locked protocol contains analyzable data.",
                        )
                    )
                if tbl.stem == "first_vs_last_trial_paired" and len(ordered_protocol_trials) >= 2 and expected_sua_event_animal_groups:
                    issues.append(
                        _issue(
                            "FIRST_LAST_TRIAL_ENDPOINT_MISMATCH",
                            tbl,
                            f"first_vs_last_trial_paired is empty; expected contrast "
                            f"{ordered_protocol_trials[-1]}_vs_{ordered_protocol_trials[0]}.",
                        )
                    )
            else:
                if "test_status" in cols:
                    st_s = df["test_status"].fillna("").astype(str).str.strip().str.lower()
                    untested = (
                        st_s.str.startswith("descriptive_underpowered")
                        | st_s.str.startswith("not_estimable")
                        | st_s.str.startswith("no_shared")
                        | st_s.str.startswith("unsupported")
                    )
                    if untested.any():
                        for ic in inf_present:
                            iv = pd.to_numeric(df.loc[untested, ic], errors="coerce")
                            if iv.notna().any():
                                issues.append(
                                    _issue(
                                        "UNDERPOWERED_TEST_HAS_P_VALUE",
                                        tbl,
                                        f"Column {ic!r} has finite p/q value(s) on rows gated as untested ({st_s[untested].unique().tolist()[:3]}).",
                                    )
                                )
                                break
                    tested_rows = (st_s == "tested") | st_s.str.startswith("tested_")
                    if tested_rows.any() and "analysis_label" in cols:
                        lab_inf_s = df["analysis_label"].fillna("").astype(str).str.strip()
                        unverified_lab = (
                            lab_inf_s.isin({"aperiodic_range_unknown", "aperiodic_unestimable"})
                            | lab_inf_s.str.endswith("__aperiodic_range_unknown")
                            | lab_inf_s.str.endswith("__aperiodic_unestimable")
                        )
                        if (tested_rows & unverified_lab).any():
                            issues.append(
                                _issue(
                                    "UNVERIFIED_FIT_RANGE_TESTED",
                                    tbl,
                                    "Inferential table ran a group test on unverified 1/f fit range label(s) "
                                    f"({sorted(set(lab_inf_s[tested_rows & unverified_lab]))}); preserve descriptive values only.",
                                )
                            )
                    if tested_rows.any():
                        req_p_cols = [c for c in ("p_value", "fdr_q_value", "q_value", "p_adj") if c in cols] or inf_present
                        for ic in req_p_cols:
                            iv_t = pd.to_numeric(df.loc[tested_rows, ic], errors="coerce")
                            if iv_t.isna().any() or not np.all(np.isfinite(iv_t.to_numpy(float))):
                                issues.append(
                                    _issue(
                                        "TESTED_ROW_MISSING_P_VALUE",
                                        tbl,
                                        f"Row(s) marked test_status='tested' have non-finite {ic!r} (unestimable zero-variance tests must be marked not_estimable).",
                                    )
                                )
                                break
                        # Universal underpowered-test gate: any row marked 'tested' with sample size < minimum_n_for_test fails!
                        min_n_gate = int(manifest_cfg.get("minimum_n_for_test", 6))
                        if min_n_gate > 0:
                            under_n_msgs: list[str] = []
                            df_tested_n = df.loc[tested_rows]
                            if "n_pairs" in cols:
                                np_vals = pd.to_numeric(df_tested_n["n_pairs"], errors="coerce")
                                if (np_vals < min_n_gate).any():
                                    under_n_msgs.append(f"n_pairs={np_vals[np_vals < min_n_gate].tolist()[:3]} < {min_n_gate}")
                            elif "n_animals" in cols:
                                na_vals = pd.to_numeric(df_tested_n["n_animals"], errors="coerce")
                                if (na_vals < min_n_gate).any():
                                    under_n_msgs.append(f"n_animals={na_vals[na_vals < min_n_gate].tolist()[:3]} < {min_n_gate}")
                            elif {"n_vehicle", "n_treatment"} <= cols:
                                nv_nt = pd.to_numeric(df_tested_n["n_vehicle"], errors="coerce") + pd.to_numeric(df_tested_n["n_treatment"], errors="coerce")
                                if (nv_nt < min_n_gate).any():
                                    under_n_msgs.append(f"n_vehicle+n_treatment={nv_nt[nv_nt < min_n_gate].tolist()[:3]} < {min_n_gate}")
                            else:
                                grp_n_cols_u = [
                                    c for c in cols
                                    if c.startswith("n_") and f"mean_{c[2:]}" in cols
                                ]
                                if grp_n_cols_u:
                                    tot_gn = sum(pd.to_numeric(df_tested_n[c], errors="coerce").fillna(0.0) for c in grp_n_cols_u)
                                    if (tot_gn < min_n_gate).any():
                                        under_n_msgs.append(f"total group N={tot_gn[tot_gn < min_n_gate].tolist()[:3]} < {min_n_gate}")
                            if under_n_msgs:
                                issues.append(
                                    _issue(
                                        "UNDERPOWERED_TEST_MARKED_TESTED",
                                        tbl,
                                        f"Inferential row(s) marked test_status='tested' despite N < minimum_n_for_test ({min_n_gate}): "
                                        + "; ".join(under_n_msgs),
                                    )
                                )
                for ic in inf_present:
                    iv_all = pd.to_numeric(df[ic], errors="coerce").dropna().to_numpy(float)
                    if iv_all.size and (np.any(iv_all < -1e-12) or np.any(iv_all > 1.0 + 1e-12)):
                        issues.append(_issue("INVALID_P_OR_Q_VALUE", tbl, f"Column {ic!r} has probability outside [0, 1]."))
                if {"p_value", "fdr_q_value"} <= cols:
                    pv = pd.to_numeric(df["p_value"], errors="coerce").to_numpy(float)
                    qv = pd.to_numeric(df["fdr_q_value"], errors="coerce").to_numpy(float)
                    both_pq = np.isfinite(pv) & np.isfinite(qv)
                    if np.any(both_pq) and np.any(qv[both_pq] + 1e-9 < pv[both_pq]):
                        issues.append(_issue("INVALID_P_OR_Q_VALUE", tbl, "fdr_q_value is smaller than raw p_value."))

                # Guard against self-contrasts (e.g., infusion_vs_infusion on a single-phase protocol)
                if "contrast" in cols:
                    self_contrasts = []
                    for c_val in df["contrast"].dropna().astype(str).str.strip().tolist():
                        if "_vs_" in c_val:
                            lhs_c, rhs_c = c_val.split("_vs_", 1)
                            if lhs_c.strip() and lhs_c.strip() == rhs_c.strip():
                                self_contrasts.append(c_val)
                    if self_contrasts:
                        issues.append(
                            _issue(
                                "INVALID_SELF_CONTRAST",
                                tbl,
                                f"Paired contrast table compares a phase/label against itself: {sorted(set(self_contrasts))}.",
                            )
                        )
                if {"pre_label", "post_label"} <= cols:
                    self_did = [
                        f"{a}_vs_{b}"
                        for a, b in zip(
                            df["pre_label"].fillna("").astype(str).str.strip(),
                            df["post_label"].fillna("").astype(str).str.strip(),
                        )
                        if a and a == b
                    ]
                    if self_did:
                        issues.append(
                            _issue(
                                "INVALID_SELF_CONTRAST",
                                tbl,
                                f"Difference-in-Differences table uses identical pre_label and post_label: {sorted(set(self_did))}.",
                            )
                        )
                if (
                    ("phase_paired" in stem_low_inf or "paired_phase" in stem_low_inf or "kinetics" in stem_low_inf or "vehicle_did" in stem_low_inf)
                    and len(bundle_phases_set) < 2
                ):
                    issues.append(
                        _issue(
                            "INVALID_SELF_CONTRAST",
                            tbl,
                            f"Phase contrast/kinetics table {tbl.name!r} has rows even though locked bundle.epochs has fewer than 2 distinct phases ({sorted(bundle_phases_set)}).",
                        )
                    )

                # Guard against fabricated group counts or unknown/misspelled group columns
                true_cohort_groups = {
                    str(g).strip()
                    for g in bundle.recordings["group"].dropna().tolist()
                    if str(g).strip()
                }
                _reserved_n_cols = {
                    "n_groups", "n_pairs", "n_animals", "n_vehicle", "n_treatment",
                    "n_valid_trials", "n_recordings", "n_recordings_in_animal", "n_units",
                    "n_entities_aggregated", "n_events_with_phase", "n_observable_events",
                    "n_permutations_evaluated", "n_levels", "n_units_in_cluster", "n_units_total",
                    "n_channels", "n_fit_bins", "n_spikes",
                }
                unknown_group_cols = sorted(
                    c[2:]
                    for c in cols
                    if c.startswith("n_")
                    and c not in _reserved_n_cols
                    and f"mean_{c[2:]}" in cols
                    and true_cohort_groups
                    and c[2:] not in true_cohort_groups
                )
                if unknown_group_cols:
                    issues.append(
                        _issue(
                            "INVALID_GROUP_ORDER",
                            tbl,
                            f"Inferential table contains unknown/misspelled group column(s) {unknown_group_cols} "
                            f"not present in locked bundle.recordings['group'] ({sorted(true_cohort_groups)}).",
                        )
                    )
                if "n_groups" in cols:
                    ng_vals = pd.to_numeric(df["n_groups"], errors="coerce").dropna().to_numpy(float)
                    if ng_vals.size and true_cohort_groups:
                        max_ng = int(np.max(ng_vals))
                        min_ng = int(np.min(ng_vals))
                        if min_ng < 0 or max_ng > len(true_cohort_groups):
                            issues.append(
                                _issue(
                                    "INVALID_GROUP_COUNT",
                                    tbl,
                                    f"Inferential table reports n_groups in [{min_ng}, {max_ng}], outside valid range "
                                    f"[0, {len(true_cohort_groups)}] for locked bundle.recordings "
                                    f"({sorted(true_cohort_groups)}).",
                                )
                            )
                        elif min_ng < 1 and "test_status" in cols:
                            st_ng = df["test_status"].fillna("").astype(str).str.strip().str.lower()
                            zero_tested = (pd.to_numeric(df["n_groups"], errors="coerce") < 1) & (
                                (st_ng == "tested") | st_ng.str.startswith("tested_")
                            )
                            if zero_tested.any():
                                issues.append(
                                    _issue(
                                        "INVALID_GROUP_COUNT",
                                        tbl,
                                        "Inferential table marks row(s) as tested despite n_groups < 1.",
                                    )
                                )
                    present_group_n_cols = [f"n_{g}" for g in sorted(true_cohort_groups) if f"n_{g}" in cols]
                    if present_group_n_cols and ng_vals.size:
                        if any(int(round(v)) != len(present_group_n_cols) for v in ng_vals):
                            issues.append(
                                _issue(
                                    "INVALID_GROUP_COUNT",
                                    tbl,
                                    f"Inferential table reports n_groups={sorted({int(round(v)) for v in ng_vals})}, "
                                    f"which disagrees with the {len(present_group_n_cols)} distinct group count column(s) "
                                    f"present ({present_group_n_cols}).",
                                )
                            )

                # Recompute inferential test_status, statistic, p_value, and fdr_q_value directly from animal tables!
                # Skip animal-only recomputation on explicitly retained sub-animal inferential tables.
                exp_inf_df = (
                    None
                    if is_sub_animal_tbl
                    else _recompute_expected_inferential_table(
                        tbl.stem,
                        df,
                        out_dir=out,
                        bundle=bundle,
                        manifest_cfg=manifest_cfg,
                        anim_tables=discovered_anim_tables,
                        manifest_extra=extra,
                        override_anim_tables=override_anim_map or None,
                    )
                )
                if exp_inf_df is not None and not exp_inf_df.empty:
                    common_inf_cols = [c for c in exp_inf_df.columns if c in df.columns]
                    if len(df) != len(exp_inf_df) or not {"test_status", "p_value"} <= set(common_inf_cols):
                        issues.append(
                            _issue(
                                "INFERENTIAL_STATISTICS_MISMATCH",
                                tbl,
                                f"Inferential table shape/columns ({df.shape}) disagree with recomputed animal-level statistics ({exp_inf_df.shape}).",
                            )
                        )
                    else:
                        eq_inf, reason_inf = _tables_values_equal(exp_inf_df[common_inf_cols], df[common_inf_cols])
                        if not eq_inf:
                            issues.append(
                                _issue(
                                    "INFERENTIAL_STATISTICS_MISMATCH",
                                    tbl,
                                    f"Inferential statistics disagree with recomputed animal-level test ({reason_inf}).",
                                )
                            )

                # 4a-i. Paired within-group contrast completeness & numeric first-vs-last trial endpoint check!
                if is_first_last_tbl:
                    exp_c_groups = expected_sua_event_groups
                elif "phase" in stem_low_inf or "sliding" in stem_low_inf:
                    exp_c_groups = {g for _, g in (expected_sua_sliding_animal_groups or expected_sua_epoch_animal_groups)}
                else:
                    exp_c_groups = expected_sua_groups
                if {"group", "contrast"} <= cols and exp_c_groups:
                    obs_c_groups = set(df["group"].astype(str).str.strip())
                    if bundle.experimental_design == "paired" or obs_c_groups != {"all"}:
                        miss_c_groups = sorted(exp_c_groups - obs_c_groups)
                        if miss_c_groups:
                            issues.append(
                                _issue(
                                    "MISSING_PROTOCOL_ANIMAL_GROUPS",
                                    tbl,
                                    f"Paired contrast table dropped experimental group(s): {miss_c_groups}.",
                                )
                            )
                if is_first_last_tbl and "contrast" in cols and not is_sub_animal_tbl:
                    cand_trials = ordered_protocol_trials
                    if not cand_trials and traj_ref_df is not None and "analysis_label" in traj_ref_df.columns:
                        cand_trials = sort_trial_labels(traj_ref_df["analysis_label"])
                    if len(cand_trials) >= 2:
                        true_first, true_last = cand_trials[0], cand_trials[-1]
                        exp_contrast = f"{true_last}_vs_{true_first}"
                        obs_contrasts = sorted({str(c).strip() for c in df["contrast"].dropna().tolist()})
                        if obs_contrasts != [exp_contrast]:
                            issues.append(
                                _issue(
                                    "FIRST_LAST_TRIAL_ENDPOINT_MISMATCH",
                                    tbl,
                                    f"First-vs-last trial contrast used {obs_contrasts}, expected numeric endpoints "
                                    f"{exp_contrast!r} (first={true_first!r}, last={true_last!r}).",
                                )
                            )
                        elif (
                            traj_ref_df is not None
                            and {"inference_unit_id", "group", "analysis_label", "delta_rate_hz"} <= set(traj_ref_df.columns)
                            and "mean_paired_delta" in cols
                            and "group" in cols
                        ):
                            for crow in df.itertuples(index=False):
                                grp_c = str(getattr(crow, "group", "")).strip()
                                sub_tr = (
                                    traj_ref_df
                                    if grp_c == "all"
                                    else traj_ref_df.loc[traj_ref_df["group"].astype(str).str.strip() == grp_c]
                                )
                                if sub_tr.empty:
                                    issues.append(
                                        _issue(
                                            "FIRST_LAST_TRIAL_ENDPOINT_MISMATCH",
                                            tbl,
                                            f"animal_trial_trajectory has no source rows for group={grp_c!r} to verify contrast.",
                                        )
                                    )
                                    continue
                                piv = (
                                    sub_tr.assign(_v=pd.to_numeric(sub_tr["delta_rate_hz"], errors="coerce"))
                                    .pivot_table(index="inference_unit_id", columns="analysis_label", values="_v", aggfunc="mean")
                                )
                                if true_first in piv.columns and true_last in piv.columns:
                                    d_vec = (piv[true_last] - piv[true_first]).dropna().to_numpy(float)
                                    exp_md = float(np.mean(d_vec)) if d_vec.size else float("nan")
                                    rep_md = float(pd.to_numeric(pd.Series([getattr(crow, "mean_paired_delta")]), errors="coerce").iloc[0])
                                    bad_np = "n_pairs" in cols and int(getattr(crow, "n_pairs")) != int(d_vec.size)
                                    bad_md = bool(d_vec.size) and (
                                        not np.isfinite(rep_md) or not np.isclose(rep_md, exp_md, rtol=1e-4, atol=1e-4)
                                    )
                                    if bad_np or bad_md:
                                        issues.append(
                                            _issue(
                                                "FIRST_LAST_TRIAL_ENDPOINT_MISMATCH",
                                                tbl,
                                                f"Group {grp_c!r} reported mean_paired_delta={rep_md:.4f} "
                                                f"(n_pairs={getattr(crow, 'n_pairs', '?')}) disagrees with true "
                                                f"{true_last} - {true_first} delta={exp_md:.4f} (n_pairs={d_vec.size}).",
                                            )
                                        )

        # 4a-ii. Stale event/phase-evoked output when locked bundle has 0 events + causal latency/probability checks!
        if bundle.events.empty and not df.empty:
            if ({"event_id"} <= cols) or ({"n_events_with_phase", "evoked_response_probability"} & cols):
                issues.append(
                    _issue(
                        "STALE_EVENT_OUTPUT_WITH_NO_EVENTS",
                        tbl,
                        "Table reports event / phase-evoked results even though locked bundle.events has 0 events.",
                    )
                )

        if "median_first_spike_latency_ms" in cols and not df.empty:
            lat_vals = pd.to_numeric(df["median_first_spike_latency_ms"], errors="coerce").dropna().to_numpy(float)
            lo_ms = valid_evoked_win_ms[0] if valid_evoked_win_ms is not None else 0.0
            hi_ms = valid_evoked_win_ms[1] if valid_evoked_win_ms is not None else np.inf
            if lat_vals.size and (np.any(lat_vals < lo_ms - 1e-4) or np.any(lat_vals > hi_ms + 1e-4)):
                issues.append(
                    _issue(
                        "INVALID_CAUSAL_EVOKED_WINDOW",
                        tbl,
                        f"median_first_spike_latency_ms range [{float(np.min(lat_vals)):.3f}, {float(np.max(lat_vals)):.3f}] ms "
                        f"violates causal post-onset window [{lo_ms:.3f}, {hi_ms:.3f}] ms.",
                    )
                )

        if "evoked_response_probability" in cols and not df.empty:
            prob_vals = pd.to_numeric(df["evoked_response_probability"], errors="coerce").to_numpy(float)
            fin_p = prob_vals[np.isfinite(prob_vals)]
            if fin_p.size and (np.any(fin_p < -1e-9) or np.any(fin_p > 1.0 + 1e-9)):
                issues.append(
                    _issue("INVALID_PROBABILITY_VALUE", tbl, "evoked_response_probability falls outside [0, 1].")
                )
            if "n_observable_events" in cols:
                n_obs_v = pd.to_numeric(df["n_observable_events"], errors="coerce").to_numpy(float)
                if np.any((n_obs_v > 0) & ~np.isfinite(prob_vals)) or np.any((n_obs_v <= 0) & np.isfinite(prob_vals)):
                    issues.append(
                        _issue(
                            "PHASE_EVOKED_OBSERVABILITY_MISMATCH",
                            tbl,
                            "evoked_response_probability finiteness disagrees with n_observable_events > 0.",
                        )
                    )
                if "unit_key" in cols:
                    bad_quant: list[str] = []
                    for idx_q, (n_q, p_q) in enumerate(zip(n_obs_v, prob_vals)):
                        if np.isfinite(n_q) and n_q > 0 and np.isfinite(p_q):
                            k_imp = p_q * n_q
                            if abs(k_imp - round(k_imp)) > 1e-4 or round(k_imp) < 0 or round(k_imp) > int(round(n_q)):
                                bad_quant.append(
                                    f"row {idx_q}: probability={p_q:.6f} * n_observable_events={int(round(n_q))} = {k_imp:.4f} is not an integer trial count"
                                )
                                if len(bad_quant) >= 5:
                                    break
                    if bad_quant:
                        issues.append(
                            _issue(
                                "PHASE_EVOKED_RESPONSE_MISMATCH",
                                tbl,
                                "Unit evoked_response_probability is incompatible with integer response count out of n_observable_events: "
                                + "; ".join(bad_quant),
                            )
                        )

            # Recompute unit- and animal-level phase-evoked counts, response probabilities, latencies & modulation depths
            # strictly from locked bundle spike trains, pre-onset phases, and shared `has_sufficient_valid_duration` gate!
            if not has_invalid_evoked_win_cfg and (
                {"unit_key", "recording_id"} <= cols or {"inference_unit_id", "analysis_label"} <= cols
            ):
                eff_ev_win = valid_evoked_win_ms if valid_evoked_win_ms is not None else (0.0, 200.0)
                ew_s, ew_e = eff_ev_win[0] / 1000.0, eff_ev_win[1] / 1000.0
                ew_decl = ew_e - ew_s
                pe_mvf = safe_manifest_mvf
                pe_nbins = max(1, int(manifest_cfg.get("n_phase_bins", 4)))

                wbc_reg_pe = _build_bundle_region_lookup(bundle.regions, stream_id="WBC", allow_wbc_fallback=False)

                def _resolve_unit_reg_pe(rid_u_s: str, cid_u_s: str) -> str:
                    if not cid_u_s:
                        return "unmapped"
                    reg_w = wbc_reg_pe[0].get((rid_u_s, cid_u_s), wbc_reg_pe[1].get(cid_u_s, "unmapped"))
                    if reg_w != "unmapped":
                        return reg_w
                    return _resolve_locked_lfp_region(rid_u_s, cid_u_s)

                locked_pe_rows: list[dict[str, Any]] = []
                for rid_pe in bundle.recording_ids:
                    if custom_phase_band_v is not None and hasattr(bundle, "compute_event_pre_onset_phases"):
                        try:
                            ph_pe = bundle.compute_event_pre_onset_phases(rid_pe, band_hz=custom_phase_band_v, event_name=req_ev_filter)
                        except Exception:
                            ph_pe = None
                    else:
                        ph_pe = bundle.event_pre_onset_phases(rid_pe)
                    if ph_pe is None or ph_pe.empty or rid_pe not in clocks_by_rec:
                        continue
                    w_ph_all = ph_pe.copy()
                    if "event_name" not in w_ph_all.columns:
                        w_ph_all["event_name"] = "default_event"
                    w_ph_all["event_name"] = w_ph_all["event_name"].fillna("").astype(str).str.strip()
                    if req_ev_filter:
                        w_ph_all = w_ph_all.loc[w_ph_all["event_name"] == req_ev_filter]
                    w_ph_all = w_ph_all.dropna(subset=["phase_rad"])
                    if w_ph_all.empty:
                        continue

                    units_pe_df = bundle.curated_units(rid_pe)
                    pk_ch_pe: dict[str, str] = {}
                    if not units_pe_df.empty and "unit_key" in units_pe_df.columns:
                        for ur_pe in units_pe_df.itertuples(index=False):
                            uk_p = str(getattr(ur_pe, "unit_key", "")).strip()
                            pch_p = str(getattr(ur_pe, "peak_channel_id", "") or getattr(ur_pe, "channel_id", "") or getattr(ur_pe, "mask_key", "") or "").strip()
                            if uk_p and pch_p:
                                pk_ch_pe[uk_p] = pch_p

                    has_ch_pe = "channel_id" in w_ph_all.columns
                    band_tag_v = (
                        f"pre_onset_{custom_phase_band_v[0]:g}_{custom_phase_band_v[1]:g}Hz_evoked"
                        if custom_phase_band_v is not None
                        else "pre_onset_theta_evoked"
                    )
                    for ev_nm_k, sub_ph_k in w_ph_all.groupby("event_name", sort=False):
                        sub_ph_k = sub_ph_k.copy()
                        if has_ch_pe:
                            sub_ph_k["_ch_str"] = sub_ph_k["channel_id"].fillna("").astype(str).str.strip()
                            avail_lfp_chs_k = set(sub_ph_k["_ch_str"].tolist())
                            sub_ph_k["_lfp_reg"] = [_resolve_locked_lfp_region(rid_pe, c) for c in sub_ph_k["_ch_str"].tolist()]
                        else:
                            avail_lfp_chs_k = set()
                            sub_ph_k["_ch_str"] = ""
                            sub_ph_k["_lfp_reg"] = "unmapped"
                        rec_ev_phase_k = (
                            sub_ph_k.groupby(["event_id", "event_time_s"], as_index=False)["phase_rad"]
                            .agg(_circular_mean_phase_rad_safe)
                            .dropna(subset=["phase_rad"])
                            .sort_values("event_time_s")
                        )
                        scope_k = f"{band_tag_v}__{ev_nm_k}" if ev_nm_k else band_tag_v
                        for uk_k, sp_raw_k in pure_sua_trains_by_rec.get(rid_pe, {}).items():
                            uk_ks = str(uk_k)
                            u_ch_k = pk_ch_pe.get(uk_ks, "")
                            u_reg_k = _resolve_unit_reg_pe(rid_pe, u_ch_k)
                            if has_ch_pe and u_ch_k and u_ch_k in avail_lfp_chs_k:
                                ev_phase_k = (
                                    sub_ph_k.loc[sub_ph_k["_ch_str"] == u_ch_k]
                                    .groupby(["event_id", "event_time_s"], as_index=False)["phase_rad"]
                                    .agg(_circular_mean_phase_rad_safe)
                                    .dropna(subset=["phase_rad"])
                                    .sort_values("event_time_s")
                                )
                            elif has_ch_pe and u_reg_k != "unmapped" and (sub_ph_k["_lfp_reg"] == u_reg_k).any():
                                ev_phase_k = (
                                    sub_ph_k.loc[sub_ph_k["_lfp_reg"] == u_reg_k]
                                    .groupby(["event_id", "event_time_s"], as_index=False)["phase_rad"]
                                    .agg(_circular_mean_phase_rad_safe)
                                    .dropna(subset=["phase_rad"])
                                    .sort_values("event_time_s")
                                )
                            else:
                                ev_phase_k = rec_ev_phase_k
                            if ev_phase_k.empty:
                                continue
                            ev_ts_k = ev_phase_k["event_time_s"].to_numpy(float)
                            ev_rads_k = ev_phase_k["phase_rad"].to_numpy(float)
                            ev_deg_k = np.degrees(ev_rads_k) % 360.0
                            bin_idx_k = np.clip((ev_deg_k / (360.0 / pe_nbins)).astype(int), 0, pe_nbins - 1)

                            sp_k = np.sort(np.asarray(sp_raw_k, dtype=float))
                            mk_k = mask_key_by_rec_unit.get((rid_pe, uk_ks))
                            obs_m_k = np.zeros(len(ev_ts_k), dtype=bool)
                            resp_m_k = np.zeros(len(ev_ts_k), dtype=bool)
                            lats_k: list[float] = []
                            for i_ev, t0_pe in enumerate(ev_ts_k):
                                spn_pe = clocks_by_rec[rid_pe].clean_spans(t0_pe + ew_s, t0_pe + ew_e, mask_key=mk_k)
                                vd_pe = total_interval_duration(spn_pe)
                                if not has_sufficient_valid_duration(vd_pe, ew_decl, pe_mvf):
                                    continue
                                obs_m_k[i_ev] = True
                                if sp_k.size and spn_pe:
                                    kept_pe = sp_k[mask_times_to_intervals(sp_k, spn_pe)]
                                    if kept_pe.size:
                                        resp_m_k[i_ev] = True
                                        lats_k.append(float((kept_pe[0] - t0_pe) * 1000.0))
                            n_obs_k = int(np.count_nonzero(obs_m_k))
                            bin_p_k = [
                                float(np.mean(resp_m_k[obs_m_k & (bin_idx_k == b_i)]))
                                for b_i in range(pe_nbins)
                                if np.any(obs_m_k & (bin_idx_k == b_i))
                            ]
                            mean_bp_k = float(np.mean(bin_p_k)) if bin_p_k else np.nan
                            mod_d_k = (
                                float((max(bin_p_k) - min(bin_p_k)) / mean_bp_k)
                                if (len(bin_p_k) >= 2 and np.isfinite(mean_bp_k) and mean_bp_k > 0.0)
                                else np.nan
                            )
                            resp_ph_k = ev_rads_k[obs_m_k & resp_m_k]
                            ph_ppc_k = pairwise_phase_consistency(resp_ph_k) if resp_ph_k.size >= 2 else np.nan
                            locked_pe_rows.append(
                                {
                                    "recording_id": rid_pe,
                                    "unit_key": uk_ks,
                                    "event_name": str(ev_nm_k),
                                    "phase_scope": scope_k,
                                    "n_events_with_phase": int(len(ev_ts_k)),
                                    "n_observable_events": n_obs_k,
                                    "evoked_response_probability": float(np.mean(resp_m_k[obs_m_k])) if n_obs_k > 0 else np.nan,
                                    "median_first_spike_latency_ms": float(np.median(lats_k)) if lats_k else np.nan,
                                    "phase_modulation_depth_prob": mod_d_k,
                                    "phase_ppc": ph_ppc_k,
                                }
                            )

                if {"unit_key", "recording_id"} <= cols:
                    use_ev_key = "event_name" in cols
                    if not use_ev_key and len({(r["recording_id"], r["unit_key"]) for r in locked_pe_rows}) != len(locked_pe_rows):
                        issues.append(
                            _issue(
                                "PHASE_EVOKED_GRID_MISMATCH",
                                tbl,
                                "Multi-event phase-evoked unit table lacks required 'event_name' column.",
                            )
                        )
                    exp_unit_map = (
                        {(r["recording_id"], r["unit_key"], r["event_name"]): r for r in locked_pe_rows}
                        if use_ev_key
                        else {(r["recording_id"], r["unit_key"]): r for r in locked_pe_rows}
                    )
                    obs_unit_keys = [
                        (
                            (str(r_pe.recording_id).strip(), str(r_pe.unit_key).strip(), str(getattr(r_pe, "event_name", "") or "").strip())
                            if use_ev_key
                            else (str(r_pe.recording_id).strip(), str(r_pe.unit_key).strip())
                        )
                        for r_pe in df.itertuples(index=False)
                    ]
                    if len(obs_unit_keys) != len(set(obs_unit_keys)):
                        issues.append(
                            _issue(
                                "PHASE_EVOKED_GRID_MISMATCH",
                                tbl,
                                "Duplicate (recording_id, unit_key, event_name) row(s) in unit phase-evoked summary.",
                            )
                        )
                    obs_unit_set = set(obs_unit_keys)
                    exp_unit_set = set(exp_unit_map.keys())
                    unexpected_u = sorted(obs_unit_set - exp_unit_set)
                    missing_u_pe = sorted(exp_unit_set - obs_unit_set)
                    if unexpected_u:
                        issues.append(
                            _issue(
                                "EVENT_ATTRIBUTION_MISMATCH",
                                tbl,
                                f"Unit phase-evoked table contains unknown (recording_id, unit_key, event_name) key(s) not in locked bundle: {unexpected_u[:5]}",
                            )
                        )
                    if missing_u_pe:
                        issues.append(
                            _issue(
                                "SILENT_UNITS_DROPPED",
                                tbl,
                                f"Unit phase-evoked table omitted {len(missing_u_pe)} expected (recording_id, unit_key, event_name) row(s): {missing_u_pe[:5]}",
                            )
                        )
                    obs_mismatch: list[str] = []
                    resp_mismatch: list[str] = []
                    scope_mismatch: list[str] = []
                    for r_pe, k_pe in zip(df.itertuples(index=False), obs_unit_keys):
                        rid_pe = str(r_pe.recording_id).strip()
                        uk_pe = str(r_pe.unit_key).strip()
                        exp_rec = exp_unit_map.get(k_pe)
                        if exp_rec is None:
                            continue
                        if "phase_scope" in cols:
                            rep_sc = str(getattr(r_pe, "phase_scope", "") or "").strip()
                            if rep_sc != exp_rec["phase_scope"] and len(scope_mismatch) < 5:
                                scope_mismatch.append(f"{rid_pe}/{uk_pe}: phase_scope={rep_sc!r} != locked {exp_rec['phase_scope']!r}")
                        if "n_events_with_phase" in cols:
                            rep_nep = int(getattr(r_pe, "n_events_with_phase"))
                            if rep_nep != exp_rec["n_events_with_phase"]:
                                obs_mismatch.append(
                                    f"{rid_pe}/{uk_pe}: n_events_with_phase={rep_nep} != locked {exp_rec['n_events_with_phase']}"
                                )
                        if "n_observable_events" in cols:
                            rep_n_obs = int(getattr(r_pe, "n_observable_events"))
                            if rep_n_obs != exp_rec["n_observable_events"]:
                                obs_mismatch.append(
                                    f"{rid_pe}/{uk_pe}: n_observable_events={rep_n_obs} != locked {exp_rec['n_observable_events']}"
                                )
                        rep_prob = float(pd.to_numeric(pd.Series([getattr(r_pe, "evoked_response_probability")]), errors="coerce").iloc[0])
                        exp_prob = float(exp_rec["evoked_response_probability"])
                        if np.isfinite(rep_prob) != np.isfinite(exp_prob) or (
                            np.isfinite(exp_prob) and not np.isclose(rep_prob, exp_prob, rtol=1e-4, atol=1e-5)
                        ):
                            resp_mismatch.append(
                                f"{rid_pe}/{uk_pe}: evoked_response_probability={rep_prob:.6f} != locked {exp_prob:.6f}"
                            )
                        if "median_first_spike_latency_ms" in cols:
                            rep_lat = float(pd.to_numeric(pd.Series([getattr(r_pe, "median_first_spike_latency_ms")]), errors="coerce").iloc[0])
                            exp_lat = float(exp_rec["median_first_spike_latency_ms"])
                            if np.isfinite(rep_lat) != np.isfinite(exp_lat) or (
                                np.isfinite(exp_lat) and not np.isclose(rep_lat, exp_lat, rtol=1e-4, atol=1e-3)
                            ):
                                resp_mismatch.append(
                                    f"{rid_pe}/{uk_pe}: median_first_spike_latency_ms={rep_lat} != locked {exp_lat}"
                                )
                        if "phase_modulation_depth_prob" in cols:
                            rep_md = float(pd.to_numeric(pd.Series([getattr(r_pe, "phase_modulation_depth_prob")]), errors="coerce").iloc[0])
                            exp_md = float(exp_rec["phase_modulation_depth_prob"])
                            if np.isfinite(rep_md) != np.isfinite(exp_md) or (
                                np.isfinite(exp_md) and not np.isclose(rep_md, exp_md, rtol=1e-4, atol=1e-4)
                            ):
                                resp_mismatch.append(
                                    f"{rid_pe}/{uk_pe}: phase_modulation_depth_prob={rep_md} != locked {exp_md}"
                                )
                        if len(obs_mismatch) >= 5 and len(resp_mismatch) >= 5:
                            break
                    if scope_mismatch:
                        issues.append(
                            _issue(
                                "EVENT_ATTRIBUTION_MISMATCH",
                                tbl,
                                "Phase-evoked scope labels disagree with locked events: " + "; ".join(scope_mismatch),
                            )
                        )
                    if obs_mismatch:
                        issues.append(
                            _issue(
                                "PHASE_EVOKED_OBSERVABILITY_MISMATCH",
                                tbl,
                                "Phase-evoked observable trial counts disagree with locked bundle: " + "; ".join(obs_mismatch[:5]),
                            )
                        )
                    if resp_mismatch:
                        issues.append(
                            _issue(
                                "PHASE_EVOKED_RESPONSE_MISMATCH",
                                tbl,
                                "Phase-evoked response metrics disagree with locked spike trains & response window: "
                                + "; ".join(resp_mismatch[:5]),
                            )
                        )
                elif {"inference_unit_id", "group", "analysis_label"} <= cols and not inf_present and not is_sub_animal_tbl:
                    if locked_pe_rows:
                        locked_pe_df = pd.DataFrame(locked_pe_rows)
                        exp_anim_pe = SubjectInferenceEngine(
                            bundle.recordings,
                            experimental_design=bundle.experimental_design,
                        ).aggregate_to_inference_units(locked_pe_df, label_column="phase_scope")
                        exp_anim_map = {
                            (str(r.inference_unit_id).strip(), str(r.group).strip(), str(r.analysis_label).strip()): r
                            for r in exp_anim_pe.itertuples(index=False)
                        }
                    else:
                        exp_anim_map = {}
                    obs_anim_keys = [
                        (
                            str(r_ap.inference_unit_id).strip(),
                            str(r_ap.group).strip(),
                            str(r_ap.analysis_label).strip(),
                        )
                        for r_ap in df.itertuples(index=False)
                    ]
                    if len(obs_anim_keys) != len(set(obs_anim_keys)):
                        issues.append(
                            _issue(
                                "DUPLICATE_INFERENCE_ROWS",
                                tbl,
                                "Duplicate (inference_unit_id, group, analysis_label) row(s) in animal phase-evoked summary.",
                            )
                        )
                    obs_anim_set = set(obs_anim_keys)
                    exp_anim_set = set(exp_anim_map.keys())
                    unexpected_ap = sorted(obs_anim_set - exp_anim_set)
                    missing_ap = sorted(exp_anim_set - obs_anim_set)
                    if unexpected_ap:
                        issues.append(
                            _issue(
                                "EVENT_ATTRIBUTION_MISMATCH",
                                tbl,
                                f"Animal phase-evoked table contains unknown (animal_id, group, analysis_label) key(s): {unexpected_ap[:5]}",
                            )
                        )
                    if missing_ap:
                        issues.append(
                            _issue(
                                "INCOMPLETE_ANIMAL_LABEL_GRID",
                                tbl,
                                f"Animal phase-evoked table omitted {len(missing_ap)} expected (animal_id, group, analysis_label) row(s): {missing_ap[:5]}",
                            )
                        )
                    anim_resp_errs: list[str] = []
                    for r_ap, k_ap in zip(df.itertuples(index=False), obs_anim_keys):
                        exp_ap = exp_anim_map.get(k_ap)
                        if exp_ap is None:
                            continue
                        rep_ap_p = float(pd.to_numeric(pd.Series([getattr(r_ap, "evoked_response_probability")]), errors="coerce").iloc[0])
                        exp_ap_p = float(getattr(exp_ap, "evoked_response_probability"))
                        if np.isfinite(rep_ap_p) != np.isfinite(exp_ap_p) or (
                            np.isfinite(exp_ap_p) and not np.isclose(rep_ap_p, exp_ap_p, rtol=1e-4, atol=1e-5)
                        ):
                            anim_resp_errs.append(
                                f"{k_ap}: evoked_response_probability={rep_ap_p:.6f} != locked {exp_ap_p:.6f}"
                            )
                        if "median_first_spike_latency_ms" in cols and hasattr(exp_ap, "median_first_spike_latency_ms"):
                            rep_ap_l = float(pd.to_numeric(pd.Series([getattr(r_ap, "median_first_spike_latency_ms")]), errors="coerce").iloc[0])
                            exp_ap_l = float(getattr(exp_ap, "median_first_spike_latency_ms"))
                            if np.isfinite(rep_ap_l) != np.isfinite(exp_ap_l) or (
                                np.isfinite(exp_ap_l) and not np.isclose(rep_ap_l, exp_ap_l, rtol=1e-4, atol=1e-3)
                            ):
                                anim_resp_errs.append(
                                    f"{k_ap}: median_first_spike_latency_ms={rep_ap_l} != locked {exp_ap_l}"
                                )
                        if "phase_modulation_depth_prob" in cols and hasattr(exp_ap, "phase_modulation_depth_prob"):
                            rep_ap_m = float(pd.to_numeric(pd.Series([getattr(r_ap, "phase_modulation_depth_prob")]), errors="coerce").iloc[0])
                            exp_ap_m = float(getattr(exp_ap, "phase_modulation_depth_prob"))
                            if np.isfinite(rep_ap_m) != np.isfinite(exp_ap_m) or (
                                np.isfinite(exp_ap_m) and not np.isclose(rep_ap_m, exp_ap_m, rtol=1e-4, atol=1e-4)
                            ):
                                anim_resp_errs.append(
                                    f"{k_ap}: phase_modulation_depth_prob={rep_ap_m} != locked {exp_ap_m}"
                                )
                        for cnt_col in ("n_events_with_phase", "n_observable_events"):
                            if cnt_col in cols and hasattr(exp_ap, cnt_col):
                                rep_ap_c = float(pd.to_numeric(pd.Series([getattr(r_ap, cnt_col)]), errors="coerce").iloc[0])
                                exp_ap_c = float(getattr(exp_ap, cnt_col))
                                if np.isfinite(rep_ap_c) != np.isfinite(exp_ap_c) or (
                                    np.isfinite(exp_ap_c) and not np.isclose(rep_ap_c, exp_ap_c, rtol=1e-4, atol=1e-5)
                                ):
                                    anim_resp_errs.append(f"{k_ap}: {cnt_col}={rep_ap_c} != locked {exp_ap_c}")
                        if len(anim_resp_errs) >= 5:
                            break
                    if anim_resp_errs:
                        issues.append(
                            _issue(
                                "PHASE_EVOKED_RESPONSE_MISMATCH",
                                tbl,
                                "Animal-level phase-evoked metrics disagree with locked spike trains: " + "; ".join(anim_resp_errs),
                            )
                        )

        # 4a-iii. Derived-rate checks: unit/trial rows enforce direct single-entity arithmetic;
        #         animal-aggregated rows (`inference_unit_id`) recompute strictly via 2-stage
        #         `SubjectInferenceEngine.aggregate_to_inference_units` on the unit source table
        #         (because non-linear `modulation_index = (r - b)/(r + b)` does NOT commute with averaging!).
        if {"baseline_rate_hz", "response_rate_hz", "delta_rate_hz"} <= cols and not df.empty:
            if "inference_unit_id" not in cols:
                b_arr = pd.to_numeric(df["baseline_rate_hz"], errors="coerce").to_numpy(float)
                r_arr = pd.to_numeric(df["response_rate_hz"], errors="coerce").to_numpy(float)
                d_arr = pd.to_numeric(df["delta_rate_hz"], errors="coerce").to_numpy(float)
                if "included_for_paired_response" in cols:
                    inc_arr = df["included_for_paired_response"].fillna(False).astype(bool).to_numpy()
                else:
                    inc_arr = np.isfinite(b_arr) & np.isfinite(r_arr)
                both_fin = inc_arr & np.isfinite(b_arr) & np.isfinite(r_arr)
                bad_delta = False
                if np.any(both_fin):
                    if not np.all(np.isfinite(d_arr[both_fin])) or not np.allclose(
                        d_arr[both_fin], r_arr[both_fin] - b_arr[both_fin], rtol=1e-4, atol=1e-5
                    ):
                        bad_delta = True
                if np.any((~both_fin) & np.isfinite(d_arr)):
                    bad_delta = True
                if bad_delta:
                    issues.append(
                        _issue(
                            "RATE_ARITHMETIC_MISMATCH",
                            tbl,
                            "delta_rate_hz disagrees with response_rate_hz - baseline_rate_hz (or has finite value on excluded/unobserved row).",
                        )
                    )
                if "modulation_index" in cols and np.any(both_fin):
                    mi_arr = pd.to_numeric(df["modulation_index"], errors="coerce").to_numpy(float)
                    denom = r_arr[both_fin] + b_arr[both_fin]
                    exp_mi = np.where(denom > 0.0, (r_arr[both_fin] - b_arr[both_fin]) / np.where(denom > 0.0, denom, 1.0), 0.0)
                    if not np.all(np.isfinite(mi_arr[both_fin])) or not np.allclose(mi_arr[both_fin], exp_mi, rtol=1e-4, atol=1e-5):
                        issues.append(
                            _issue(
                                "RATE_ARITHMETIC_MISMATCH",
                                tbl,
                                "modulation_index disagrees with (response_rate_hz - baseline_rate_hz) / (response_rate_hz + baseline_rate_hz).",
                            )
                        )
            elif not is_sub_animal_tbl:
                if "modulation_index" in cols:
                    mi_anim = pd.to_numeric(df["modulation_index"], errors="coerce").dropna().to_numpy(float)
                    if mi_anim.size and (np.any(mi_anim < -1.0 - 1e-6) or np.any(mi_anim > 1.0 + 1e-6)):
                        issues.append(
                            _issue("RATE_ARITHMETIC_MISMATCH", tbl, "Animal modulation_index falls outside [-1, 1].")
                        )
                exp_anim_ev: pd.DataFrame | None = None
                if (
                    unit_trials_ref_df is not None
                    and not unit_trials_ref_df.empty
                    and {"recording_id", "trial_label"} <= set(unit_trials_ref_df.columns)
                ):
                    try:
                        exp_anim_ev = SubjectInferenceEngine(
                            bundle.recordings,
                            experimental_design=bundle.experimental_design,
                        ).aggregate_to_inference_units(unit_trials_ref_df, label_column="trial_label")
                    except Exception:
                        exp_anim_ev = None
                elif (
                    unit_ev_sum_ref_df is not None
                    and not unit_ev_sum_ref_df.empty
                    and {"recording_id", "event_name"} <= set(unit_ev_sum_ref_df.columns)
                ):
                    try:
                        exp_anim_ev = SubjectInferenceEngine(
                            bundle.recordings,
                            experimental_design=bundle.experimental_design,
                        ).aggregate_to_inference_units(unit_ev_sum_ref_df, label_column="event_name")
                    except Exception:
                        exp_anim_ev = None
                if exp_anim_ev is not None and {"inference_unit_id", "group", "analysis_label"} <= cols:
                    exp_ev_map = {
                        (str(r.inference_unit_id).strip(), str(r.group).strip(), str(r.analysis_label).strip()): r
                        for r in exp_anim_ev.itertuples(index=False)
                    }
                    agg_errs: list[str] = []
                    check_ev_cols = [
                        c
                        for c in ("baseline_rate_hz", "response_rate_hz", "delta_rate_hz", "modulation_index")
                        if c in cols and c in exp_anim_ev.columns
                    ]
                    for r_ae in df.itertuples(index=False):
                        k_ae = (
                            str(r_ae.inference_unit_id).strip(),
                            str(r_ae.group).strip(),
                            str(r_ae.analysis_label).strip(),
                        )
                        exp_row_ae = exp_ev_map.get(k_ae)
                        if exp_row_ae is None:
                            continue
                        for c_chk in check_ev_cols:
                            rep_v = float(pd.to_numeric(pd.Series([getattr(r_ae, c_chk)]), errors="coerce").iloc[0])
                            exp_v = float(pd.to_numeric(pd.Series([getattr(exp_row_ae, c_chk)]), errors="coerce").iloc[0])
                            if np.isfinite(rep_v) != np.isfinite(exp_v) or (
                                np.isfinite(exp_v) and not np.isclose(rep_v, exp_v, rtol=1e-4, atol=1e-5)
                            ):
                                agg_errs.append(f"{k_ae}.{c_chk}={rep_v:.6f} != aggregated unit value {exp_v:.6f}")
                                if len(agg_errs) >= 5:
                                    break
                        if len(agg_errs) >= 5:
                            break
                    if agg_errs:
                        issues.append(
                            _issue(
                                "RATE_ARITHMETIC_MISMATCH",
                                tbl,
                                "Animal-level event metrics disagree with 2-stage aggregation of unit results: "
                                + "; ".join(agg_errs),
                            )
                        )
                else:
                    b_arr = pd.to_numeric(df["baseline_rate_hz"], errors="coerce").to_numpy(float)
                    r_arr = pd.to_numeric(df["response_rate_hz"], errors="coerce").to_numpy(float)
                    d_arr = pd.to_numeric(df["delta_rate_hz"], errors="coerce").to_numpy(float)
                    both_fin = np.isfinite(b_arr) & np.isfinite(r_arr)
                    if (
                        np.any(both_fin)
                        and (not np.all(np.isfinite(d_arr[both_fin])) or not np.allclose(d_arr[both_fin], r_arr[both_fin] - b_arr[both_fin], rtol=1e-4, atol=1e-5))
                    ) or np.any((~both_fin) & np.isfinite(d_arr)):
                        issues.append(
                            _issue("RATE_ARITHMETIC_MISMATCH", tbl, "Animal delta_rate_hz disagrees with response_rate_hz - baseline_rate_hz.")
                        )

        if {"baseline_mean_rate_hz", "steady_state_rate_hz", "steady_state_delta_hz"} <= cols and not df.empty:
            if len(bundle_phases_set) < 2:
                issues.append(
                    _issue(
                        "INVALID_SELF_CONTRAST",
                        tbl,
                        f"Kinetics table {tbl.name!r} requires at least two distinct phases (baseline vs treatment), "
                        f"but locked bundle.epochs contains only {sorted(bundle_phases_set)}.",
                    )
                )
            for sc_col in ("kinetics_scope", "analysis_label"):
                if sc_col in cols:
                    bad_sc = []
                    for sc_v in df[sc_col].dropna().astype(str).str.strip().tolist():
                        for sep_sc in ("_vs_", "_to_"):
                            if sep_sc in sc_v:
                                p_lhs, p_rhs = sc_v.split(sep_sc, 1)
                                if p_lhs.strip() and p_lhs.strip() == p_rhs.strip():
                                    bad_sc.append(sc_v)
                    if bad_sc:
                        issues.append(
                            _issue(
                                "INVALID_SELF_CONTRAST",
                                tbl,
                                f"Kinetics table {tbl.name!r} compares a phase against itself in {sc_col!r}: {sorted(set(bad_sc))}.",
                            )
                        )
            if "inference_unit_id" not in cols:
                bm = pd.to_numeric(df["baseline_mean_rate_hz"], errors="coerce").to_numpy(float)
                ss = pd.to_numeric(df["steady_state_rate_hz"], errors="coerce").to_numpy(float)
                sd = pd.to_numeric(df["steady_state_delta_hz"], errors="coerce").to_numpy(float)
                fin_k = np.isfinite(bm) & np.isfinite(ss)
                if (np.any(fin_k) and (not np.all(np.isfinite(sd[fin_k])) or not np.allclose(sd[fin_k], ss[fin_k] - bm[fin_k], rtol=1e-4, atol=1e-5))) or np.any((~fin_k) & np.isfinite(sd)):
                    issues.append(
                        _issue("RATE_ARITHMETIC_MISMATCH", tbl, "steady_state_delta_hz disagrees with steady_state_rate_hz - baseline_mean_rate_hz.")
                    )
            elif (
                not is_sub_animal_tbl
                and unit_kin_ref_df is not None
                and not unit_kin_ref_df.empty
                and {"recording_id", "kinetics_scope"} <= set(unit_kin_ref_df.columns)
                and {"inference_unit_id", "group", "analysis_label"} <= cols
            ):
                exp_anim_kin = SubjectInferenceEngine(
                    bundle.recordings,
                    experimental_design=bundle.experimental_design,
                ).aggregate_to_inference_units(unit_kin_ref_df, label_column="kinetics_scope")
                exp_kin_map = {
                    (str(r.inference_unit_id).strip(), str(r.group).strip(), str(r.analysis_label).strip()): r
                    for r in exp_anim_kin.itertuples(index=False)
                }
                kin_errs: list[str] = []
                for r_ak in df.itertuples(index=False):
                    k_ak = (
                        str(r_ak.inference_unit_id).strip(),
                        str(r_ak.group).strip(),
                        str(r_ak.analysis_label).strip(),
                    )
                    exp_rk = exp_kin_map.get(k_ak)
                    if exp_rk is None:
                        continue
                    for ck in ("baseline_mean_rate_hz", "steady_state_rate_hz", "steady_state_delta_hz", "t50_onset_s", "plateau_iqr_hz"):
                        if ck in cols and hasattr(exp_rk, ck):
                            rv_k = float(pd.to_numeric(pd.Series([getattr(r_ak, ck)]), errors="coerce").iloc[0])
                            ev_k = float(pd.to_numeric(pd.Series([getattr(exp_rk, ck)]), errors="coerce").iloc[0])
                            if np.isfinite(rv_k) != np.isfinite(ev_k) or (
                                np.isfinite(ev_k) and not np.isclose(rv_k, ev_k, rtol=1e-4, atol=1e-5)
                            ):
                                kin_errs.append(f"{k_ak}.{ck}={rv_k:.6f} != aggregated unit value {ev_k:.6f}")
                                break
                    if len(kin_errs) >= 5:
                        break
                if kin_errs:
                    issues.append(
                        _issue("RATE_ARITHMETIC_MISMATCH", tbl, "Animal kinetics disagree with 2-stage aggregation of unit kinetics: " + "; ".join(kin_errs))
                    )

        # 4b. Region mapping fidelity per (recording_id, stream_domain, channel_id) — ALWAYS enforced
        # even when bundle.regions is empty (every unmapped channel must remain 'unmapped', never fabricated e.g. 'CA1'!).
        if {"recording_id", "channel_id", "region"} <= cols and not df.empty:
            mismatches = []
            for r_id, c_id, reg_obs in zip(
                df["recording_id"].astype(str).str.strip(),
                df["channel_id"].astype(str).str.strip(),
                df["region"].astype(str).str.strip(),
            ):
                if "|" in c_id:
                    continue  # pair key
                use_wbc_fb = bundle.lfp_source_domain(r_id) == "WBC"
                pr_map, gl_map = lfp_wbc_reg if use_wbc_fb else lfp_strict_reg
                exp_reg = pr_map.get((r_id, c_id), gl_map.get(c_id, "unmapped"))
                if reg_obs != exp_reg:
                    mismatches.append(f"({r_id},{c_id}): got {reg_obs!r}, expected {exp_reg!r}")
                    if len(mismatches) >= 5:
                        break
            if mismatches:
                issues.append(
                    _issue(
                        "REGION_MAPPING_MISMATCH",
                        tbl,
                        "Region labels disagree with locked bundle.regions: " + "; ".join(mismatches),
                    )
                )

        if (
            {"recording_id", "channel_i", "channel_j"} <= cols
            and bool({"region_i", "region_j", "region_pair", "pair_scope"} & cols)
            and not df.empty
        ):
            pair_reg_errs: list[str] = []
            for r_pr in df.itertuples(index=False):
                rid_p = str(r_pr.recording_id).strip()
                ci_p = str(r_pr.channel_i).strip()
                cj_p = str(r_pr.channel_j).strip()
                exp_ri = _resolve_locked_lfp_region(rid_p, ci_p)
                exp_rj = _resolve_locked_lfp_region(rid_p, cj_p)
                exp_rp = "|".join(sorted((exp_ri, exp_rj)))
                exp_ps = (
                    "unmapped"
                    if (exp_ri == "unmapped" or exp_rj == "unmapped")
                    else ("within_region" if exp_ri == exp_rj else "between_region")
                )
                for col_p, exp_v in (
                    ("region_i", exp_ri),
                    ("region_j", exp_rj),
                    ("region_pair", exp_rp),
                    ("pair_scope", exp_ps),
                ):
                    if col_p in cols:
                        obs_v = str(getattr(r_pr, col_p, "") or "").strip()
                        if obs_v != exp_v:
                            pair_reg_errs.append(f"({rid_p},{ci_p},{cj_p}).{col_p}={obs_v!r} != {exp_v!r}")
                            break
                if len(pair_reg_errs) >= 5:
                    break
            if pair_reg_errs:
                issues.append(
                    _issue(
                        "REGION_MAPPING_MISMATCH",
                        tbl,
                        "Pairwise region metadata disagrees with locked bundle.regions: " + "; ".join(pair_reg_errs),
                    )
                )

        # 4c. Animal-level summary checks (enforcing non-empty expected tables & complete animal_id x group x label grids!)
        if {"inference_unit_id", "analysis_label"} <= cols and not is_sub_animal_tbl and not inf_present:
            stem_low = tbl.stem.lower()
            is_event_scoped_animal_tbl = (
                "trial" in stem_low
                or "adaptation" in stem_low
                or "event" in stem_low
                or (
                    is_repeated_trial_context
                    and "lfp" not in stem_low
                    and "phase" not in stem_low
                    and "sliding" not in stem_low
                )
            )
            if "phase_evoked" in stem_low:
                target_ag = expected_pe_animal_groups
            elif is_event_scoped_animal_tbl:
                target_ag = expected_sua_event_animal_groups
            elif "coupling" in stem_low:
                target_ag = expected_cpl_animal_groups
            elif "aperiodic" in stem_low:
                target_ag = expected_ap_animal_groups
            elif "lfp" in stem_low:
                target_ag = expected_lfp_bp_animal_groups
            elif "sliding" in stem_low or "kinetics" in stem_low:
                target_ag = expected_sua_sliding_animal_groups
            elif "phase" in stem_low:
                target_ag = expected_sua_sliding_animal_groups or expected_sua_epoch_animal_groups
            else:
                target_ag = expected_sua_animal_groups

            if "group" not in cols:
                issues.append(_issue("MISSING_GROUP_COLUMN", tbl, "Animal-level summary table lacks required 'group' column."))
            key_cols = ["inference_unit_id", "analysis_label"] + ([c for c in ("group",) if c in cols])
            if not df.empty:
                norm_key_df = pd.DataFrame(
                    {c: df[c].fillna("").astype(str).str.strip() for c in key_cols},
                    index=df.index,
                )
                if norm_key_df.duplicated().any():
                    issues.append(_issue("DUPLICATE_INFERENCE_ROWS", tbl, f"Duplicate rows for biological replicate key {key_cols}."))
            obs_animals = set(df["inference_unit_id"].astype(str).str.strip()) if not df.empty else set()
            obs_labels = set(df["analysis_label"].astype(str).str.strip()) if not df.empty else set()

            is_trial_tbl = bool(
                expected_animal_group_trial_triples is not None
                and (
                    "trial" in stem_low
                    or (obs_labels and all(re.match(r"^trial_\d+$", l) for l in obs_labels))
                )
            )
            is_epoch_tbl = bool(
                not is_trial_tbl
                and expected_animal_group_epoch_triples is not None
                and (
                    "phase_summary" in stem_low
                    or (expected_labels and obs_labels and obs_labels <= expected_labels)
                )
            )

            if is_trial_tbl and expected_animal_group_trial_triples is not None:
                exp_triples = expected_animal_group_trial_triples
                exp_ag_for_tbl = {(a, g) for a, g, _ in exp_triples}
                exp_labels_for_tbl = {l for _, _, l in exp_triples}
            elif is_epoch_tbl and expected_animal_group_epoch_triples is not None:
                exp_triples = expected_animal_group_epoch_triples
                exp_ag_for_tbl = {(a, g) for a, g, _ in exp_triples}
                exp_labels_for_tbl = {l for _, _, l in exp_triples}
            else:
                exp_ag_for_tbl = target_ag
                exp_labels_for_tbl = expected_labels or set()
                exp_triples = (
                    {(a, g, l) for (a, g) in target_ag for l in exp_labels_for_tbl}
                    if (expected_labels and (not obs_labels or obs_labels <= expected_labels) and len(expected_labels) >= 2 and target_ag and "sliding_timecourse" not in stem_low and "slopes" not in stem_low and "kinetics" not in stem_low)
                    else set()
                )

            if df.empty and (exp_ag_for_tbl or exp_triples):
                issues.append(
                    _issue(
                        "EMPTY_REQUIRED_OUTPUT_TABLE",
                        tbl,
                        f"Animal-level table {tbl.name!r} has 0 rows even though locked protocol expects {len(exp_ag_for_tbl)} (animal_id, group) replicate(s).",
                    )
                )

            exp_animals_for_tbl = {a for a, _ in exp_ag_for_tbl}
            missing_animals = sorted(exp_animals_for_tbl - obs_animals)
            if missing_animals:
                issues.append(_issue("MISSING_PROTOCOL_ANIMALS", tbl, f"Dropped biological replicate(s): {missing_animals}"))

            if "group" in cols and not df.empty:
                obs_ag_all = set(zip(df["inference_unit_id"].astype(str).str.strip(), df["group"].astype(str).str.strip()))
                unexpected_ag = sorted(obs_ag_all - expected_all_animal_groups)
                if unexpected_ag:
                    issues.append(
                        _issue(
                            "UNEXPECTED_ANIMAL_GROUP_ASSIGNMENT",
                            tbl,
                            f"Animal summary table contains (animal_id, group) pair(s) absent from locked "
                            f"bundle.recordings: {unexpected_ag[:6]}.",
                        )
                    )
                if bundle.experimental_design == "independent":
                    g_per_a_chk = df.groupby(df["inference_unit_id"].astype(str).str.strip())["group"].nunique()
                    overlap_a_chk = sorted(g_per_a_chk[g_per_a_chk > 1].index.tolist())
                    if overlap_a_chk:
                        issues.append(
                            _issue(
                                "INDEPENDENT_DESIGN_ANIMAL_OVERLAP",
                                tbl,
                                f"Independent design violation: animal(s) {overlap_a_chk[:6]} appear in multiple groups.",
                            )
                        )

            if "group" in cols and exp_ag_for_tbl:
                obs_ag = (
                    set(zip(df["inference_unit_id"].astype(str).str.strip(), df["group"].astype(str).str.strip()))
                    if not df.empty
                    else set()
                )
                missing_ag = sorted(exp_ag_for_tbl - obs_ag)
                if missing_ag:
                    issues.append(
                        _issue(
                            "MISSING_PROTOCOL_ANIMAL_GROUPS",
                            tbl,
                            f"Missing {len(missing_ag)} expected (animal_id, group) replicate-condition pair(s) "
                            f"(e.g. {missing_ag[:6]}).",
                        )
                    )

            if exp_labels_for_tbl and obs_labels <= exp_labels_for_tbl and obs_labels != exp_labels_for_tbl:
                issues.append(_issue("MISSING_ANALYSIS_LABELS", tbl, f"Missing expected label(s): {sorted(exp_labels_for_tbl - obs_labels)}"))

            if exp_triples and "group" in cols:
                obs_triples = (
                    set(
                        zip(
                            df["inference_unit_id"].astype(str).str.strip(),
                            df["group"].astype(str).str.strip(),
                            df["analysis_label"].astype(str).str.strip(),
                        )
                    )
                    if not df.empty
                    else set()
                )
                missing_triples = sorted(exp_triples - obs_triples)
                if missing_triples:
                    issues.append(
                        _issue(
                            "INCOMPLETE_ANIMAL_LABEL_GRID",
                            tbl,
                            f"Missing {len(missing_triples)} expected (animal_id, group, label) cell(s) (e.g. {missing_triples[:6]}).",
                        )
                    )
            elif (
                not df.empty
                and "group" in cols
                and (len(obs_labels) >= 2 or "cluster_fraction" in cols)
                and not ({"aperiodic_exponent", "aperiodic_offset", "r_squared"} & cols)
            ):
                # Universal multi-label / composition grid completeness even when expected_analysis_labels is omitted!
                obs_ag_pairs = sorted(
                    set(zip(df["inference_unit_id"].astype(str).str.strip(), df["group"].astype(str).str.strip()))
                )
                obs_triples_u = set(
                    zip(
                        df["inference_unit_id"].astype(str).str.strip(),
                        df["group"].astype(str).str.strip(),
                        df["analysis_label"].astype(str).str.strip(),
                    )
                )
                exp_univ_triples = {(a_u, g_u, l_u) for a_u, g_u in obs_ag_pairs for l_u in obs_labels}
                miss_univ = sorted(exp_univ_triples - obs_triples_u)
                if miss_univ:
                    issues.append(
                        _issue(
                            "INCOMPLETE_ANIMAL_LABEL_GRID",
                            tbl,
                            f"Multi-label animal summary table omitted {len(miss_univ)} (animal_id, group, label) cell(s) "
                            f"(e.g. {miss_univ[:6]}); preserve complete grids (including 0% / NaN cells).",
                        )
                    )

        # 4c-ii. Per-animal aperiodic 1/f fit-range & value fidelity strictly against locked bundle.lfp_aperiodic
        # Applies to ANY aperiodic metric column (exponent, standalone offset, or r_squared)!
        if (
            recomputed_anim_ap is not None
            and bool(_ap_metric_cols & cols)
            and {"inference_unit_id", "group", "analysis_label"} <= cols
            and not inf_present
            and not is_sub_animal_tbl
            and not df.empty
        ):
            use_reg_ap = (
                recomputed_anim_ap_region is not None
                and (
                    tbl.stem == "animal_lfp_aperiodic_by_region"
                    or any("__" in str(x) for x in df["analysis_label"].dropna().tolist())
                )
            )
            ref_anim_ap = recomputed_anim_ap_region if use_reg_ap else recomputed_anim_ap
            exp_ap_map = {
                (str(r.inference_unit_id).strip(), str(r.group).strip(), str(r.analysis_label).strip()): r
                for r in ref_anim_ap.itertuples(index=False)
            }
            obs_ap_keys = [
                (str(r.inference_unit_id).strip(), str(r.group).strip(), str(r.analysis_label).strip())
                for r in df.itertuples(index=False)
            ]
            ap_errs: list[str] = []
            miss_ap_k = sorted(set(exp_ap_map) - set(obs_ap_keys))
            extra_ap_k = sorted(set(obs_ap_keys) - set(exp_ap_map))
            if miss_ap_k:
                ap_errs.append(f"missing expected (animal, group, fit_range) row(s): {miss_ap_k[:5]}")
            if extra_ap_k:
                ap_errs.append(f"mismatched/forged (animal, group, fit_range) row(s): {extra_ap_k[:5]}")
            for r_ap_v, k_ap_v in zip(df.itertuples(index=False), obs_ap_keys):
                exp_r_ap = exp_ap_map.get(k_ap_v)
                if exp_r_ap is None:
                    continue
                for c_ap in ("aperiodic_exponent", "aperiodic_offset", "r_squared", "fit_lo_hz", "fit_hi_hz"):
                    if c_ap not in cols or not hasattr(exp_r_ap, c_ap):
                        continue
                    rv_ap = float(pd.to_numeric(pd.Series([getattr(r_ap_v, c_ap)]), errors="coerce").iloc[0])
                    ev_ap = float(pd.to_numeric(pd.Series([getattr(exp_r_ap, c_ap)]), errors="coerce").iloc[0])
                    if np.isfinite(rv_ap) != np.isfinite(ev_ap) or (
                        np.isfinite(ev_ap) and not np.isclose(rv_ap, ev_ap, rtol=1e-4, atol=1e-5)
                    ):
                        ap_errs.append(f"{k_ap_v}.{c_ap}={rv_ap:.6g} != locked {ev_ap:.6g}")
                if len(ap_errs) >= 5:
                    break
            if ap_errs:
                issues.append(
                    _issue(
                        "APERIODIC_FIT_RANGE_MISMATCH",
                        tbl,
                        "Animal aperiodic 1/f table disagrees with per-animal locked fit ranges/values: "
                        + "; ".join(ap_errs[:5]),
                    )
                )

        # 4c-iii. Per-animal LFP band power label & value fidelity strictly against locked bundle.lfp_band_power
        if (
            recomputed_anim_lfp_bp is not None
            and bool(_bp_metric_cols & cols)
            and {"inference_unit_id", "group", "analysis_label"} <= cols
            and not inf_present
            and not is_sub_animal_tbl
            and not df.empty
        ):
            obs_bp_labs = {str(x).strip() for x in df["analysis_label"].dropna().tolist() if str(x).strip()}
            ref_bp_df = recomputed_anim_lfp_bp
            if (
                recomputed_anim_epoch_lfp_bp is not None
                and not recomputed_anim_epoch_lfp_bp.empty
                and (
                    "epoch" in tbl.stem.lower()
                    or (
                        obs_bp_labs
                        and obs_bp_labs <= {str(x).strip() for x in recomputed_anim_epoch_lfp_bp["analysis_label"].dropna().tolist()}
                    )
                )
            ):
                ref_bp_df = recomputed_anim_epoch_lfp_bp
            elif (
                recomputed_anim_lfp_bp_band is not None
                and not recomputed_anim_lfp_bp_band.empty
                and obs_bp_labs
                and obs_bp_labs <= {str(x).strip() for x in recomputed_anim_lfp_bp_band["analysis_label"].dropna().tolist()}
            ):
                ref_bp_df = recomputed_anim_lfp_bp_band
            exp_bp_map = {
                (str(r.inference_unit_id).strip(), str(r.group).strip(), str(r.analysis_label).strip()): r
                for r in ref_bp_df.itertuples(index=False)
            }
            obs_bp_keys = [
                (str(r.inference_unit_id).strip(), str(r.group).strip(), str(r.analysis_label).strip())
                for r in df.itertuples(index=False)
            ]
            bp_errs: list[str] = []
            miss_bp_k = sorted(set(exp_bp_map) - set(obs_bp_keys))
            extra_bp_k = sorted(set(obs_bp_keys) - set(exp_bp_map))
            if miss_bp_k:
                bp_errs.append(f"missing expected (animal, group, band) row(s): {miss_bp_k[:5]}")
            if extra_bp_k:
                bp_errs.append(f"unexpected/mismatched (animal, group, band) row(s): {extra_bp_k[:5]}")
            for r_bp_v, k_bp_v in zip(df.itertuples(index=False), obs_bp_keys):
                exp_r_bp = exp_bp_map.get(k_bp_v)
                if exp_r_bp is None:
                    continue
                for c_bp in ("band_power_fraction", "covered_band_power_fraction", "band_power", "total_power_1_100", "band_lo_hz", "band_hi_hz", "lo_hz", "hi_hz", "nyquist_hz"):
                    if c_bp not in cols or not hasattr(exp_r_bp, c_bp):
                        continue
                    rv_bp = float(pd.to_numeric(pd.Series([getattr(r_bp_v, c_bp)]), errors="coerce").iloc[0])
                    ev_bp = float(pd.to_numeric(pd.Series([getattr(exp_r_bp, c_bp)]), errors="coerce").iloc[0])
                    if np.isfinite(rv_bp) != np.isfinite(ev_bp) or (
                        np.isfinite(ev_bp) and not np.isclose(rv_bp, ev_bp, rtol=1e-4, atol=1e-5)
                    ):
                        bp_errs.append(f"{k_bp_v}.{c_bp}={rv_bp:.6g} != locked {ev_bp:.6g}")
                        break
                if len(bp_errs) >= 5:
                    break
            if bp_errs:
                issues.append(
                    _issue(
                        "LFP_BAND_POWER_MISMATCH",
                        tbl,
                        "Animal LFP band-power table disagrees with locked per-channel bundle.lfp_band_power aggregation: "
                        + "; ".join(bp_errs[:5]),
                    )
                )

        # 4c-iv. Per-animal LFP coupling label & value fidelity strictly against locked bundle.lfp_coupling
        if (
            locked_cpl_is_empty
            and not df.empty
            and (bool(_cpl_metric_cols & cols) or "coupling" in tbl.stem.lower())
        ):
            issues.append(
                _issue(
                    "LFP_COUPLING_MISMATCH",
                    tbl,
                    f"Exported LFP coupling table {tbl.name!r} has {len(df)} row(s), but locked bundle contains 0 "
                    "matching channel-pair coupling rows (possible foreign/unfiltered data).",
                )
            )
        if locked_bp_is_empty and not df.empty and bool(_bp_metric_cols & cols):
            issues.append(
                _issue(
                    "LFP_BAND_POWER_MISMATCH",
                    tbl,
                    f"Exported LFP band-power table {tbl.name!r} has {len(df)} row(s), but locked bundle contains 0 "
                    "matching band-power rows.",
                )
            )
        if locked_ap_is_empty and not df.empty and bool(_ap_metric_cols & cols):
            issues.append(
                _issue(
                    "APERIODIC_FIT_RANGE_MISMATCH",
                    tbl,
                    f"Exported LFP aperiodic table {tbl.name!r} has {len(df)} row(s), but locked bundle contains 0 "
                    "matching aperiodic rows.",
                )
            )
        if (
            recomputed_anim_lfp_cpl is not None
            and bool(_cpl_metric_cols & cols)
            and {"inference_unit_id", "group", "analysis_label"} <= cols
            and not inf_present
            and not is_sub_animal_tbl
            and not df.empty
        ):
            obs_cp_labs = {str(x).strip() for x in df["analysis_label"].dropna().tolist() if str(x).strip()}
            ref_cp_df = recomputed_anim_lfp_cpl
            if (
                recomputed_anim_lfp_cpl_band is not None
                and not recomputed_anim_lfp_cpl_band.empty
                and obs_cp_labs
                and obs_cp_labs <= {str(x).strip() for x in recomputed_anim_lfp_cpl_band["analysis_label"].dropna().tolist()}
            ):
                ref_cp_df = recomputed_anim_lfp_cpl_band
            exp_cp_map = {
                (str(r.inference_unit_id).strip(), str(r.group).strip(), str(r.analysis_label).strip()): r
                for r in ref_cp_df.itertuples(index=False)
            }
            obs_cp_keys = [
                (str(r.inference_unit_id).strip(), str(r.group).strip(), str(r.analysis_label).strip())
                for r in df.itertuples(index=False)
            ]
            cp_errs: list[str] = []
            miss_cp_k = sorted(set(exp_cp_map) - set(obs_cp_keys))
            extra_cp_k = sorted(set(obs_cp_keys) - set(exp_cp_map))
            if miss_cp_k:
                cp_errs.append(f"missing expected (animal, group, pair_band) row(s): {miss_cp_k[:5]}")
            if extra_cp_k:
                cp_errs.append(f"unexpected/mismatched (animal, group, pair_band) row(s): {extra_cp_k[:5]}")
            for r_cp_v, k_cp_v in zip(df.itertuples(index=False), obs_cp_keys):
                exp_r_cp = exp_cp_map.get(k_cp_v)
                if exp_r_cp is None:
                    continue
                for c_cp in (
                    "coherence",
                    "imaginary_coherence",
                    "wpli_debiased",
                    "plv",
                    "ppc",
                    "amplitude_envelope_correlation",
                    "orth_amplitude_envelope_correlation",
                    "n_welch_segments",
                ):
                    if c_cp not in cols or not hasattr(exp_r_cp, c_cp):
                        continue
                    rv_cp = float(pd.to_numeric(pd.Series([getattr(r_cp_v, c_cp)]), errors="coerce").iloc[0])
                    ev_cp = float(pd.to_numeric(pd.Series([getattr(exp_r_cp, c_cp)]), errors="coerce").iloc[0])
                    if np.isfinite(rv_cp) != np.isfinite(ev_cp) or (
                        np.isfinite(ev_cp) and not np.isclose(rv_cp, ev_cp, rtol=1e-4, atol=1e-5)
                    ):
                        cp_errs.append(f"{k_cp_v}.{c_cp}={rv_cp:.6g} != locked {ev_cp:.6g}")
                        break
                if len(cp_errs) >= 5:
                    break
            if cp_errs:
                issues.append(
                    _issue(
                        "LFP_COUPLING_MISMATCH",
                        tbl,
                        "Animal LFP coupling table disagrees with locked per-channel bundle.lfp_coupling aggregation: "
                        + "; ".join(cp_errs[:5]),
                    )
                )

        # Single-Welch-segment coherence guard: any row reporting n_welch_segments < 2 MUST NOT carry finite coherence!
        if "n_welch_segments" in cols and bool({"coherence", "imaginary_coherence"} & cols) and not df.empty:
            nw_v = pd.to_numeric(df["n_welch_segments"], errors="coerce").to_numpy(float)
            bad_nw = np.isfinite(nw_v) & (nw_v < 2.0)
            if np.any(bad_nw):
                for c_coh in ("coherence", "imaginary_coherence"):
                    if c_coh in cols:
                        coh_v = pd.to_numeric(df[c_coh], errors="coerce").to_numpy(float)
                        if np.any(bad_nw & np.isfinite(coh_v)):
                            issues.append(
                                _issue(
                                    "LFP_COUPLING_MISMATCH",
                                    tbl,
                                    f"Column {c_coh!r} has finite value(s) on row(s) with n_welch_segments < 2 "
                                    "(single-window coherence is mathematically degenerate).",
                                )
                            )
                            break

        # 4c-v. Per-channel LFP source table fidelity strictly against locked bundle artifacts
        if (
            locked_bp_filtered_v is not None
            and not locked_bp_filtered_v.empty
            and {"recording_id", "channel_id", "band"} <= cols
            and bool(_bp_metric_cols & cols)
            and not inf_present
            and not df.empty
        ):
            exp_ch_bp_map = {
                (str(r.recording_id).strip(), str(r.channel_id).strip(), str(r.band).strip()): r
                for r in locked_bp_filtered_v.itertuples(index=False)
            }
            obs_ch_bp_keys = [
                (str(r.recording_id).strip(), str(r.channel_id).strip(), str(r.band).strip())
                for r in df.itertuples(index=False)
            ]
            ch_bp_errs: list[str] = []
            if len(obs_ch_bp_keys) != len(set(obs_ch_bp_keys)):
                ch_bp_errs.append("duplicate (recording_id, channel_id, band) row(s)")
            miss_ch_bp = sorted(set(exp_ch_bp_map) - set(obs_ch_bp_keys))
            extra_ch_bp = sorted(set(obs_ch_bp_keys) - set(exp_ch_bp_map))
            if miss_ch_bp:
                ch_bp_errs.append(f"missing expected channel band row(s): {miss_ch_bp[:5]}")
            if extra_ch_bp:
                ch_bp_errs.append(f"unexpected channel band row(s): {extra_ch_bp[:5]}")
            for r_cb, k_cb in zip(df.itertuples(index=False), obs_ch_bp_keys):
                exp_r_cb = exp_ch_bp_map.get(k_cb)
                if exp_r_cb is None:
                    continue
                for c_cb in ("band_power", "band_power_fraction", "total_power_1_100", "band_lo_hz", "band_hi_hz", "lo_hz", "hi_hz", "nyquist_hz"):
                    if c_cb not in cols or not hasattr(exp_r_cb, c_cb):
                        continue
                    rv_cb = float(pd.to_numeric(pd.Series([getattr(r_cb, c_cb)]), errors="coerce").iloc[0])
                    ev_cb = float(pd.to_numeric(pd.Series([getattr(exp_r_cb, c_cb)]), errors="coerce").iloc[0])
                    if np.isfinite(rv_cb) != np.isfinite(ev_cb) or (
                        np.isfinite(ev_cb) and not np.isclose(rv_cb, ev_cb, rtol=1e-4, atol=1e-5)
                    ):
                        ch_bp_errs.append(f"{k_cb}.{c_cb}={rv_cb:.6g} != locked {ev_cb:.6g}")
                        break
                for b_cb in ("band_fully_covered", "total_range_fully_covered"):
                    if b_cb in cols and hasattr(exp_r_cb, b_cb):
                        if bool(getattr(r_cb, b_cb)) != bool(getattr(exp_r_cb, b_cb)):
                            ch_bp_errs.append(f"{k_cb}.{b_cb}={getattr(r_cb, b_cb)!r} != locked {getattr(exp_r_cb, b_cb)!r}")
                            break
                if len(ch_bp_errs) >= 5:
                    break
            if ch_bp_errs:
                issues.append(
                    _issue(
                        "LFP_BAND_POWER_MISMATCH",
                        tbl,
                        "Per-channel LFP band-power table disagrees with locked bundle.lfp_band_power: "
                        + "; ".join(ch_bp_errs[:5]),
                    )
                )

        if (
            locked_cpl_filtered_v is not None
            and not locked_cpl_filtered_v.empty
            and {"recording_id", "channel_i", "channel_j", "band"} <= cols
            and bool(_cpl_metric_cols & cols)
            and not inf_present
            and not df.empty
        ):
            exp_ch_cp_map = {
                (
                    str(r.recording_id).strip(),
                    str(r.channel_i).strip(),
                    str(r.channel_j).strip(),
                    str(r.band).strip(),
                ): r
                for r in locked_cpl_filtered_v.itertuples(index=False)
            }
            obs_ch_cp_keys = [
                (
                    str(r.recording_id).strip(),
                    str(r.channel_i).strip(),
                    str(r.channel_j).strip(),
                    str(r.band).strip(),
                )
                for r in df.itertuples(index=False)
            ]
            ch_cp_errs: list[str] = []
            if len(obs_ch_cp_keys) != len(set(obs_ch_cp_keys)):
                ch_cp_errs.append("duplicate (recording_id, channel_i, channel_j, band) row(s)")
            miss_ch_cp = sorted(set(exp_ch_cp_map) - set(obs_ch_cp_keys))
            extra_ch_cp = sorted(set(obs_ch_cp_keys) - set(exp_ch_cp_map))
            if miss_ch_cp:
                ch_cp_errs.append(f"missing expected channel-pair coupling row(s): {miss_ch_cp[:5]}")
            if extra_ch_cp:
                ch_cp_errs.append(f"unexpected channel-pair coupling row(s): {extra_ch_cp[:5]}")
            for r_cc, k_cc in zip(df.itertuples(index=False), obs_ch_cp_keys):
                exp_r_cc = exp_ch_cp_map.get(k_cc)
                if exp_r_cc is None:
                    continue
                for c_cc in (
                    "coherence",
                    "imaginary_coherence",
                    "wpli_debiased",
                    "plv",
                    "ppc",
                    "amplitude_envelope_correlation",
                    "orth_amplitude_envelope_correlation",
                    "n_welch_segments",
                ):
                    if c_cc not in cols or not hasattr(exp_r_cc, c_cc):
                        continue
                    rv_cc = float(pd.to_numeric(pd.Series([getattr(r_cc, c_cc)]), errors="coerce").iloc[0])
                    ev_cc = float(pd.to_numeric(pd.Series([getattr(exp_r_cc, c_cc)]), errors="coerce").iloc[0])
                    if np.isfinite(rv_cc) != np.isfinite(ev_cc) or (
                        np.isfinite(ev_cc) and not np.isclose(rv_cc, ev_cc, rtol=1e-4, atol=1e-5)
                    ):
                        ch_cp_errs.append(f"{k_cc}.{c_cc}={rv_cc:.6g} != locked {ev_cc:.6g}")
                        break
                if len(ch_cp_errs) >= 5:
                    break
            if ch_cp_errs:
                issues.append(
                    _issue(
                        "LFP_COUPLING_MISMATCH",
                        tbl,
                        "Per-channel LFP coupling table disagrees with locked bundle.lfp_coupling: "
                        + "; ".join(ch_cp_errs[:5]),
                    )
                )

        if (
            locked_ap_filtered_v is not None
            and not locked_ap_filtered_v.empty
            and {"recording_id", "channel_id"} <= cols
            and bool(_ap_metric_cols & cols)
            and not inf_present
            and not df.empty
        ):
            exp_ch_ap_map = {
                (str(r.recording_id).strip(), str(r.channel_id).strip()): r
                for r in locked_ap_filtered_v.itertuples(index=False)
            }
            obs_ch_ap_keys = [
                (str(r.recording_id).strip(), str(r.channel_id).strip())
                for r in df.itertuples(index=False)
            ]
            ch_ap_errs: list[str] = []
            if len(obs_ch_ap_keys) != len(set(obs_ch_ap_keys)):
                ch_ap_errs.append("duplicate (recording_id, channel_id) aperiodic row(s)")
            miss_ch_ap = sorted(set(exp_ch_ap_map) - set(obs_ch_ap_keys))
            extra_ch_ap = sorted(set(obs_ch_ap_keys) - set(exp_ch_ap_map))
            if miss_ch_ap:
                ch_ap_errs.append(f"missing expected channel aperiodic row(s): {miss_ch_ap[:5]}")
            if extra_ch_ap:
                ch_ap_errs.append(f"unexpected channel aperiodic row(s): {extra_ch_ap[:5]}")
            for r_ca, k_ca in zip(df.itertuples(index=False), obs_ch_ap_keys):
                exp_r_ca = exp_ch_ap_map.get(k_ca)
                if exp_r_ca is None:
                    continue
                for c_ca in ("aperiodic_exponent", "aperiodic_offset", "r_squared", "fit_lo_hz", "fit_hi_hz"):
                    if c_ca not in cols or not hasattr(exp_r_ca, c_ca):
                        continue
                    rv_ca = float(pd.to_numeric(pd.Series([getattr(r_ca, c_ca)]), errors="coerce").iloc[0])
                    ev_ca = float(pd.to_numeric(pd.Series([getattr(exp_r_ca, c_ca)]), errors="coerce").iloc[0])
                    if np.isfinite(rv_ca) != np.isfinite(ev_ca) or (
                        np.isfinite(ev_ca) and not np.isclose(rv_ca, ev_ca, rtol=1e-4, atol=1e-5)
                    ):
                        ch_ap_errs.append(f"{k_ca}.{c_ca}={rv_ca:.6g} != locked {ev_ca:.6g}")
                        break
                if len(ch_ap_errs) >= 5:
                    break
            if ch_ap_errs:
                issues.append(
                    _issue(
                        "APERIODIC_FIT_RANGE_MISMATCH",
                        tbl,
                        "Per-channel LFP aperiodic table disagrees with locked bundle.lfp_aperiodic: "
                        + "; ".join(ch_ap_errs[:5]),
                    )
                )

        # 4d. Recording completeness (scoped to protocol-eligible recordings & rejecting emptied tables!)
        if "recording_id" in cols and not inf_present:
            stem_low_rec = tbl.stem.lower()
            is_event_rec_tbl = (
                "event_id" in cols
                or "trial" in stem_low_rec
                or "adaptation" in stem_low_rec
                or (is_repeated_trial_context and "lfp" not in stem_low_rec and "coverage" not in stem_low_rec)
            )
            if stem_low_rec == "recording_sua_coverage":
                target_recs = expected_recordings
            elif "phase_evoked" in stem_low_rec:
                target_recs = expected_pe_recordings
            elif is_event_rec_tbl:
                target_recs = expected_sua_event_recordings if ("unit_key" in cols) else expected_event_recordings
            elif "sliding" in stem_low_rec or "kinetics" in stem_low_rec:
                target_recs = expected_sua_sliding_recordings if ("unit_key" in cols) else protocol_sliding_recordings
            elif "phase" in stem_low_rec and "lfp" not in stem_low_rec:
                target_recs = expected_sua_epoch_recordings if ("unit_key" in cols) else expected_epoch_recordings
            elif "coupling" in stem_low_rec:
                target_recs = expected_cpl_recordings
            elif "aperiodic" in stem_low_rec:
                target_recs = expected_ap_recordings
            elif "lfp" in stem_low_rec:
                target_recs = expected_lfp_bp_recordings
            elif "unit_key" in cols:
                target_recs = expected_sua_recordings
            else:
                target_recs = expected_recordings

            obs_recs = set(df["recording_id"].astype(str).str.strip()) if not df.empty else set()
            if df.empty and target_recs:
                issues.append(
                    _issue(
                        "EMPTY_REQUIRED_OUTPUT_TABLE",
                        tbl,
                        f"Table {tbl.name!r} has 0 rows even though locked protocol expects {len(target_recs)} recording(s).",
                    )
                )
            missing_recs = sorted(target_recs - obs_recs)
            if missing_recs:
                issues.append(_issue("MISSING_PROTOCOL_RECORDINGS", tbl, f"Missing recording(s): {missing_recs}"))
            if "unit_key" in cols and not df.empty:
                dropped_units_4d: list[str] = []
                unknown_units_4d: list[str] = []
                for rid_u in sorted(target_recs & obs_recs):
                    obs_u_set = set(
                        df.loc[df["recording_id"].astype(str).str.strip() == rid_u, "unit_key"]
                        .astype(str)
                        .str.strip()
                    )
                    exp_u_set = expected_units_by_rec.get(rid_u, set())
                    miss_u_4d = sorted(exp_u_set - obs_u_set)
                    unk_u_4d = sorted(obs_u_set - exp_u_set)
                    if miss_u_4d and len(dropped_units_4d) < 5:
                        dropped_units_4d.append(f"{rid_u}: missing {miss_u_4d[:4]}")
                    if unk_u_4d and len(unknown_units_4d) < 5:
                        unknown_units_4d.append(f"{rid_u}: unknown {unk_u_4d[:4]}")
                if dropped_units_4d and not (rate_cols and ent_cols and win_cols):
                    issues.append(
                        _issue(
                            "SILENT_UNITS_DROPPED",
                            tbl,
                            "Unit table omitted curated unit(s): " + "; ".join(dropped_units_4d),
                        )
                    )
                if unknown_units_4d:
                    issues.append(
                        _issue(
                            "UNKNOWN_UNIT_KEY",
                            tbl,
                            "Unit table contains uncurated/unknown unit_key(s): " + "; ".join(unknown_units_4d),
                        )
                    )

        # 4d-ii. Authoritative (recording_id, event_id) -> locked bundle.events attribution check!
        if {"recording_id", "event_id"} <= cols and not inf_present and not bundle.events.empty and not df.empty:
            attr_errs: list[str] = []
            for r_row in df.itertuples(index=False):
                rid = str(r_row.recording_id).strip()
                eid = str(r_row.event_id).strip()
                key_ev = (rid, eid)
                if key_ev not in ev_time_by_rec_id:
                    attr_errs.append(f"({rid},{eid}): event_id not found in locked bundle.events")
                else:
                    locked_t0 = ev_time_by_rec_id[key_ev]
                    locked_nm = ev_name_by_rec_id[key_ev]
                    if "event_time_s" in cols:
                        obs_t0 = float(getattr(r_row, "event_time_s"))
                        if not np.isfinite(obs_t0) or not np.isclose(obs_t0, locked_t0, rtol=0.0, atol=1e-4):
                            attr_errs.append(f"({rid},{eid}): event_time_s={obs_t0:.4f}s != locked {locked_t0:.4f}s")
                    if "event_name" in cols:
                        obs_nm = str(getattr(r_row, "event_name") or "").strip()
                        if obs_nm != locked_nm:
                            attr_errs.append(f"({rid},{eid}): event_name={obs_nm!r} != locked {locked_nm!r}")
                if len(attr_errs) >= 5:
                    break
            if attr_errs:
                issues.append(
                    _issue(
                        "EVENT_ATTRIBUTION_MISMATCH",
                        tbl,
                        "Event rows disagree with locked bundle.events: " + "; ".join(attr_errs),
                    )
                )

        # 4e. Entity x Window rate table invariants + RECOMPUTED valid_duration_s check!
        if "recording_id" in cols and rate_cols and ent_cols and win_cols:
            ent_col, win_col = ent_cols[0], win_cols[0]
            if "valid_duration_s" not in cols:
                issues.append(_issue("MISSING_VALID_DURATION", tbl, f"Rate table lacks 'valid_duration_s' for {rate_cols}."))
            if df.empty:
                if win_col == "event_id" and expected_sua_event_recordings:
                    issues.append(
                        _issue(
                            "MISSING_PROTOCOL_EVENTS",
                            tbl,
                            f"Event trial table {tbl.name!r} is empty; expected retained trials across {sorted(expected_sua_event_recordings)}.",
                        )
                    )
                elif win_col == "window_id" and expected_sua_sliding_recordings:
                    issues.append(
                        _issue(
                            "MISSING_DECLARED_WINDOWS",
                            tbl,
                            f"Sliding-window rate table {tbl.name!r} is empty; expected windows across {sorted(expected_sua_sliding_recordings)}.",
                        )
                    )
        if "recording_id" in cols and rate_cols and ent_cols and win_cols and not df.empty:
            ent_col, win_col = ent_cols[0], win_cols[0]
            if "valid_duration_s" not in cols:
                issues.append(_issue("MISSING_VALID_DURATION", tbl, f"Rate table lacks 'valid_duration_s' for {rate_cols}."))
            else:
                vd = pd.to_numeric(df["valid_duration_s"], errors="coerce")
                zero_vd = vd <= 0.0
                for rc in rate_cols:
                    rv = pd.to_numeric(df[rc], errors="coerce")
                    if (zero_vd & rv.notna()).any():
                        issues.append(
                            _issue("FAKE_ZERO_RATE_ON_UNOBSERVED_WINDOW", tbl, f"{rc!r} has finite values where valid_duration_s <= 0.")
                        )
                # 4e-i: Universal physical duration bound (never exceeds recording duration or negative)
                oob_msgs: list[str] = []
                for r_id, rep_vd in zip(df["recording_id"].astype(str).str.strip(), vd.to_numpy(float)):
                    rec_d = dur_by_rec.get(r_id)
                    if not np.isfinite(rep_vd) or rep_vd < -1e-6 or (rec_d is not None and rec_d > 0 and rep_vd > rec_d + 1e-6):
                        oob_msgs.append(f"{r_id}: valid_duration_s={rep_vd} outside [0, {rec_d}]")
                        if len(oob_msgs) >= 5:
                            break
                if oob_msgs:
                    issues.append(
                        _issue("INVALID_VALID_DURATION_MISMATCH", tbl, "Physically impossible valid_duration_s: " + "; ".join(oob_msgs))
                    )

                # 4e-ii: Recompute valid_duration_s AND firing_rate_hz against locked ExposureClock & spike trains!
                bad_vd_msgs: list[str] = []
                bad_rate_msgs: list[str] = []
                is_event_resp_table = (
                    {"baseline_valid_duration_s", "response_valid_duration_s"} <= cols
                    or (win_col == "event_id" and {"baseline_start_s", "baseline_stop_s", "response_start_s", "response_stop_s"} <= set(manifest_cfg.keys()))
                )

                if {"start_s", "stop_s"} <= cols:
                    has_sliding_win_cfg = bool(
                        not has_invalid_sliding_cfg
                        and win_col == "window_id"
                        and "window_s" in manifest_cfg
                        and manifest_cfg["window_s"] is not None
                    )
                    nom_sliding_win_s = float(manifest_cfg["window_s"]) if has_sliding_win_cfg else 0.0
                    sliding_mvf = safe_manifest_mvf
                    min_req_sliding_vd = nom_sliding_win_s * sliding_mvf if has_sliding_win_cfg else 0.0
                    short_win_msgs: list[str] = []
                    nan_obs_win_msgs: list[str] = []
                    for r_row in df.itertuples(index=False):
                        rid = str(r_row.recording_id).strip()
                        if rid not in clocks_by_rec:
                            continue
                        s_val = float(r_row.start_s)
                        e_val = float(r_row.stop_s)
                        rep_vd = float(r_row.valid_duration_s)
                        uk = str(getattr(r_row, ent_col)) if ent_col == "unit_key" else None
                        mk = mask_key_by_rec_unit.get((rid, uk)) if uk is not None else None
                        spans = clocks_by_rec[rid].clean_spans(s_val, e_val, mask_key=mk)
                        exp_vd = total_interval_duration(spans)
                        if not np.isfinite(rep_vd) or abs(rep_vd - exp_vd) > 0.05:
                            bad_vd_msgs.append(
                                f"{rid}/{getattr(r_row, ent_col)}/{getattr(r_row, win_col)}: "
                                f"reported valid_duration_s={rep_vd:.3f}s vs locked expected {exp_vd:.3f}s"
                            )
                        win_is_estimable = (
                            has_sufficient_valid_duration(exp_vd, nom_sliding_win_s, sliding_mvf)
                            if has_sliding_win_cfg
                            else bool(exp_vd > 0.0)
                        )
                        if has_sliding_win_cfg and not win_is_estimable:
                            for rc_sw in rate_cols:
                                rep_rc_val = float(getattr(r_row, rc_sw))
                                if np.isfinite(rep_rc_val):
                                    if len(short_win_msgs) < 5:
                                        short_win_msgs.append(
                                            f"{rid}/{getattr(r_row, ent_col)}/{getattr(r_row, win_col)}: "
                                            f"valid_duration_s={exp_vd:.3f}s < required {min_req_sliding_vd:.3f}s, "
                                            f"but {rc_sw}={rep_rc_val:.4f} is finite"
                                        )
                                    break
                        elif win_is_estimable and "firing_rate_hz" in cols:
                            rep_fr_est = float(getattr(r_row, "firing_rate_hz"))
                            if not np.isfinite(rep_fr_est) and len(nan_obs_win_msgs) < 5:
                                nan_obs_win_msgs.append(
                                    f"{rid}/{getattr(r_row, ent_col)}/{getattr(r_row, win_col)}: "
                                    f"observable window (valid_duration_s={exp_vd:.3f}s) emitted NaN firing_rate_hz"
                                )
                        # Check arithmetic consistency (n_spikes / valid_duration_s) AND locked spike count!
                        if "firing_rate_hz" in cols:
                            rep_fr = float(getattr(r_row, "firing_rate_hz"))
                            if np.isfinite(rep_fr) and rep_vd > 0.0:
                                if "n_spikes" in cols:
                                    rep_cnt = float(getattr(r_row, "n_spikes"))
                                    if not np.isclose(rep_fr, rep_cnt / rep_vd, rtol=1e-4, atol=1e-5):
                                        bad_rate_msgs.append(
                                            f"{rid}/{getattr(r_row, ent_col)}/{getattr(r_row, win_col)}: "
                                            f"firing_rate_hz={rep_fr:.4f} != n_spikes/valid_duration_s={rep_cnt / rep_vd:.4f}"
                                        )
                                if uk is not None and uk in trains_by_rec.get(rid, {}) and exp_vd > 0.0:
                                    sp = trains_by_rec[rid][uk]
                                    exp_cnt = int(np.count_nonzero(mask_times_to_intervals(sp, spans))) if (spans and sp.size) else 0
                                    exp_fr = float(exp_cnt / exp_vd)
                                    if not np.isclose(rep_fr, exp_fr, rtol=1e-3, atol=1e-4):
                                        bad_rate_msgs.append(
                                            f"{rid}/{uk}/{getattr(r_row, win_col)}: "
                                            f"firing_rate_hz={rep_fr:.4f} disagrees with locked spikes ({exp_cnt}/{exp_vd:.3f}s={exp_fr:.4f})"
                                        )
                        if len(bad_vd_msgs) >= 5 and len(bad_rate_msgs) >= 5 and len(short_win_msgs) >= 5:
                            break
                    if short_win_msgs:
                        issues.append(
                            _issue(
                                "UNDEREXPOSED_SLIDING_WINDOW_FINITE_RATE",
                                tbl,
                                "Sliding window(s) shorter than nominal window_s * min_valid_fraction emitted finite rate(s): "
                                + "; ".join(short_win_msgs),
                            )
                        )
                    if nan_obs_win_msgs:
                        issues.append(
                            _issue(
                                "OBSERVABLE_WINDOW_NAN_RATE",
                                tbl,
                                "Observable estimable window(s) emitted NaN firing_rate_hz: " + "; ".join(nan_obs_win_msgs),
                            )
                        )
                elif is_event_resp_table:
                    b0_cfg = manifest_cfg.get("baseline_start_s")
                    b1_cfg = manifest_cfg.get("baseline_stop_s")
                    r0_cfg = manifest_cfg.get("response_start_s")
                    r1_cfg = manifest_cfg.get("response_stop_s")
                    has_cfg_wins = all(v is not None for v in (b0_cfg, b1_cfg, r0_cfg, r1_cfg))
                    win_attr_errs: list[str] = []
                    for r_row in df.itertuples(index=False):
                        rid = str(r_row.recording_id).strip()
                        if rid not in clocks_by_rec:
                            continue
                        uk = str(getattr(r_row, ent_col)) if ent_col == "unit_key" else None
                        mk = mask_key_by_rec_unit.get((rid, uk)) if uk is not None else None
                        eid_cur = str(getattr(r_row, win_col)).strip() if win_col == "event_id" else ""
                        locked_t0 = ev_time_by_rec_id.get((rid, eid_cur)) if eid_cur else None

                        # ALWAYS derive authoritative analysis windows from locked bundle.events t0 + manifest_cfg
                        # (never trusting swapped row-level baseline_start_s / event_time_s!)
                        if locked_t0 is not None and has_cfg_wins:
                            b_s = locked_t0 + float(b0_cfg)
                            b_e = locked_t0 + float(b1_cfg)
                            r_s = locked_t0 + float(r0_cfg)
                            r_e = locked_t0 + float(r1_cfg)
                            for col_w, exp_w in (
                                ("baseline_start_s", b_s),
                                ("baseline_stop_s", b_e),
                                ("response_start_s", r_s),
                                ("response_stop_s", r_e),
                            ):
                                if col_w in cols:
                                    obs_w_val = float(getattr(r_row, col_w))
                                    if not np.isfinite(obs_w_val) or not np.isclose(obs_w_val, exp_w, rtol=0.0, atol=1e-4):
                                        if len(win_attr_errs) < 5:
                                            win_attr_errs.append(f"({rid},{eid_cur}): {col_w}={obs_w_val:.4f}s != locked {exp_w:.4f}s")
                        else:
                            b_s = getattr(r_row, "baseline_start_s", None)
                            b_e = getattr(r_row, "baseline_stop_s", None)
                            r_s = getattr(r_row, "response_start_s", None)
                            r_e = getattr(r_row, "response_stop_s", None)
                            if any(v is None for v in (b_s, b_e, r_s, r_e)) and has_cfg_wins:
                                t0 = locked_t0 if locked_t0 is not None else getattr(r_row, "event_time_s", None)
                                if t0 is not None and np.isfinite(float(t0)):
                                    t0_f = float(t0)
                                    b_s, b_e = t0_f + float(b0_cfg), t0_f + float(b1_cfg)
                                    r_s, r_e = t0_f + float(r0_cfg), t0_f + float(r1_cfg)
                        if all(v is not None and np.isfinite(float(v)) for v in (b_s, b_e, r_s, r_e)):
                            b_spans = clocks_by_rec[rid].clean_spans(float(b_s), float(b_e), mask_key=mk)
                            r_spans = clocks_by_rec[rid].clean_spans(float(r_s), float(r_e), mask_key=mk)
                            exp_b = total_interval_duration(b_spans)
                            exp_r = total_interval_duration(r_spans)
                            exp_tot = exp_b + exp_r
                            rep_vd = float(r_row.valid_duration_s)
                            if not np.isfinite(rep_vd) or abs(rep_vd - exp_r) > 0.05:
                                bad_vd_msgs.append(
                                    f"{rid}/{getattr(r_row, ent_col)}/{getattr(r_row, win_col)}: "
                                    f"reported valid_duration_s={rep_vd:.3f}s vs locked expected response duration {exp_r:.3f}s"
                                )
                            if "total_valid_duration_s" in cols:
                                rep_tot = float(getattr(r_row, "total_valid_duration_s"))
                                if not np.isfinite(rep_tot) or abs(rep_tot - exp_tot) > 0.05:
                                    bad_vd_msgs.append(f"{rid}/{uk}/{getattr(r_row, win_col)}: total_valid_duration_s={rep_tot:.3f}s vs {exp_tot:.3f}s")
                            if "baseline_valid_duration_s" in cols:
                                rep_b = float(getattr(r_row, "baseline_valid_duration_s"))
                                if not np.isfinite(rep_b) or abs(rep_b - exp_b) > 0.05:
                                    bad_vd_msgs.append(f"{rid}/{uk}/{getattr(r_row, win_col)}: baseline_valid_duration_s={rep_b:.3f}s vs {exp_b:.3f}s")
                            if "response_valid_duration_s" in cols:
                                rep_r = float(getattr(r_row, "response_valid_duration_s"))
                                if not np.isfinite(rep_r) or abs(rep_r - exp_r) > 0.05:
                                    bad_vd_msgs.append(f"{rid}/{uk}/{getattr(r_row, win_col)}: response_valid_duration_s={rep_r:.3f}s vs {exp_r:.3f}s")
                            if "n_spikes" in cols and "firing_rate_hz" in cols and exp_r > 0.0:
                                rep_fr_chk = float(getattr(r_row, "firing_rate_hz"))
                                rep_cnt_chk = float(getattr(r_row, "n_spikes"))
                                if np.isfinite(rep_fr_chk) and np.isfinite(rep_vd) and rep_vd > 0.0:
                                    if not np.isclose(rep_fr_chk, rep_cnt_chk / rep_vd, rtol=1e-4, atol=1e-5):
                                        bad_rate_msgs.append(
                                            f"{rid}/{uk}/{getattr(r_row, win_col)}: firing_rate_hz={rep_fr_chk:.4f} != n_spikes/valid_duration_s={rep_cnt_chk / rep_vd:.4f}"
                                        )
                            if uk is not None and uk in trains_by_rec.get(rid, {}):
                                sp = trains_by_rec[rid][uk]
                                if "response_rate_hz" in cols and exp_r > 0.0:
                                    rep_rr = float(getattr(r_row, "response_rate_hz"))
                                    if np.isfinite(rep_rr):
                                        ec = int(np.count_nonzero(mask_times_to_intervals(sp, r_spans))) if (r_spans and sp.size) else 0
                                        if not np.isclose(rep_rr, ec / exp_r, rtol=1e-3, atol=1e-4):
                                            bad_rate_msgs.append(f"{rid}/{uk}/{getattr(r_row, win_col)}: response_rate_hz={rep_rr:.4f} vs locked {ec / exp_r:.4f}")
                                if "baseline_rate_hz" in cols and exp_b > 0.0:
                                    rep_br = float(getattr(r_row, "baseline_rate_hz"))
                                    if np.isfinite(rep_br):
                                        ec = int(np.count_nonzero(mask_times_to_intervals(sp, b_spans))) if (b_spans and sp.size) else 0
                                        if not np.isclose(rep_br, ec / exp_b, rtol=1e-3, atol=1e-4):
                                            bad_rate_msgs.append(f"{rid}/{uk}/{getattr(r_row, win_col)}: baseline_rate_hz={rep_br:.4f} vs locked {ec / exp_b:.4f}")
                                if "firing_rate_hz" in cols and "response_rate_hz" in cols:
                                    rep_fr = float(getattr(r_row, "firing_rate_hz"))
                                    rep_rr = float(getattr(r_row, "response_rate_hz"))
                                    if np.isfinite(rep_fr) and np.isfinite(rep_rr) and not np.isclose(rep_fr, rep_rr, rtol=1e-4, atol=1e-5):
                                        bad_rate_msgs.append(f"{rid}/{uk}/{getattr(r_row, win_col)}: firing_rate_hz={rep_fr:.4f} != response_rate_hz={rep_rr:.4f}")
                        if len(bad_vd_msgs) >= 5 and len(bad_rate_msgs) >= 5:
                            break
                    if win_attr_errs:
                        issues.append(
                            _issue(
                                "EVENT_ATTRIBUTION_MISMATCH",
                                tbl,
                                "Event analysis windows disagree with locked bundle.events + run_manifest.json: " + "; ".join(win_attr_errs),
                            )
                        )
                else:
                    if "declared_duration_s" in cols:
                        decl = pd.to_numeric(df["declared_duration_s"], errors="coerce")
                        if (vd > decl + 1e-6).any():
                            bad_vd_msgs.append("valid_duration_s exceeds declared_duration_s")
                    if {"n_spikes", "firing_rate_hz"} <= cols:
                        cnts = pd.to_numeric(df["n_spikes"], errors="coerce").to_numpy(float)
                        frs = pd.to_numeric(df["firing_rate_hz"], errors="coerce").to_numpy(float)
                        vds = vd.to_numpy(float)
                        chk = np.isfinite(frs) & np.isfinite(cnts) & (vds > 0.0)
                        if np.any(chk) and not np.allclose(frs[chk], cnts[chk] / vds[chk], rtol=1e-4, atol=1e-5):
                            bad_rate_msgs.append("firing_rate_hz disagrees with n_spikes / valid_duration_s")

                if bad_vd_msgs:
                    issues.append(
                        _issue(
                            "INVALID_VALID_DURATION_MISMATCH",
                            tbl,
                            "Reported valid_duration_s disagrees with locked ExposureClock: " + "; ".join(bad_vd_msgs[:5]),
                        )
                    )
                if bad_rate_msgs:
                    issues.append(
                        _issue(
                            "RATE_ARITHMETIC_MISMATCH",
                            tbl,
                            "Reported firing rate disagrees with spike counts / locked ExposureClock: " + "; ".join(bad_rate_msgs[:5]),
                        )
                    )

            # Derive expected retained event_ids and authoritative trial_index per recording from locked bundle.events + overlap rules
            expected_events_by_rec: dict[str, set[str]] | None = None
            expected_trial_idx_by_rec_ev: dict[tuple[str, str], int] = {}
            if win_col == "event_id" and not bundle.events.empty:
                target_ev_name = manifest_cfg.get("event_name")
                if not target_ev_name and "event_name" in cols:
                    uniq_ev_names = sorted({str(x).strip() for x in df["event_name"].dropna().tolist() if str(x).strip()})
                    if len(uniq_ev_names) == 1:
                        target_ev_name = uniq_ev_names[0]
                b0_c = manifest_cfg.get("baseline_start_s")
                b1_c = manifest_cfg.get("baseline_stop_s")
                r0_c = manifest_cfg.get("response_start_s")
                r1_c = manifest_cfg.get("response_stop_s")
                if any(v is None for v in (b0_c, b1_c, r0_c, r1_c)) and {
                    "event_time_s", "baseline_start_s", "baseline_stop_s", "response_start_s", "response_stop_s"
                } <= cols:
                    r0_probe = df.iloc[0]
                    t0_p = float(r0_probe["event_time_s"])
                    if np.isfinite(t0_p):
                        b0_c = float(r0_probe["baseline_start_s"]) - t0_p
                        b1_c = float(r0_probe["baseline_stop_s"]) - t0_p
                        r0_c = float(r0_probe["response_start_s"]) - t0_p
                        r1_c = float(r0_probe["response_stop_s"]) - t0_p
                ov_pol = str(manifest_cfg.get("overlap_policy", "exclude"))
                if target_ev_name and all(v is not None for v in (b0_c, b1_c, r0_c, r1_c)):
                    expected_events_by_rec = {}
                    for rid_k, clk_k in clocks_by_rec.items():
                        try:
                            ret_k, _ = EventEpochEngine(clk_k, overlap_policy=ov_pol).audit_event_overlaps(
                                bundle.events,
                                event_name=str(target_ev_name),
                                baseline_start_s=float(b0_c),
                                baseline_stop_s=float(b1_c),
                                response_start_s=float(r0_c),
                                response_stop_s=float(r1_c),
                            )
                            expected_events_by_rec[rid_k] = set(ret_k["event_id"].astype(str).str.strip())
                            for er_k in ret_k.itertuples(index=False):
                                expected_trial_idx_by_rec_ev[(rid_k, str(er_k.event_id).strip())] = int(er_k.trial_index)
                        except Exception:
                            pass
                elif target_ev_name and {"recording_id", "event_id", "event_name"} <= set(bundle.events.columns):
                    expected_events_by_rec = {}
                    sub_ev_b = bundle.events.loc[bundle.events["event_name"].astype(str).str.strip() == str(target_ev_name).strip()]
                    for rid_k in clocks_by_rec:
                        rec_sub_ev = sub_ev_b.loc[sub_ev_b["recording_id"].astype(str).str.strip() == rid_k].sort_values("event_time_s")
                        expected_events_by_rec[rid_k] = set(rec_sub_ev["event_id"].astype(str).str.strip())
                        for ti_k, er_k in enumerate(rec_sub_ev.itertuples(index=False)):
                            expected_trial_idx_by_rec_ev[(rid_k, str(er_k.event_id).strip())] = ti_k

            if expected_trial_idx_by_rec_ev and ("trial_index" in cols or "trial_label" in cols):
                ord_errs: list[str] = []
                for r_row in df.itertuples(index=False):
                    key_ev = (str(r_row.recording_id).strip(), str(getattr(r_row, win_col)).strip())
                    if key_ev in expected_trial_idx_by_rec_ev:
                        exp_ti = expected_trial_idx_by_rec_ev[key_ev]
                        if "trial_index" in cols and int(getattr(r_row, "trial_index")) != exp_ti:
                            ord_errs.append(f"{key_ev}: trial_index={getattr(r_row, 'trial_index')} != expected {exp_ti}")
                        elif "trial_label" in cols and str(getattr(r_row, "trial_label")).strip() != f"trial_{exp_ti + 1:02d}":
                            ord_errs.append(f"{key_ev}: trial_label={getattr(r_row, 'trial_label')!r} != expected 'trial_{exp_ti + 1:02d}'")
                        if len(ord_errs) >= 5:
                            break
                if ord_errs:
                    issues.append(
                        _issue("EVENT_ATTRIBUTION_MISMATCH", tbl, "Trial ordering disagrees with locked bundle.events: " + "; ".join(ord_errs))
                    )

            if expected_events_by_rec is not None:
                obs_recs_ev = set(df["recording_id"].astype(str).str.strip())
                for rid_k, exp_eids in expected_events_by_rec.items():
                    if exp_eids and expected_units_by_rec.get(rid_k) and rid_k not in obs_recs_ev:
                        issues.append(
                            _issue(
                                "MISSING_PROTOCOL_EVENTS",
                                tbl,
                                f"Recording {rid_k!r} omitted all {len(exp_eids)} expected retained trial(s): {sorted(exp_eids)[:6]}",
                            )
                        )

            for rid, rgrp in df.groupby(df["recording_id"].astype(str), sort=False):
                obs_e = set(rgrp[ent_col].astype(str))
                obs_w = set(rgrp[win_col].astype(str))
                exp_n = len(obs_e) * len(obs_w)
                if len(rgrp) != exp_n or rgrp.duplicated([ent_col, win_col]).any():
                    issues.append(
                        _issue(
                            "INCOMPLETE_ENTITY_WINDOW_GRID",
                            tbl,
                            f"Recording {rid!r} has {len(rgrp)} rows for {len(obs_e)} {ent_col} x {len(obs_w)} {win_col} (expected {exp_n}).",
                        )
                    )
                if ent_col == "unit_key" and rid in expected_units_by_rec:
                    missing_u = sorted(expected_units_by_rec[rid] - obs_e)
                    if missing_u:
                        issues.append(
                            _issue(
                                "SILENT_UNITS_DROPPED",
                                tbl,
                                f"Recording {rid!r} dropped curated unit(s) {missing_u[:8]} (silent 0-Hz units must be retained).",
                            )
                        )
                if win_col == "window_id" and declared_sliding is not None and rid in declared_sliding:
                    miss_w = sorted(set(map(str, declared_sliding[rid])) - obs_w)
                    if miss_w:
                        issues.append(
                            _issue("MISSING_DECLARED_WINDOWS", tbl, f"Recording {rid!r} missing declared window(s): {miss_w[:6]}")
                        )
                if win_col == "event_id" and expected_events_by_rec is not None and rid in expected_events_by_rec:
                    exp_eids = expected_events_by_rec[rid]
                    miss_ev = sorted(exp_eids - obs_w)
                    extra_ev = sorted(obs_w - exp_eids)
                    if miss_ev or extra_ev:
                        issues.append(
                            _issue(
                                "MISSING_PROTOCOL_EVENTS",
                                tbl,
                                f"Recording {rid!r} event trial set mismatch vs locked bundle.events: "
                                f"missing={miss_ev[:6]}, unexpected={extra_ev[:6]}",
                            )
                        )

    # 5. Figures paired with non-empty CSV source data
    fig_dir = out / "figures"
    figs = (
        sorted(p for p in fig_dir.iterdir() if p.is_file() and p.suffix.lower() in {".png", ".svg", ".pdf"})
        if fig_dir.is_dir()
        else []
    )
    for fp in figs:
        if fp.stat().st_size == 0:
            issues.append(_issue("EMPTY_FIGURE_FILE", fp, f"Empty 0-byte figure: {fp.name}"))
    if figs and not any(p.stat().st_size > 0 for p in csv_files):
        issues.append(_issue("MISSING_SOURCE_DATA_CSV", out, "Figures exist but no non-empty .csv source tables found."))

    blocking_issues = [i for i in issues if i.get("severity", "error") != "warning"]
    return len(blocking_issues) == 0, issues


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate scientific & provenance exit contracts on custom EphysFlow outputs.")
    parser.add_argument("output_dir", help="Custom downstream output directory to validate")
    parser.add_argument("--bundle", required=True, help="Path to locked project derivatives/ directory")
    parser.add_argument("--script", default=None, help="Optional Python script path for static Zero-Fork AST audit")
    parser.add_argument("--json", action="store_true", help="Emit JSON report")
    args = parser.parse_args(argv)

    ok, all_findings = validate_custom_analysis_dir(args.output_dir, args.bundle, script_path=args.script)
    errors = [i for i in all_findings if i.get("severity", "error") != "warning"]
    warnings_list = [i for i in all_findings if i.get("severity") == "warning"]
    payload = {
        "valid": ok,
        "output_dir": str(Path(args.output_dir).expanduser().resolve()),
        "bundle_derivatives": str(Path(args.bundle).expanduser().resolve()),
        "n_issues": len(errors),
        "n_warnings": len(warnings_list),
        "issues": errors,
        "warnings": warnings_list,
    }
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        if ok and not warnings_list:
            print(f"[PASS] Custom analysis passed all exit contracts: {payload['output_dir']}")
        elif ok:
            print(
                f"[PASS WITH CAUTION] Custom analysis passed exit contracts with {len(warnings_list)} caution warning(s): "
                f"{payload['output_dir']}"
            )
            for item in warnings_list:
                print(f"  - [CAUTION/{item['code']}] {item['path']}: {item['message']}")
        else:
            print(f"[FAIL] Custom analysis failed {len(errors)} exit contract(s): {payload['output_dir']}")
            for item in errors:
                print(f"  - [{item['code']}] {item['path']}: {item['message']}")
            for item in warnings_list:
                print(f"  - [CAUTION/{item['code']}] {item['path']}: {item['message']}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
