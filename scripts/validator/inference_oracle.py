"""Inferential recomputation oracle & independent SciPy/BH-FDR mathematical sanity cross-checks."""

from __future__ import annotations

from itertools import combinations, permutations
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

from ephysflow.downstream import (
    SubjectInferenceEngine,
    resolve_ordered_epoch_phases,
    sort_trial_labels,
)

from .constants import _load_opt_table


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
    """Return the `group_order` used for a `compare_groups` table."""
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
    # Infer a custom order only for an explicitly ordered table or a legacy table.
    # Default directions must be independently reconstructed from cohort metadata.
    if "group_order_source" in df_obs and set(df_obs["group_order_source"].dropna()) != {"explicit"}:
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


def _resolve_primary_test_mode(
    df_obs: pd.DataFrame,
    manifest_cfg: dict[str, Any],
    extra_v: dict[str, Any],
    *,
    default_mode: str = "auto",
) -> str:
    valid_pts = {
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
    pt_declared = manifest_cfg.get("primary_test") or extra_v.get("primary_test")
    pt_decl_s = str(pt_declared or "").strip().lower()
    if pt_decl_s in valid_pts:
        return pt_decl_s
    if not df_obs.empty and "primary_test" in df_obs.columns:
        pt_set = {str(x).strip().lower() for x in df_obs["primary_test"].dropna().tolist() if str(x).strip()}
        if pt_set & {"mannwhitney_u", "kruskal_wallis"}:
            return "nonparametric"
        if "wilcoxon_paired" in pt_set:
            return "wilcoxon_paired"
        if "paired_t" in pt_set:
            return "paired_t"
        if "welch_t" in pt_set:
            return "welch_t"
    return default_mode


def _resolve_paired_primary_test(
    df_obs: pd.DataFrame,
    manifest_cfg: dict[str, Any],
    extra_v: dict[str, Any],
) -> str:
    """Resolve paired-contrast primary test honoring manifest declaration BEFORE reported table column."""
    pt_declared = manifest_cfg.get("primary_test") or extra_v.get("primary_test")
    pt_decl_s = str(pt_declared or "").strip().lower()
    if pt_decl_s in {"parametric", "paired_t"}:
        return "paired_t"
    if pt_decl_s in {"auto", "nonparametric", "wilcoxon", "wilcoxon_paired"}:
        return "wilcoxon_paired"
    if not df_obs.empty and "primary_test" in df_obs.columns and not df_obs["primary_test"].dropna().empty:
        obs_pt = str(df_obs["primary_test"].dropna().iloc[0]).strip().lower()
        if obs_pt in {"wilcoxon_paired", "paired_t"}:
            return obs_pt
    return "wilcoxon_paired"


def _safe_manifest_int(cfg: dict[str, Any], key: str, default: int) -> int:
    raw = cfg.get(key, default)
    if raw is None or isinstance(raw, bool):
        return int(default)
    try:
        fv = float(raw)
        if np.isfinite(fv) and fv == int(fv):
            return int(fv)
    except (TypeError, ValueError):
        pass
    return int(default)


def _bh_matches_df(fdf_chk: pd.DataFrame) -> bool:
    """Return True iff reported `(p_value, fdr_q_value)` matches exact Benjamini-Hochberg FDR."""
    if fdf_chk is None or fdf_chk.empty or not {"p_value", "fdr_q_value"} <= set(fdf_chk.columns):
        return True
    pv = pd.to_numeric(fdf_chk["p_value"], errors="coerce").to_numpy(float)
    qv = pd.to_numeric(fdf_chk["fdr_q_value"], errors="coerce").to_numpy(float)
    p_fin_m = np.isfinite(pv)
    q_fin_m = np.isfinite(qv)
    if not np.array_equal(p_fin_m, q_fin_m):
        return False
    m = int(np.count_nonzero(p_fin_m))
    if m == 0:
        return True
    p_fin = pv[p_fin_m]
    q_fin = qv[q_fin_m]
    order = np.argsort(p_fin, kind="mergesort")
    p_ord = p_fin[order]
    q_ord = q_fin[order]
    raw_bh = p_ord * float(m) / np.arange(1, m + 1, dtype=float)
    exp_bh = np.clip(np.minimum.accumulate(raw_bh[::-1])[::-1], 0.0, 1.0)
    return bool(np.allclose(q_ord, exp_bh, rtol=1e-4, atol=1e-5))


def _resolve_paired_contrast_kwargs(
    df_obs: pd.DataFrame,
    manifest_cfg: dict[str, Any],
    extra_v: dict[str, Any],
    experimental_design: str,
) -> dict[str, Any]:
    """Resolve `fdr_scope`, `group_filter`, and `stratify_by_group` for `SubjectInferenceEngine.paired_contrasts`."""
    kwargs: dict[str, Any] = {}
    raw_fdr = manifest_cfg.get("fdr_scope") if "fdr_scope" in manifest_cfg else extra_v.get("fdr_scope")
    fdr_s = str(raw_fdr or "").strip().lower()
    if fdr_s in {"within_group", "global"}:
        kwargs["fdr_scope"] = fdr_s
    elif (
        df_obs is not None
        and not df_obs.empty
        and {"group", "p_value", "fdr_q_value"} <= set(df_obs.columns)
        and df_obs["group"].nunique(dropna=False) > 1
    ):
        within_ok = all(_bh_matches_df(g_df) for _, g_df in df_obs.groupby("group", sort=False))
        global_ok = _bh_matches_df(df_obs)
        if global_ok and not within_ok:
            kwargs["fdr_scope"] = "global"

    raw_gf = manifest_cfg.get("group_filter") if "group_filter" in manifest_cfg else extra_v.get("group_filter")
    if raw_gf is not None and str(raw_gf).strip():
        kwargs["group_filter"] = str(raw_gf).strip()

    raw_strat = (
        manifest_cfg.get("stratify_by_group")
        if "stratify_by_group" in manifest_cfg
        else extra_v.get("stratify_by_group")
    )
    if isinstance(raw_strat, bool):
        kwargs["stratify_by_group"] = raw_strat
    elif isinstance(raw_strat, str) and raw_strat.strip().lower() in {"true", "false"}:
        kwargs["stratify_by_group"] = raw_strat.strip().lower() == "true"
    elif (
        str(experimental_design or "").strip().lower() == "independent"
        and df_obs is not None
        and not df_obs.empty
        and "group" in df_obs.columns
    ):
        obs_grps = {str(g).strip() for g in df_obs["group"].dropna().tolist() if str(g).strip()}
        if obs_grps == {"all"}:
            kwargs["stratify_by_group"] = False
    return kwargs


def _snap_near_ties(vals: np.ndarray, tol: float) -> np.ndarray:
    """Cluster finite values within `tol` to their cluster mean (matching SubjectInferenceEngine)."""
    arr = np.asarray(vals, dtype=float).copy()
    if arr.size <= 1 or not (np.isfinite(tol) and tol > 0.0):
        return arr
    fin_idx = np.flatnonzero(np.isfinite(arr))
    if fin_idx.size <= 1:
        return arr
    order = fin_idx[np.argsort(arr[fin_idx], kind="mergesort")]
    svals = arr[order]
    start = 0
    n = int(svals.size)
    for i in range(1, n + 1):
        if i == n or (svals[i] - svals[i - 1]) > tol:
            if i - start > 1:
                arr[order[start:i]] = float(np.mean(svals[start:i]))
            start = i
    return arr


def _parse_contrasts_from_obs(df_obs: pd.DataFrame, avail_labels: set[str]) -> list[tuple[str, str]]:
    """Recover `(ref_label, comp_label)` pairs from `contrast == f'{comp}_vs_{ref}'`."""
    if df_obs.empty or "contrast" not in df_obs.columns:
        return []
    out: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for raw_c in df_obs["contrast"].dropna().astype(str).str.strip().tolist():
        if "_vs_" not in raw_c:
            continue
        # Match against known labels so labels containing underscores split unambiguously
        matched: tuple[str, str] | None = None
        for comp in sorted(avail_labels, key=len, reverse=True):
            pref = f"{comp}_vs_"
            if raw_c.startswith(pref):
                ref = raw_c[len(pref) :]
                if ref in avail_labels:
                    matched = (ref, comp)
                    break
        if matched is None:
            comp, ref = raw_c.split("_vs_", 1)
            if comp.strip() and ref.strip():
                matched = (ref.strip(), comp.strip())
        if matched is not None and matched not in seen:
            seen.add(matched)
            out.append(matched)
    return out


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
    sub_anim_tables: Sequence[pd.DataFrame] = (),
    is_sub_animal: bool = False,
) -> pd.DataFrame | None:
    min_n_v = _safe_manifest_int(manifest_cfg, "minimum_n_for_test", 6)
    seed_v = _safe_manifest_int(manifest_cfg, "seed", 1729)
    inf_v = SubjectInferenceEngine(
        bundle.recordings,
        experimental_design=bundle.experimental_design,
        minimum_n_for_test=min_n_v,
        random_seed=seed_v,
    )
    extra_v = dict(manifest_extra or {})
    overrides = dict(override_anim_tables or {})
    known_groups = list(dict.fromkeys(bundle.recordings["group"].astype(str).str.strip().tolist()))

    # Sub-animal inferential recomputation against matching sub_animal_* summary tables!
    if is_sub_animal:
        obs_cols = set(df_obs.columns)
        if df_obs.empty or not sub_anim_tables:
            return None
        pt_mode_s = _resolve_primary_test_mode(df_obs, manifest_cfg, extra_v)
        custom_ord_s = _resolve_declared_group_order(
            stem,
            df_obs,
            manifest_cfg=manifest_cfg,
            manifest_extra=extra_v,
            known_groups=known_groups,
            allow_effect_name_inference=True,
        )
        try:
            if {"analysis_label", "endpoint", "primary_test", "test_status", "p_value"} <= obs_cols:
                ep_vals = {str(x).strip() for x in df_obs["endpoint"].dropna().tolist() if str(x).strip()}
                obs_labs = {str(x).strip() for x in df_obs["analysis_label"].dropna().tolist() if str(x).strip()}
                if len(ep_vals) == 1:
                    ep_col = next(iter(ep_vals))
                    for cand_sub in sub_anim_tables:
                        if ep_col in cand_sub.columns and "analysis_label" in cand_sub.columns:
                            cand_labs = {str(x).strip() for x in cand_sub["analysis_label"].dropna().tolist()}
                            if cand_labs == obs_labs:
                                return inf_v.compare_groups(
                                    cand_sub, value_column=ep_col, primary_test=pt_mode_s, group_order=custom_ord_s
                                )
            if {"group", "contrast", "endpoint", "n_pairs", "mean_paired_delta", "p_value"} <= obs_cols:
                ep_vals = {str(x).strip() for x in df_obs["endpoint"].dropna().tolist() if str(x).strip()}
                if len(ep_vals) == 1:
                    ep_col = next(iter(ep_vals))
                    paired_pt = _resolve_paired_primary_test(df_obs, manifest_cfg, extra_v)
                    paired_kw = _resolve_paired_contrast_kwargs(
                        df_obs, manifest_cfg, extra_v, str(bundle.experimental_design)
                    )
                    for cand_sub in sub_anim_tables:
                        if ep_col in cand_sub.columns and "analysis_label" in cand_sub.columns:
                            cand_labs = {str(x).strip() for x in cand_sub["analysis_label"].dropna().tolist()}
                            c_pairs = _parse_contrasts_from_obs(df_obs, cand_labs)
                            if c_pairs and all(a in cand_labs and b in cand_labs for a, b in c_pairs):
                                return inf_v.paired_contrasts(
                                    cand_sub, c_pairs, value_column=ep_col, primary_test=paired_pt, **paired_kw
                                )
        except Exception:
            return None
        return None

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
    builtin_pt = _resolve_primary_test_mode(df_obs, manifest_cfg, extra_v, default_mode="auto")

    compare_map: dict[str, tuple[str, str]] = {
        "phase_evoked_statistics": ("animal_phase_evoked_summary", "evoked_response_probability"),
        "phase_evoked_modulation_statistics": ("animal_phase_evoked_summary", "phase_modulation_depth_prob"),
        "phase_evoked_ppc_statistics": ("animal_phase_evoked_summary", "phase_ppc"),
        "lfp_region_band_statistics": ("animal_lfp_region_bands", "band_power_fraction"),
        "lfp_aperiodic_statistics": ("animal_lfp_aperiodic", "aperiodic_exponent"),
        "lfp_aperiodic_region_statistics": ("animal_lfp_aperiodic_by_region", "aperiodic_exponent"),
        "lfp_coupling_statistics": ("animal_lfp_coupling", "coherence"),
        "lfp_wpli_coupling_statistics": ("animal_lfp_coupling", "wpli_debiased"),
        "adaptation_slope_statistics": ("animal_adaptation_slopes", "adaptation_slope_hz_per_trial"),
        "adaptation_time_slope_statistics": ("animal_adaptation_slopes", "adaptation_slope_hz_per_min"),
        "own_last_minus_first_statistics": ("animal_adaptation_slopes", "own_last_minus_first_delta_hz"),
        "kinetics_group_statistics": ("animal_phase_kinetics", "t50_onset_s"),
        "steady_state_delta_statistics": ("animal_phase_kinetics", "steady_state_delta_hz"),
        "spike_field_ppc_statistics": ("animal_spike_field_ppc", "spike_field_ppc"),
    }
    omnibus_map: dict[str, tuple[str, str]] = {
        "group_x_band_omnibus": ("animal_lfp_region_bands", "band_power_fraction"),
        "group_x_trial_omnibus": ("animal_trial_trajectory", "delta_rate_hz"),
        "group_x_phase_omnibus": ("animal_phase_summary", "firing_rate_hz"),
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
                    return inf_v.compare_groups(src, value_column=ep_col, group_order=builtin_order, primary_test=builtin_pt)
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
                    return inf_v.compare_groups(src, value_column=alt_col, group_order=builtin_order, primary_test=builtin_pt)
            return None
        if stem in compare_map:
            anim_stem, val_col = compare_map[stem]
            src = _src_table(anim_stem)
            if src is not None and not src.empty and val_col in src.columns:
                return inf_v.compare_groups(src, value_column=val_col, group_order=builtin_order, primary_test=builtin_pt)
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
                    obs_pt = _resolve_paired_primary_test(df_obs, manifest_cfg, extra_v)
                    paired_kw = _resolve_paired_contrast_kwargs(
                        df_obs, manifest_cfg, extra_v, str(bundle.experimental_design)
                    )
                    return inf_v.paired_contrasts(
                        src, [(tr_labs[0], tr_labs[-1])], value_column="delta_rate_hz", primary_test=obs_pt, **paired_kw
                    )
            return None
        if stem in {"phase_paired_statistics", "paired_phase_contrasts", "burst_rate_statistics"}:
            src = _load_opt_table(out_dir, "animal_phase_summary")
            val_col = "burst_rate_per_min" if stem == "burst_rate_statistics" else "firing_rate_hz"
            if src is not None and not src.empty and not bundle.epochs.empty and val_col in src.columns:
                ph_ord = resolve_ordered_epoch_phases(
                    bundle.epochs,
                    baseline_phase=manifest_cfg.get("baseline_phase"),
                    treatment_phase=manifest_cfg.get("treatment_phase"),
                )
                if len(ph_ord) >= 2:
                    obs_pt = _resolve_paired_primary_test(df_obs, manifest_cfg, extra_v)
                    paired_kw = _resolve_paired_contrast_kwargs(
                        df_obs, manifest_cfg, extra_v, str(bundle.experimental_design)
                    )
                    return inf_v.paired_contrasts(
                        src, [(ph_ord[0], p) for p in ph_ord[1:]], value_column=val_col, primary_test=obs_pt, **paired_kw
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

        obs_cols = set(df_obs.columns)
        if df_obs.empty:
            return None

        def _first_nonempty_df(*dfs: pd.DataFrame | None) -> pd.DataFrame | None:
            for d_cand in dfs:
                if d_cand is not None and not d_cand.empty:
                    return d_cand
            return None

        # Generic fallback 1: custom SubjectInferenceEngine.compare_groups output
        if {"analysis_label", "endpoint", "primary_test", "test_status", "p_value"} <= obs_cols:
            ep_vals = {str(x).strip() for x in df_obs["endpoint"].dropna().tolist() if str(x).strip()}
            obs_labs = {str(x).strip() for x in df_obs["analysis_label"].dropna().tolist() if str(x).strip()}
            if len(ep_vals) == 1:
                ep_col = next(iter(ep_vals))
                pt_mode = _resolve_primary_test_mode(df_obs, manifest_cfg, extra_v)
                custom_order = _resolve_declared_group_order(
                    stem,
                    df_obs,
                    manifest_cfg=manifest_cfg,
                    manifest_extra=extra_v,
                    known_groups=known_groups,
                    allow_effect_name_inference=True,
                )
                if ep_col in {"aperiodic_exponent", "aperiodic_offset", "r_squared"}:
                    ap_reg_ov = overrides.get("animal_lfp_aperiodic_by_region")
                    if (
                        ap_reg_ov is not None
                        and not ap_reg_ov.empty
                        and ep_col in ap_reg_ov.columns
                        and "analysis_label" in ap_reg_ov.columns
                        and obs_labs
                        and obs_labs <= {str(x).strip() for x in ap_reg_ov["analysis_label"].dropna().tolist()}
                    ):
                        return inf_v.compare_groups(
                            ap_reg_ov,
                            value_column=ep_col,
                            primary_test=pt_mode,
                            group_order=custom_order,
                        )
                    ap_ov = overrides.get("animal_lfp_aperiodic")
                    if ap_ov is not None and not ap_ov.empty and ep_col in ap_ov.columns:
                        return inf_v.compare_groups(
                            ap_ov,
                            value_column=ep_col,
                            primary_test=pt_mode,
                            group_order=custom_order,
                        )
                if ep_col in {"band_power_fraction", "covered_band_power_fraction", "band_power", "total_power_1_100"}:
                    bp_override: pd.DataFrame | None = None
                    for ov_k in (
                        "lfp_epoch_band_power_animal",
                        "animal_lfp_bands_only",
                        "animal_lfp_region_bands",
                        "animal_lfp_region_bands_with_unmapped",
                    ):
                        cand_ov = overrides.get(ov_k)
                        if (
                            cand_ov is not None
                            and not cand_ov.empty
                            and ep_col in cand_ov.columns
                            and "analysis_label" in cand_ov.columns
                        ):
                            cand_ov_labs = {str(x).strip() for x in cand_ov["analysis_label"].dropna().tolist()}
                            if obs_labs and obs_labs <= cand_ov_labs:
                                bp_override = cand_ov
                                break
                    if bp_override is None:
                        best_bp_src = _select_best_source_table(df_obs, ep_col, obs_labs, anim_tables)
                        if best_bp_src is None or {str(x).strip() for x in best_bp_src["analysis_label"].dropna().tolist()} != obs_labs:
                            bp_override = _first_nonempty_df(
                                overrides.get("animal_lfp_region_bands"),
                                overrides.get("animal_lfp_bands_only"),
                            )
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
                    cpl_override: pd.DataFrame | None = None
                    for ov_k in (
                        "animal_lfp_coupling_bands_only",
                        "animal_lfp_coupling",
                        "animal_lfp_coupling_with_unmapped",
                    ):
                        cand_ov = overrides.get(ov_k)
                        if (
                            cand_ov is not None
                            and not cand_ov.empty
                            and ep_col in cand_ov.columns
                            and "analysis_label" in cand_ov.columns
                        ):
                            cand_ov_labs = {str(x).strip() for x in cand_ov["analysis_label"].dropna().tolist()}
                            if obs_labs and obs_labs <= cand_ov_labs:
                                cpl_override = cand_ov
                                break
                    if cpl_override is None:
                        best_cp_src = _select_best_source_table(df_obs, ep_col, obs_labs, anim_tables)
                        if best_cp_src is None or {str(x).strip() for x in best_cp_src["analysis_label"].dropna().tolist()} != obs_labs:
                            cpl_override = _first_nonempty_df(
                                overrides.get("animal_lfp_coupling"),
                                overrides.get("animal_lfp_coupling_bands_only"),
                            )
                    if cpl_override is not None and not cpl_override.empty and ep_col in cpl_override.columns:
                        return inf_v.compare_groups(
                            cpl_override,
                            value_column=ep_col,
                            primary_test=pt_mode,
                            group_order=custom_order,
                        )
                if ep_col == "spike_field_ppc":
                    ppc_override = overrides.get("animal_spike_field_ppc")
                    if ppc_override is not None and not ppc_override.empty and ep_col in ppc_override.columns:
                        return inf_v.compare_groups(
                            ppc_override,
                            value_column=ep_col,
                            primary_test=pt_mode,
                            group_order=custom_order,
                        )
                if ep_col in {"evoked_response_probability", "phase_modulation_depth_prob", "phase_ppc", "stimulus_phase_ppc"}:
                    pe_override: pd.DataFrame | None = None
                    for ov_k in ("animal_phase_evoked_summary", "animal_phase_evoked_by_event"):
                        cand_ov = overrides.get(ov_k)
                        if (
                            cand_ov is not None
                            and not cand_ov.empty
                            and ep_col in cand_ov.columns
                            and "analysis_label" in cand_ov.columns
                        ):
                            cand_ov_labs = {str(x).strip() for x in cand_ov["analysis_label"].dropna().tolist()}
                            if obs_labs and obs_labs <= cand_ov_labs:
                                pe_override = cand_ov
                                break
                    if pe_override is None:
                        best_pe_src = _select_best_source_table(df_obs, ep_col, obs_labs, anim_tables)
                        if best_pe_src is None or {str(x).strip() for x in best_pe_src["analysis_label"].dropna().tolist()} != obs_labs:
                            pe_override = _first_nonempty_df(
                                overrides.get("animal_phase_evoked_summary"),
                                overrides.get("animal_phase_evoked_by_event"),
                            )
                    if pe_override is not None and not pe_override.empty and ep_col in pe_override.columns:
                        return inf_v.compare_groups(
                            pe_override,
                            value_column=ep_col,
                            primary_test=pt_mode,
                            group_order=custom_order,
                        )
                best_cand = _select_best_source_table(df_obs, ep_col, obs_labs, anim_tables)
                if best_cand is not None:
                    cand_labs = {str(x).strip() for x in best_cand["analysis_label"].dropna().tolist()}
                    if cand_labs == obs_labs:
                        return inf_v.compare_groups(
                            best_cand, value_column=ep_col, primary_test=pt_mode, group_order=custom_order
                        )
            elif len(ep_vals) > 1:
                pt_mode = _resolve_primary_test_mode(df_obs, manifest_cfg, extra_v)
                custom_order = _resolve_declared_group_order(
                    stem,
                    df_obs,
                    manifest_cfg=manifest_cfg,
                    manifest_extra=extra_v,
                    known_groups=known_groups,
                    allow_effect_name_inference=True,
                )
                parts_me: list[pd.DataFrame] = []
                all_ep_matched = True
                for ep_col, sub_ep in df_obs.groupby("endpoint", sort=False):
                    ep_s = str(ep_col).strip()
                    sub_labs = {str(x).strip() for x in sub_ep["analysis_label"].dropna().tolist() if str(x).strip()}
                    best_c = _select_best_source_table(sub_ep, ep_s, sub_labs, anim_tables)
                    if best_c is None or {str(x).strip() for x in best_c["analysis_label"].dropna().tolist()} != sub_labs:
                        all_ep_matched = False
                        break
                    parts_me.append(
                        inf_v.compare_groups(best_c, value_column=ep_s, primary_test=pt_mode, group_order=custom_order)
                    )
                if all_ep_matched and parts_me:
                    return pd.concat(parts_me, ignore_index=True)

        # Generic fallback 2: custom SubjectInferenceEngine.paired_contrasts output
        if {"group", "contrast", "endpoint", "n_pairs", "mean_paired_delta", "p_value"} <= obs_cols and "analysis_label" not in obs_cols:
            ep_vals = {str(x).strip() for x in df_obs["endpoint"].dropna().tolist() if str(x).strip()}
            if len(ep_vals) == 1:
                ep_col = next(iter(ep_vals))
                paired_pt = _resolve_paired_primary_test(df_obs, manifest_cfg, extra_v)
                paired_kw = _resolve_paired_contrast_kwargs(
                    df_obs, manifest_cfg, extra_v, str(bundle.experimental_design)
                )
                for cand_anim in anim_tables:
                    if ep_col in cand_anim.columns and "analysis_label" in cand_anim.columns:
                        cand_labs = {str(x).strip() for x in cand_anim["analysis_label"].dropna().tolist()}
                        c_pairs = _parse_contrasts_from_obs(df_obs, cand_labs)
                        if c_pairs and all(a in cand_labs and b in cand_labs for a, b in c_pairs):
                            return inf_v.paired_contrasts(
                                cand_anim, c_pairs, value_column=ep_col, primary_test=paired_pt, **paired_kw
                            )

        # Generic fallback 3: custom SubjectInferenceEngine.difference_in_differences output
        if (
            {"pre_label", "post_label", "endpoint", "p_value"} <= obs_cols
            and bool({"did_mean", "did_effect"} & obs_cols)
            and len(df_obs) == 1
        ):
            r0 = df_obs.iloc[0]
            ep_col = str(r0["endpoint"]).strip()
            pre_l = str(r0["pre_label"]).strip()
            post_l = str(r0["post_label"]).strip()
            v_arm = str(r0.get("vehicle_arm") or manifest_cfg.get("vehicle_arm") or "").strip()
            t_arm = str(r0.get("treatment_arm") or manifest_cfg.get("treatment_arm") or "").strip()
            if ep_col and pre_l and post_l and v_arm and t_arm:
                for cand_anim in anim_tables:
                    if ep_col in cand_anim.columns and "analysis_label" in cand_anim.columns:
                        cand_labs = {str(x).strip() for x in cand_anim["analysis_label"].dropna().tolist()}
                        if {pre_l, post_l} <= cand_labs:
                            return inf_v.difference_in_differences(
                                cand_anim,
                                pre_label=pre_l,
                                post_label=post_l,
                                value_column=ep_col,
                                vehicle_arm=v_arm,
                                treatment_arm=t_arm,
                            )

        # Generic fallback 4: custom SubjectInferenceEngine.repeated_factor_omnibus output
        if (
            {"endpoint", "n_levels", "primary_test", "statistic", "p_value"} <= obs_cols
            and "analysis_label" not in obs_cols
            and len(df_obs) == 1
        ):
            r0 = df_obs.iloc[0]
            ep_col = str(r0["endpoint"]).strip()
            exp_n_lev = int(pd.to_numeric(pd.Series([r0["n_levels"]]), errors="coerce").iloc[0])
            for cand_anim in anim_tables:
                if ep_col in cand_anim.columns and "analysis_label" in cand_anim.columns:
                    if int(cand_anim["analysis_label"].nunique()) == exp_n_lev:
                        return inf_v.repeated_factor_omnibus(cand_anim, value_column=ep_col)
    except Exception:
        return None
    return None


def _select_best_source_table(
    df_obs: pd.DataFrame,
    ep_col: str,
    req_labs: set[str],
    src_tables: Sequence[pd.DataFrame],
) -> pd.DataFrame | None:
    """Disambiguate candidate summary tables by matching labels and observed group means."""
    cands: list[pd.DataFrame] = []
    for st in src_tables:
        if {"inference_unit_id", "group", "analysis_label", ep_col} <= set(st.columns):
            st_labs = {str(x).strip() for x in st["analysis_label"].dropna().tolist()}
            if req_labs and req_labs <= st_labs:
                cands.append(st)
    if len(cands) <= 1:
        return cands[0] if cands else None
    obs_cols = set(df_obs.columns)
    mean_cols = [c for c in obs_cols if c.startswith("mean_")]
    if not mean_cols or "analysis_label" not in obs_cols:
        return cands[0]
    best_st = cands[0]
    best_err = float("inf")
    for st in cands:
        err_sum = 0.0
        n_chk = 0
        for r in df_obs.itertuples(index=False):
            lab = str(getattr(r, "analysis_label", "")).strip()
            sub = st.loc[st["analysis_label"].astype(str).str.strip() == lab]
            for mc in mean_cols:
                g_nm = mc[5:]
                rep_m = float(pd.to_numeric(pd.Series([getattr(r, mc)]), errors="coerce").iloc[0])
                vals = pd.to_numeric(sub.loc[sub["group"].astype(str).str.strip() == g_nm, ep_col], errors="coerce").dropna().to_numpy(float)
                if np.isfinite(rep_m) and vals.size:
                    err_sum += abs(rep_m - float(np.mean(vals)))
                    n_chk += 1
        score = err_sum / max(1, n_chk) if n_chk else float("inf")
        if score < best_err:
            best_err = score
            best_st = st
    return best_st


def _independent_exact_mwu_p(a1: np.ndarray, a2: np.ndarray) -> float:
    """Independent two-sided exact Mann-Whitney U permutation p-value (pure scale-relative tie snapping)."""
    v1 = np.asarray(a1, dtype=float)
    v2 = np.asarray(a2, dtype=float)
    n1, n2 = int(v1.size), int(v2.size)
    if n1 == 0 or n2 == 0:
        return float("nan")
    comb_raw = np.concatenate([v1, v2])
    max_abs = float(np.max(np.abs(comb_raw))) if comb_raw.size else 0.0
    tol = 1.0e-12 * max_abs if max_abs > 0.0 else 0.0
    if float(np.ptp(comb_raw)) <= tol:
        return float("nan")
    comb = _snap_near_ties(comb_raw, tol)
    if float(np.ptp(comb)) <= tol:
        return float("nan")
    ranks = sp_stats.rankdata(comb, method="average")
    if math.comb(n1 + n2, n1) <= 5000:
        obs_sum = float(np.sum(ranks[:n1]))
        exp_sum = float(n1 * (n1 + n2 + 1) / 2.0)
        obs_dev = abs(obs_sum - exp_sum)
        tot = 0
        ge = 0
        for idxs in combinations(range(n1 + n2), n1):
            tot += 1
            if abs(float(np.sum(ranks[list(idxs)])) - exp_sum) >= obs_dev - 1e-12:
                ge += 1
        return float(ge / max(1, tot))
    return float(sp_stats.mannwhitneyu(comb[n1:], comb[:n1], alternative="two-sided").pvalue)


def _independent_exact_wilcoxon_p(diffs: np.ndarray, *, tol: float | None = None) -> float:
    """Independent two-sided exact Wilcoxon signed-rank p-value (pure scale-relative zero & tie snapping)."""
    d = np.asarray(diffs, dtype=float)
    d = d[np.isfinite(d)]
    if d.size == 0:
        return float("nan")
    max_abs_d = float(np.max(np.abs(d)))
    eff_tol = (
        float(tol)
        if (tol is not None and np.isfinite(tol) and tol >= 0.0)
        else (1.0e-12 * max_abs_d if max_abs_d > 0.0 else 0.0)
    )
    nz = d[np.abs(d) > eff_tol]
    n = int(nz.size)
    if n == 0:
        return float("nan")
    abs_nz_raw = np.abs(nz)
    nz_scale = float(np.max(abs_nz_raw)) if abs_nz_raw.size else 0.0
    nz_tie_tol = 1.0e-12 * nz_scale if nz_scale > 0.0 else 0.0
    abs_nz = _snap_near_ties(abs_nz_raw, nz_tie_tol)
    snapped_nz = np.copysign(abs_nz, nz)
    if n <= 15:
        ranks = sp_stats.rankdata(abs_nz, method="average")
        total_r = float(np.sum(ranks))
        obs_pos = float(np.sum(ranks[snapped_nz > 0.0]))
        obs_dev = abs(obs_pos - 0.5 * total_r)
        n_states = 1 << n
        # Vectorized bitmask enumeration for n <= 15 (max 32768 states)
        bits = ((np.arange(n_states, dtype=np.uint32)[:, None] >> np.arange(n, dtype=np.uint32)) & 1).astype(float)
        pos_sums = bits @ ranks
        ge = int(np.count_nonzero(np.abs(pos_sums - 0.5 * total_r) >= obs_dev - 1e-12))
        return float(ge / float(n_states))
    return float(sp_stats.wilcoxon(snapped_nz, alternative="two-sided").pvalue)


def _friedman_reference(matrix: np.ndarray) -> tuple[float, float, str]:
    """Independent lattice convolution, including permutation multiplicities of ties."""
    n, k = matrix.shape
    if k == 3 and n <= 20:
        # At most 6**20 outcomes, exactly representable in signed int64.
        counts = np.ones((1, 1), dtype=np.int64)
        for row in matrix:
            step = np.asarray(2 * sp_stats.rankdata(row) - 2, dtype=int)
            m = counts.shape[0]
            convolved = np.zeros((m + 4, m + 4), dtype=np.int64)
            for x, y, _ in permutations(step):
                convolved[x:x+m, y:y+m] += counts
            counts = convolved
        x, y = np.indices(counts.shape) - 2*n
        scores = x**2 + y**2 + (x+y)**2
        ranks = sp_stats.rankdata(matrix, axis=1).sum(axis=0)
        observed = round(float(np.sum((2*ranks - 4*n)**2)))
        peak = np.max(scores[counts > 0])
        return (float(counts[scores >= observed].sum() / 6**n),
                float(counts[scores == peak].sum() / 6**n), "exact_permutation")
    observed = sp_stats.friedmanchisquare(*matrix.T)
    extreme = sp_stats.friedmanchisquare(*np.sort(matrix, axis=1).T)
    return float(observed.pvalue), float(extreme.pvalue), "chi_square"


def _verify_independent_math_invariants(
    df_obs: pd.DataFrame,
    src_tables: Sequence[pd.DataFrame],
) -> list[str]:
    """Independent mathematical sanity cross-check (without calling `SubjectInferenceEngine`).

    1. Verifies BH-FDR formula/monotonicity directly on `(p_value, fdr_q_value)` (grouped by
       endpoint and arm where appropriate).
    2. Independently verifies `welch_t`, `paired_t`, `mannwhitney_u`, `wilcoxon_paired`,
       `one_way_anova`, `kruskal_wallis`, `friedman_repeated`, and `difference_in_differences`
       p-values directly via SciPy / exact combinatorics against source summary tables.
    """
    errs: list[str] = []
    if df_obs is None or df_obs.empty:
        return errs
    cols = set(df_obs.columns)

    # 1. Independent BH-FDR cross-check per coherent hypothesis family
    is_full_family = ({"endpoint", "primary_test", "test_status"} <= cols) or (
        len(df_obs) >= 2 and not bool({"unit_key", "unit_id", "channel_id", "recording_id"} & cols)
    )
    if {"p_value", "fdr_q_value"} <= cols and is_full_family:
        def _bh_matches(fdf_chk: pd.DataFrame) -> bool:
            return _bh_matches_df(fdf_chk)

        ep_slices = (
            [grp for _, grp in df_obs.groupby("endpoint", sort=False)]
            if ("endpoint" in cols and df_obs["endpoint"].nunique(dropna=False) > 1)
            else [df_obs]
        )
        for ep_df in ep_slices:
            if {"group", "contrast"} <= cols and ep_df["group"].nunique(dropna=False) > 1:
                within_ok = all(_bh_matches(g_df) for _, g_df in ep_df.groupby("group", sort=False))
                global_ok = _bh_matches(ep_df)
                if not within_ok and not global_ok:
                    errs.append("independent BH-FDR mismatch on paired contrasts (neither within-group nor global BH matches)")
                    break
            elif not _bh_matches(ep_df):
                pv = pd.to_numeric(ep_df["p_value"], errors="coerce").to_numpy(float)
                qv = pd.to_numeric(ep_df["fdr_q_value"], errors="coerce").to_numpy(float)
                p_fin_m = np.isfinite(pv)
                q_fin_m = np.isfinite(qv)
                if not np.array_equal(p_fin_m, q_fin_m):
                    errs.append(
                        "independent BH-FDR mismatch: p_value and fdr_q_value finiteness masks diverge "
                        "(partial NaN fdr_q_value or finite q on NaN p)"
                    )
                    break
                fin = p_fin_m & q_fin_m
                order = np.argsort(pv[fin], kind="mergesort")
                m = int(np.count_nonzero(fin))
                raw_bh = pv[fin][order] * float(m) / np.arange(1, m + 1, dtype=float)
                exp_bh = np.clip(np.minimum.accumulate(raw_bh[::-1])[::-1], 0.0, 1.0)
                errs.append(
                    f"independent BH-FDR mismatch: reported q={np.round(qv[fin][order][:4], 5).tolist()} "
                    f"!= exact BH {np.round(exp_bh[:4], 5).tolist()}"
                )
                break

    # 2. Independent SciPy/combinatorial cross-check on compare_groups tables
    if {"analysis_label", "endpoint", "primary_test", "test_status", "p_value"} <= cols and src_tables:
        for ep_col, sub_obs in df_obs.groupby("endpoint", sort=False):
            ep_str = str(ep_col).strip()
            if not ep_str:
                continue
            obs_labs = {str(x).strip() for x in sub_obs["analysis_label"].dropna().tolist() if str(x).strip()}
            matched_src = _select_best_source_table(sub_obs, ep_str, obs_labs, src_tables)
            if matched_src is None:
                continue
            for r in sub_obs.itertuples(index=False):
                st_str = str(getattr(r, "test_status", "") or "").strip().lower()
                pt_str = str(getattr(r, "primary_test", "") or "").strip().lower()
                if not st_str.startswith("tested"):
                    continue
                lab = str(getattr(r, "analysis_label", "")).strip()
                rep_p = float(pd.to_numeric(pd.Series([getattr(r, "p_value")]), errors="coerce").iloc[0])
                if not np.isfinite(rep_p):
                    continue
                sub = matched_src.loc[matched_src["analysis_label"].astype(str).str.strip() == lab]
                grps = list(dict.fromkeys(sub["group"].astype(str).str.strip()))
                tested_grps = [
                    c[2:]
                    for c in df_obs.columns
                    if c.startswith("n_") and f"mean_{c[2:]}" in cols and c[2:] in set(grps)
                ]
                if len(tested_grps) >= 2:
                    grps = tested_grps
                if pt_str in {"welch_t", "mannwhitney_u", "paired_t", "wilcoxon_paired"} and len(grps) == 2:
                    if pt_str in {"welch_t", "mannwhitney_u"}:
                        a1 = pd.to_numeric(sub.loc[sub["group"].astype(str).str.strip() == grps[0], ep_str], errors="coerce").dropna().to_numpy(float)
                        a2 = pd.to_numeric(sub.loc[sub["group"].astype(str).str.strip() == grps[1], ep_str], errors="coerce").dropna().to_numpy(float)
                        scale_w = float(np.max(np.abs(np.concatenate([a1, a2])))) if (a1.size or a2.size) else 0.0
                        tol_w = 1.0e-12 * scale_w if scale_w > 0.0 else 0.0
                        if pt_str == "welch_t" and a1.size >= 2 and a2.size >= 2 and (np.std(a1, ddof=1) > tol_w or np.std(a2, ddof=1) > tol_w):
                            _, p_ind = sp_stats.ttest_ind(a2, a1, equal_var=False)
                            if np.isfinite(p_ind) and not np.isclose(rep_p, float(p_ind), rtol=1e-3, atol=1e-4):
                                errs.append(f"{lab}: independent Welch-t p={float(p_ind):.6g} != reported {rep_p:.6g}")
                                break
                        elif pt_str == "mannwhitney_u" and a1.size >= 1 and a2.size >= 1:
                            p_mw = _independent_exact_mwu_p(a1, a2)
                            if np.isfinite(p_mw) and not np.isclose(rep_p, p_mw, rtol=1e-2, atol=1e-3):
                                errs.append(f"{lab}: independent Mann-Whitney U p={p_mw:.6g} != reported {rep_p:.6g}")
                                break
                    else:
                        piv = sub.assign(_v=pd.to_numeric(sub[ep_str], errors="coerce")).pivot_table(
                            index="inference_unit_id", columns="group", values="_v", aggfunc="mean"
                        )
                        if grps[0] in piv.columns and grps[1] in piv.columns:
                            both = piv[[grps[0], grps[1]]].dropna()
                            v0_b = both[grps[0]].to_numpy(float)
                            v1_b = both[grps[1]].to_numpy(float)
                            raw_diffs = v1_b - v0_b
                            diffs = np.where(
                                np.abs(raw_diffs) <= 1.0e-12 * (np.abs(v1_b) + np.abs(v0_b)),
                                0.0,
                                raw_diffs,
                            )
                            scale_b = float(np.max(np.abs(np.concatenate([v0_b, v1_b])))) if diffs.size else 0.0
                            tol_b = 1.0e-12 * scale_b if scale_b > 0.0 else 0.0
                            if pt_str == "paired_t" and diffs.size >= 2 and np.std(diffs, ddof=1) > tol_b:
                                _, p_rel = sp_stats.ttest_rel(v1_b, v0_b)
                                if np.isfinite(p_rel) and not np.isclose(rep_p, float(p_rel), rtol=1e-3, atol=1e-4):
                                    errs.append(f"{lab}: independent paired-t p={float(p_rel):.6g} != reported {rep_p:.6g}")
                                    break
                            elif pt_str == "wilcoxon_paired" and diffs.size >= 1:
                                p_wx = _independent_exact_wilcoxon_p(diffs, tol=tol_b)
                                if np.isfinite(p_wx) and not np.isclose(rep_p, p_wx, rtol=1e-2, atol=1e-3):
                                    errs.append(f"{lab}: independent Wilcoxon signed-rank p={p_wx:.6g} != reported {rep_p:.6g}")
                                    break
                elif pt_str in {"one_way_anova", "kruskal_wallis", "friedman_repeated"} and len(grps) >= 3:
                    if pt_str == "friedman_repeated":
                        piv = sub.assign(_v=pd.to_numeric(sub[ep_str], errors="coerce")).pivot_table(
                            index="inference_unit_id", columns="group", values="_v", aggfunc="mean"
                        ).reindex(columns=grps).dropna()
                        if len(piv) >= 2:
                            mat_f = piv[grps].to_numpy(float)
                            max_abs_f = float(np.max(np.abs(mat_f))) if mat_f.size else 0.0
                            tol_f = 1.0e-12 * max_abs_f if max_abs_f > 0.0 else 0.0
                            mat_fs = np.empty_like(mat_f)
                            all_const_f = True
                            for ri in range(mat_f.shape[0]):
                                row_s = _snap_near_ties(mat_f[ri, :], tol_f)
                                mat_fs[ri, :] = row_s
                                if float(np.ptp(row_s)) > tol_f:
                                    all_const_f = False
                            if all_const_f:
                                p_fr = float("nan")
                            else:
                                try:
                                    p_fr, smallest, method = _friedman_reference(mat_fs)
                                    if str(getattr(r, "friedman_method", "")) != method:
                                        errs.append(f"{lab}: expected Friedman method {method}")
                                    try:
                                        reported_min = float(getattr(r, "min_achievable_p_value", np.nan))
                                    except (TypeError, ValueError, OverflowError):
                                        reported_min = np.nan
                                    if not np.isclose(reported_min, smallest, rtol=1e-8, atol=1e-15):
                                        errs.append(f"{lab}: Friedman attainable minimum should be {smallest:.8g}")
                                except ValueError:
                                    p_fr = float("nan")
                            if np.isfinite(p_fr) and not np.isclose(rep_p, p_fr, rtol=1e-7, atol=1e-15):
                                errs.append(f"{lab}: independent Friedman p={p_fr:.6g} != reported {rep_p:.6g}")
                                break
                    else:
                        arrs = [
                            pd.to_numeric(sub.loc[sub["group"].astype(str).str.strip() == g, ep_str], errors="coerce").dropna().to_numpy(float)
                            for g in grps
                        ]
                        if all(a.size >= 2 for a in arrs):
                            try:
                                if pt_str == "one_way_anova":
                                    p_mg = float(sp_stats.f_oneway(*arrs).pvalue)
                                else:
                                    pooled_kw = np.concatenate(arrs)
                                    max_abs_kw = float(np.max(np.abs(pooled_kw))) if pooled_kw.size else 0.0
                                    tol_kw = 1.0e-12 * max_abs_kw if max_abs_kw > 0.0 else 0.0
                                    if float(np.ptp(pooled_kw)) <= tol_kw:
                                        p_mg = float("nan")
                                    else:
                                        pooled_s = _snap_near_ties(pooled_kw, tol_kw)
                                        if float(np.ptp(pooled_s)) <= tol_kw:
                                            p_mg = float("nan")
                                        else:
                                            s_arrs: list[np.ndarray] = []
                                            pos_k = 0
                                            for a_k in arrs:
                                                s_arrs.append(pooled_s[pos_k : pos_k + a_k.size])
                                                pos_k += a_k.size
                                            p_mg = float(sp_stats.kruskal(*s_arrs).pvalue)
                            except ValueError:
                                p_mg = float("nan")
                            if np.isfinite(p_mg) and not np.isclose(rep_p, p_mg, rtol=1e-3, atol=1e-4):
                                errs.append(f"{lab}: independent {pt_str} p={p_mg:.6g} != reported {rep_p:.6g}")
                                break

    # 3. Independent SciPy cross-check on difference_in_differences tables
    if (
        {"pre_label", "post_label", "endpoint", "test_status", "p_value"} <= cols
        and bool({"did_mean", "did_effect"} & cols)
        and src_tables
    ):
        for r in df_obs.itertuples(index=False):
            st_str = str(getattr(r, "test_status", "") or "").strip().lower()
            if not st_str.startswith("tested"):
                continue
            ep_str = str(getattr(r, "endpoint", "")).strip()
            pre_l = str(getattr(r, "pre_label", "")).strip()
            post_l = str(getattr(r, "post_label", "")).strip()
            v_arm = str(getattr(r, "vehicle_arm", "") or "").strip()
            t_arm = str(getattr(r, "treatment_arm", "") or "").strip()
            rep_p = float(pd.to_numeric(pd.Series([getattr(r, "p_value")]), errors="coerce").iloc[0])
            if not (ep_str and pre_l and post_l and v_arm and t_arm and np.isfinite(rep_p)):
                continue
            matched_src = _select_best_source_table(df_obs, ep_str, {pre_l, post_l}, src_tables)
            if matched_src is None:
                continue
            sub_v = matched_src.loc[matched_src["group"].astype(str).str.strip() == v_arm]
            sub_t = matched_src.loc[matched_src["group"].astype(str).str.strip() == t_arm]
            piv_v = sub_v.assign(_v=pd.to_numeric(sub_v[ep_str], errors="coerce")).pivot_table(
                index="inference_unit_id", columns="analysis_label", values="_v", aggfunc="mean"
            )
            piv_t = sub_t.assign(_v=pd.to_numeric(sub_t[ep_str], errors="coerce")).pivot_table(
                index="inference_unit_id", columns="analysis_label", values="_v", aggfunc="mean"
            )
            if {pre_l, post_l} <= set(piv_v.columns) and {pre_l, post_l} <= set(piv_t.columns):
                dv = (piv_v[post_l] - piv_v[pre_l]).dropna()
                dt = (piv_t[post_l] - piv_t[pre_l]).dropna()
                if "paired" in st_str:
                    shared = sorted(set(dv.index) & set(dt.index))
                    if len(shared) >= 2:
                        did_d = (dt.loc[shared] - dv.loc[shared]).to_numpy(float)
                        scale_did = float(np.max(np.abs(did_d))) if did_d.size else 0.0
                        tol_did = 1.0e-12 * scale_did if scale_did > 0.0 else 0.0
                        if np.std(did_d, ddof=1) > tol_did:
                            _, p_did = sp_stats.ttest_1samp(did_d, popmean=0.0)
                            if np.isfinite(p_did) and not np.isclose(rep_p, float(p_did), rtol=1e-3, atol=1e-4):
                                errs.append(f"DiD paired p={float(p_did):.6g} != reported {rep_p:.6g}")
                                break
                elif len(dv) >= 2 and len(dt) >= 2:
                    dv_a = dv.to_numpy(float)
                    dt_a = dt.to_numpy(float)
                    scale_did = float(np.max(np.abs(np.concatenate([dv_a, dt_a]))))
                    tol_did = 1.0e-12 * scale_did if scale_did > 0.0 else 0.0
                    if np.std(dv_a, ddof=1) > tol_did or np.std(dt_a, ddof=1) > tol_did:
                        _, p_did = sp_stats.ttest_ind(dt_a, dv_a, equal_var=False)
                        if np.isfinite(p_did) and not np.isclose(rep_p, float(p_did), rtol=1e-3, atol=1e-4):
                            errs.append(f"DiD Welch p={float(p_did):.6g} != reported {rep_p:.6g}")
                            break
    return errs
