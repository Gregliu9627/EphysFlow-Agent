#!/usr/bin/env python3
"""Playbook 2: Multi-Scale Sliding-Window Phase / Pharmacology Dynamics & Kinetics.

Tiles declared recording epochs (`bundle.epochs`) into mask-audited sliding
windows via `ExposureClock.build_sliding_windows`, computes complete zero-preserving
SUA (or optional MUA fallback) rates using per-unit `mask_key`, extracts `t50_onset_s`,
`steady_state_rate_hz`, `steady_state_delta_hz`, `plateau_iqr_hz`, `peak_delta_hz`,
and `t_peak_s` per unit and per animal (`SubjectInferenceEngine`), and optionally
runs Time-Matched Vehicle DiD.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from ephysflow.downstream import (
    CustomAnalysisWriter,
    ExposureClock,
    SubjectInferenceEngine,
    load_canonical_bundle,
    resolve_ordered_epoch_phases,
    trial_label_sort_key,
    validate_min_valid_fraction,
)

try:
    from ._common import resolve_entity_trains as _resolve_entity_trains
except ImportError:
    from _common import resolve_entity_trains as _resolve_entity_trains  # type: ignore[no-redef]

_LEGACY_OWNED_FILES: tuple[str, ...] = (
    "recording_sua_coverage.parquet",
    "recording_sua_coverage.csv",
    "unit_sliding_window_rates.parquet",
    "unit_sliding_window_rates.csv",
    "animal_sliding_timecourse.parquet",
    "animal_sliding_timecourse.csv",
    "unit_phase_summary.parquet",
    "unit_phase_summary.csv",
    "animal_phase_summary.parquet",
    "animal_phase_summary.csv",
    "phase_paired_statistics.parquet",
    "phase_paired_statistics.csv",
    "unit_phase_kinetics.parquet",
    "unit_phase_kinetics.csv",
    "animal_phase_kinetics.parquet",
    "animal_phase_kinetics.csv",
    "kinetics_group_statistics.parquet",
    "kinetics_group_statistics.csv",
    "steady_state_delta_statistics.parquet",
    "steady_state_delta_statistics.csv",
    "vehicle_did_statistics.parquet",
    "vehicle_did_statistics.csv",
    "figures/phase_sliding_dynamics.png",
    "figures/phase_sliding_dynamics.svg",
)


def _weighted_mean_finite(vals: np.ndarray, weights: np.ndarray | None = None) -> float:
    v = np.asarray(vals, dtype=float)
    fin = np.isfinite(v)
    if not np.any(fin):
        return float("nan")
    if weights is not None:
        w = np.asarray(weights, dtype=float)
        ok = fin & np.isfinite(w) & (w > 0.0)
        if np.any(ok):
            return float(np.sum(v[ok] * w[ok]) / np.sum(w[ok]))
    return float(np.mean(v[fin]))


def _interp_crossing_time(t_rel: np.ndarray, deltas: np.ndarray, target: float, positive: bool) -> float:
    crossed = (
        np.flatnonzero(np.isfinite(deltas) & (deltas >= target))
        if positive
        else np.flatnonzero(np.isfinite(deltas) & (deltas <= target))
    )
    if not crossed.size:
        return float("nan")
    idx = int(crossed[0])
    if idx >= 1 and np.isfinite(deltas[idx - 1]) and np.isfinite(deltas[idx]):
        d0 = float(deltas[idx - 1])
        d1 = float(deltas[idx])
        opposite = (d0 < target) if positive else (d0 > target)
        denom = d1 - d0
        if opposite and abs(denom) > 1e-12:
            frac = float(np.clip((target - d0) / denom, 0.0, 1.0))
            return float(max(0.0, float(t_rel[idx - 1]) + frac * float(t_rel[idx] - t_rel[idx - 1])))
    return float(max(0.0, t_rel[idx]))


def _compute_unit_kinetics(grp: pd.DataFrame, baseline_phase: str, treatment_phase: str) -> dict[str, Any]:
    ordered = grp.sort_values("start_s")
    base = ordered.loc[ordered["phase"].astype(str) == str(baseline_phase)]
    trt = ordered.loc[ordered["phase"].astype(str) == str(treatment_phase)]

    base_rates = pd.to_numeric(base["firing_rate_hz"], errors="coerce").to_numpy(float)
    base_w = (
        pd.to_numeric(base["valid_duration_s"], errors="coerce").to_numpy(float)
        if "valid_duration_s" in base.columns
        else None
    )
    base_mean = _weighted_mean_finite(base_rates, base_w)
    if trt.empty:
        return {
            "baseline_mean_rate_hz": base_mean,
            "steady_state_rate_hz": np.nan,
            "steady_state_delta_hz": np.nan,
            "t50_onset_s": np.nan,
            "t50_peak_onset_s": np.nan,
            "plateau_iqr_hz": np.nan,
            "peak_delta_hz": np.nan,
            "t_peak_s": np.nan,
        }

    t_starts = trt["start_s"].to_numpy(float)
    t_stops = trt["stop_s"].to_numpy(float)
    t_onset = float(np.min(t_starts))
    t_rel = (0.5 * (t_starts + t_stops)) - t_onset
    r_trt = pd.to_numeric(trt["firing_rate_hz"], errors="coerce").to_numpy(float)
    w_trt = (
        pd.to_numeric(trt["valid_duration_s"], errors="coerce").to_numpy(float)
        if "valid_duration_s" in trt.columns
        else None
    )
    n_t = len(r_trt)

    # Unified tail window slice for BOTH steady_state_rate_hz and plateau_iqr_hz!
    tail_k = min(n_t, max(2, n_t // 3)) if n_t >= 2 else n_t
    tail_idx = max(0, n_t - tail_k)
    ss_vals = r_trt[tail_idx:] if tail_k > 0 else np.empty(0, dtype=float)
    ss_w = w_trt[tail_idx:] if (w_trt is not None and tail_k > 0) else None
    tail_fin = ss_vals[np.isfinite(ss_vals)]

    ss_rate = _weighted_mean_finite(ss_vals, ss_w)
    ss_delta = float(ss_rate - base_mean) if (np.isfinite(ss_rate) and np.isfinite(base_mean)) else np.nan
    plateau_iqr = (
        float(np.percentile(tail_fin, 75) - np.percentile(tail_fin, 25))
        if tail_fin.size >= 2
        else np.nan
    )

    # Dynamic odd median filter width: 3 when non-overlapping (window_s <= step_s), and scales
    # with overlap factor `ceil(window_s / step_s)` when overlapping windows smear a 1-window spike
    # across multiple adjacent steps!
    k_med = 3
    if n_t >= 3:
        win_w = float(np.median(t_stops - t_starts))
        diffs_st = np.diff(t_starts)
        pos_steps = diffs_st[np.isfinite(diffs_st) & (diffs_st > 1e-9)]
        if pos_steps.size > 0 and np.isfinite(win_w):
            step_w = float(np.median(pos_steps))
            if win_w > step_w + 1e-6:
                k_req = max(3, 2 * int(math.ceil(win_w / step_w)) + 1)
                max_odd = n_t if (n_t % 2 == 1) else max(3, n_t - 1)
                k_med = min(max_odd, k_req)
    half_k = k_med // 2
    fin_trt_idx = np.flatnonzero(np.isfinite(r_trt))
    use_smoothed = bool(n_t >= k_med and fin_trt_idx.size >= k_med)
    if use_smoothed:
        r_eff = np.full(n_t, np.nan, dtype=float)
        first_fin = float(r_trt[fin_trt_idx[0]])
        last_fin = float(r_trt[fin_trt_idx[-1]])
        padded = np.concatenate(
            [
                np.full(half_k, first_fin, dtype=float),
                r_trt,
                np.full(half_k, last_fin, dtype=float),
            ]
        )
        for wi in range(n_t):
            if not np.isfinite(r_trt[wi]):
                continue
            seg_w = padded[wi : wi + k_med]
            seg_fin = seg_w[np.isfinite(seg_w)]
            if seg_fin.size > 0:
                r_eff[wi] = float(np.median(seg_fin))
    else:
        r_eff = r_trt.copy()

    t50 = np.nan
    if np.isfinite(ss_delta) and abs(ss_delta) >= 0.05 and np.isfinite(base_mean):
        t50 = _interp_crossing_time(t_rel, r_eff - base_mean, 0.5 * ss_delta, ss_delta > 0.0)

    peak_delta = np.nan
    t_peak = np.nan
    t50_peak = np.nan
    if np.isfinite(base_mean):
        deltas_pk = r_eff - base_mean
        fin_pk = np.flatnonzero(np.isfinite(deltas_pk))
        if fin_pk.size > 0:
            best_i = int(fin_pk[int(np.argmax(np.abs(deltas_pk[fin_pk])))])
            peak_delta = float(deltas_pk[best_i])
            t_peak = float(max(0.0, t_rel[best_i]))
            if np.isfinite(peak_delta) and abs(peak_delta) >= 0.05:
                t50_peak = _interp_crossing_time(t_rel, deltas_pk, 0.5 * peak_delta, peak_delta > 0.0)

    return {
        "baseline_mean_rate_hz": base_mean,
        "steady_state_rate_hz": ss_rate,
        "steady_state_delta_hz": ss_delta,
        "t50_onset_s": t50,
        "t50_peak_onset_s": t50_peak,
        "plateau_iqr_hz": plateau_iqr,
        "peak_delta_hz": peak_delta,
        "t_peak_s": t_peak,
    }


def _save_sliding_figure(writer: CustomAnalysisWriter, animal_bins: pd.DataFrame) -> list[str]:
    if animal_bins.empty:
        return []
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = list(dict.fromkeys(animal_bins["group"].astype(str)))
    palette = ["#2563eb", "#dc2626", "#059669", "#d97706"]
    labels = list(dict.fromkeys(animal_bins["analysis_label"].astype(str)))
    x_map = {lab: i for i, lab in enumerate(labels)}

    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=180)
    try:
        for gi, grp in enumerate(groups):
            color = palette[gi % len(palette)]
            sub = animal_bins.loc[animal_bins["group"].astype(str) == grp]
            gx, meds = [], []
            for lab in labels:
                vals = pd.to_numeric(
                    sub.loc[sub["analysis_label"].astype(str) == lab, "firing_rate_hz"], errors="coerce"
                ).dropna().to_numpy(float)
                if vals.size:
                    gx.append(x_map[lab])
                    meds.append(float(np.median(vals)))
            if gx:
                ax.plot(gx, meds, marker="o", linewidth=2.0, color=color, label=f"{grp} (median)")
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
        ax.set_ylabel("Firing Rate (Hz)")
        ax.set_title("Sliding-Window Phase Dynamics (Animal-Level)")
        ax.legend(frameon=False, fontsize=8.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        saved_paths = writer.save_figure("phase_sliding_dynamics", fig, formats=("png", "svg"), dpi=180, close=True)
        return [str((writer.output_dir / "figures" / p.name).resolve()) for p in saved_paths]
    except Exception:
        plt.close(fig)
        raise


def run_phase_sliding_dynamics(
    derivatives: str | Path,
    output_dir: str | Path,
    *,
    window_s: float = 30.0,
    step_s: float | None = None,
    min_valid_fraction: float = 0.5,
    baseline_phase: str | None = None,
    treatment_phase: str | None = None,
    vehicle_arm: str | None = None,
    treatment_arm: str | None = None,
    minimum_n_for_test: int = 6,
    primary_test: str = "auto",
    use_mua_fallback: bool = False,
) -> dict[str, Any]:
    if isinstance(window_s, bool) or not np.isfinite(float(window_s)) or float(window_s) <= 0.0:
        raise ValueError(f"window_s must be finite and positive; got {window_s!r}.")
    valid_win_s = float(window_s)
    if step_s is not None:
        if isinstance(step_s, bool) or not np.isfinite(float(step_s)) or float(step_s) <= 0.0:
            raise ValueError(f"step_s must be finite and positive; got {step_s!r}.")
        valid_step_s: float | None = float(step_s)
    else:
        valid_step_s = None
    valid_mvf = validate_min_valid_fraction(min_valid_fraction)
    bundle = load_canonical_bundle(derivatives, verify_hashes=True)
    if bundle.epochs.empty:
        raise ValueError("phase_sliding_dynamics requires epochs.csv in the locked bundle.")
    phases = resolve_ordered_epoch_phases(
        bundle.epochs,
        baseline_phase=baseline_phase,
        treatment_phase=treatment_phase,
    )
    if bool(vehicle_arm) != bool(treatment_arm):
        raise ValueError("Pass both --vehicle-arm and --treatment-arm together (or omit both).")
    norm_v_arm = str(vehicle_arm).strip() if vehicle_arm else None
    norm_t_arm = str(treatment_arm).strip() if treatment_arm else None
    if norm_v_arm and norm_t_arm:
        known_groups = sorted(set(bundle.recordings["group"].fillna("").astype(str).str.strip()) - {""})
        for arm_flag, arm_val in (("--vehicle-arm", norm_v_arm), ("--treatment-arm", norm_t_arm)):
            if arm_val not in known_groups:
                raise ValueError(
                    f"Requested {arm_flag}={arm_val!r} not found in locked bundle.recordings['group'] (available: {known_groups})."
                )
        if norm_v_arm == norm_t_arm:
            raise ValueError(f"--vehicle-arm and --treatment-arm must be distinct; both were {norm_v_arm!r}.")
    final_out = Path(output_dir).expanduser().resolve()

    run_cfg = {
        "window_s": valid_win_s,
        "step_s": valid_step_s if valid_step_s is not None else valid_win_s,
        "min_valid_fraction": valid_mvf,
        "baseline_phase": phases[0] if phases else None,
        "treatment_phase": phases[1] if len(phases) >= 2 else None,
        "vehicle_arm": norm_v_arm,
        "treatment_arm": norm_t_arm,
        "minimum_n_for_test": minimum_n_for_test,
        "primary_test": str(primary_test),
        "use_mua_fallback": bool(use_mua_fallback),
    }

    with CustomAnalysisWriter(
        bundle,
        final_out,
        command="playbook:phase_sliding_dynamics",
        config=run_cfg,
        script_path=Path(__file__).resolve(),
        legacy_owned_files=_LEGACY_OWNED_FILES,
    ) as writer:
        unit_parts: list[pd.DataFrame] = []
        unit_phase_parts: list[pd.DataFrame] = []
        kinetics_rows: list[dict[str, Any]] = []
        coverage_rows: list[dict[str, Any]] = []
        zero_sua_recs: list[str] = []
        mua_fallback_recs: list[str] = []
        declared_windows_by_rec: dict[str, list[str]] = {}
        last_empty_schema: pd.DataFrame | None = None

        for rid in bundle.recording_ids:
            clock = ExposureClock.from_bundle(bundle, rid, domain="WBC")
            sua_trains = bundle.unit_spike_trains(rid)
            if not sua_trains:
                zero_sua_recs.append(rid)
            trains, mk_map, src_kind = _resolve_entity_trains(bundle, rid, use_mua_fallback=use_mua_fallback)
            if src_kind == "mua_fallback":
                mua_fallback_recs.append(rid)
            n_units_rec = len(trains)

            rec_ep = bundle.epochs.loc[bundle.epochs["recording_id"].astype(str) == rid].sort_values(["start_s", "stop_s"])
            # Exact non-overlapping epoch exposure per unit & phase (never double-counting overlapping sliding bins!)
            if trains and not rec_ep.empty:
                ep_clock_df = rec_ep.copy().reset_index(drop=True)
                if "epoch_id" not in ep_clock_df.columns:
                    ep_clock_df["epoch_id"] = [f"ep{i + 1:02d}" for i in range(len(ep_clock_df))]
                else:
                    ep_clock_df["epoch_id"] = [
                        str(v).strip() or f"ep{i + 1:02d}"
                        for i, v in enumerate(ep_clock_df["epoch_id"].fillna("").tolist())
                    ]
                if ep_clock_df["epoch_id"].astype(str).duplicated().any():
                    ep_clock_df["epoch_id"] = [f"{eid}__r{i + 1:03d}" for i, eid in enumerate(ep_clock_df["epoch_id"].astype(str))]
                ep_meas = clock.measure_spike_trains(
                    trains,
                    ep_clock_df,
                    entity_column="unit_key",
                    window_id_column="epoch_id",
                    mask_key_by_entity=mk_map,
                    min_valid_fraction=valid_mvf,
                )
                if not ep_meas.empty:
                    p_rows_rec: list[dict[str, Any]] = []
                    for (uk_p, ph_p), pgrp in ep_meas.groupby(["unit_key", "phase"], sort=False):
                        est_m = pd.to_numeric(pgrp["firing_rate_hz"], errors="coerce").notna()
                        decl_sum = float(pd.to_numeric(pgrp["declared_duration_s"], errors="coerce").sum())
                        if est_m.any():
                            est_sub = pgrp.loc[est_m]
                            vd_sum = float(pd.to_numeric(est_sub["valid_duration_s"], errors="coerce").sum())
                            sp_sum = int(pd.to_numeric(est_sub["n_spikes"], errors="coerce").fillna(0).sum())
                            fr_val = float(sp_sum / vd_sum) if vd_sum > 0.0 else np.nan
                        else:
                            vd_sum = float(pd.to_numeric(pgrp["valid_duration_s"], errors="coerce").sum())
                            sp_sum = 0
                            fr_val = np.nan
                        p_rows_rec.append(
                            {
                                "recording_id": rid,
                                "unit_key": str(uk_p),
                                "phase": str(ph_p),
                                "declared_duration_s": decl_sum,
                                "valid_duration_s": vd_sum,
                                "n_spikes": sp_sum,
                                "firing_rate_hz": fr_val,
                            }
                        )
                    if p_rows_rec:
                        p_df = pd.DataFrame(p_rows_rec)
                        if use_mua_fallback or src_kind == "mua_fallback":
                            p_df["entity_type"] = "channel_mua" if src_kind == "mua_fallback" else "sua"
                        unit_phase_parts.append(p_df)
            win_parts = []
            phase_bin_counts: dict[str, int] = {}
            for ep_idx, ep in enumerate(rec_ep.itertuples(index=False), start=1):
                ph_name = str(ep.phase)
                ep_id = str(getattr(ep, "epoch_id", "") or f"ep{ep_idx:02d}")
                sw = clock.build_sliding_windows(
                    float(ep.start_s),
                    float(ep.stop_s),
                    window_s=valid_win_s,
                    step_s=valid_step_s,
                    min_valid_fraction=valid_mvf,
                    phase=ph_name,
                    prefix=f"{ep_id}__{ph_name}",
                )
                if not sw.empty:
                    sw["parent_epoch_id"] = ep_id
                    start_b = phase_bin_counts.get(ph_name, 0)
                    sw["bin_label"] = [f"{ph_name}_b{start_b + i + 1:02d}" for i in range(len(sw))]
                    phase_bin_counts[ph_name] = start_b + len(sw)
                    win_parts.append(sw)
            coverage_rows.append(
                {
                    "recording_id": rid,
                    "n_curated_sua_units": int(len(sua_trains)),
                    "n_sliding_windows": int(sum(len(w) for w in win_parts)),
                    "has_analyzable_sua": bool(len(sua_trains) > 0),
                }
            )
            if not win_parts:
                continue
            all_w = pd.concat(win_parts, ignore_index=True)
            if all_w["window_id"].astype(str).duplicated().any():
                all_w["window_id"] = [f"{wid}__r{i + 1:04d}" for i, wid in enumerate(all_w["window_id"].astype(str))]
            declared_windows_by_rec[rid] = all_w["window_id"].astype(str).tolist()
            measured = clock.measure_spike_trains(
                trains,
                all_w,
                entity_column="unit_key",
                window_id_column="window_id",
                mask_key_by_entity=mk_map,
                min_valid_fraction=valid_mvf,
            )
            measured = measured.merge(
                all_w[["window_id", "parent_epoch_id", "bin_label"]],
                on="window_id",
                how="left",
            )
            if use_mua_fallback or src_kind == "mua_fallback":
                measured = measured.assign(entity_type="channel_mua" if src_kind == "mua_fallback" else "sua")
            if not measured.empty:
                unit_parts.append(measured)
                if len(phases) >= 2:
                    for uk, ugrp in measured.groupby("unit_key", sort=False):
                        kin = _compute_unit_kinetics(ugrp, phases[0], phases[1])
                        kinetics_rows.append(
                            {
                                "recording_id": rid,
                                "unit_key": str(uk),
                                "kinetics_scope": f"{phases[1]}_vs_{phases[0]}",
                                **kin,
                            }
                        )
            else:
                last_empty_schema = measured

        if unit_parts:
            unit_win_df = pd.concat(unit_parts, ignore_index=True)
        elif last_empty_schema is not None:
            unit_win_df = last_empty_schema
        else:
            unit_win_df = pd.DataFrame(
                columns=[
                    "recording_id", "unit_key", "window_id", "phase", "start_s", "stop_s",
                    "declared_duration_s", "valid_duration_s", "n_spikes", "firing_rate_hz",
                    "burst_rate_per_min", "isi_median_s", "isi_cv", "isi_cv2", "isi_lv",
                    "burst_isi_fraction", "parent_epoch_id", "bin_label",
                ]
            )
        unit_phase_df = (
            pd.concat(unit_phase_parts, ignore_index=True)
            if unit_phase_parts
            else pd.DataFrame(
                columns=["recording_id", "unit_key", "phase", "declared_duration_s", "valid_duration_s", "n_spikes", "firing_rate_hz"]
            )
        )
        unit_kin_df = pd.DataFrame(kinetics_rows)
        coverage_df = pd.DataFrame(coverage_rows)

        inf = SubjectInferenceEngine(
            bundle.recordings,
            experimental_design=bundle.experimental_design,
            minimum_n_for_test=minimum_n_for_test,
        )
        animal_bins = (
            inf.aggregate_to_inference_units(unit_win_df, label_column="bin_label")
            if not unit_win_df.empty
            else pd.DataFrame(columns=["inference_unit_id", "group", "analysis_label", "n_recordings_in_animal", "firing_rate_hz"])
        )
        phase_src_df = unit_phase_df if not unit_phase_df.empty else unit_win_df
        animal_phases = (
            inf.aggregate_to_inference_units(phase_src_df, label_column="phase")
            if not phase_src_df.empty
            else pd.DataFrame(columns=["inference_unit_id", "group", "analysis_label", "n_recordings_in_animal", "firing_rate_hz"])
        )
        phase_rank = {ph: idx for idx, ph in enumerate(phases)}
        if not animal_bins.empty:
            def _bin_chrono_key(idx: int) -> tuple[int, tuple[int, str, int, str], str, str]:
                lab = str(animal_bins["analysis_label"].iat[idx])
                ph_part = lab.rsplit("_b", 1)[0] if "_b" in lab else lab
                return (
                    phase_rank.get(ph_part, len(phases)),
                    trial_label_sort_key(lab),
                    str(animal_bins["group"].iat[idx]),
                    str(animal_bins["inference_unit_id"].iat[idx]),
                )

            animal_bins = animal_bins.iloc[sorted(range(len(animal_bins)), key=_bin_chrono_key)].reset_index(drop=True)
        if not animal_phases.empty:
            animal_phases = animal_phases.iloc[
                sorted(
                    range(len(animal_phases)),
                    key=lambda idx: (
                        phase_rank.get(str(animal_phases["analysis_label"].iat[idx]), len(phases)),
                        str(animal_phases["group"].iat[idx]),
                        str(animal_phases["inference_unit_id"].iat[idx]),
                    ),
                )
            ].reset_index(drop=True)
        animal_kin = inf.aggregate_to_inference_units(unit_kin_df, label_column="kinetics_scope") if not unit_kin_df.empty else pd.DataFrame()

        contrasts = [(phases[0], p) for p in phases[1:]] if len(phases) >= 2 else []
        pt_norm_pb2 = str(primary_test or "auto").strip().lower()
        paired_pt_pb2 = "paired_t" if pt_norm_pb2 in {"parametric", "paired_t"} else "wilcoxon_paired"
        paired_stats = (
            inf.paired_contrasts(
                animal_phases, contrasts, value_column="firing_rate_hz", primary_test=paired_pt_pb2
            )
            if (contrasts and not animal_phases.empty)
            else pd.DataFrame(
                columns=["group", "contrast", "endpoint", "n_pairs", "mean_paired_delta", "median_paired_delta", "p_value", "fdr_q_value", "test_status"]
            )
        )
        kin_stats = (
            inf.compare_groups(animal_kin, value_column="t50_onset_s", primary_test=primary_test)
            if not animal_kin.empty
            else pd.DataFrame()
        )
        ss_delta_stats = (
            inf.compare_groups(animal_kin, value_column="steady_state_delta_hz", primary_test=primary_test)
            if (not animal_kin.empty and "steady_state_delta_hz" in animal_kin.columns)
            else pd.DataFrame()
        )

        did_stats = pd.DataFrame()
        if norm_v_arm and norm_t_arm and len(phases) >= 2 and not animal_phases.empty:
            did_stats = inf.difference_in_differences(
                animal_phases,
                pre_label=phases[0],
                post_label=phases[1],
                value_column="firing_rate_hz",
                vehicle_arm=norm_v_arm,
                treatment_arm=norm_t_arm,
            )

        writer.write_table("recording_sua_coverage", coverage_df)
        writer.write_table("unit_sliding_window_rates", unit_win_df)
        writer.write_table("animal_sliding_timecourse", animal_bins)
        if not unit_phase_df.empty:
            writer.write_table("unit_phase_summary", unit_phase_df)
        writer.write_table("animal_phase_summary", animal_phases)
        writer.write_table("phase_paired_statistics", paired_stats)
        if not unit_kin_df.empty:
            writer.write_table("unit_phase_kinetics", unit_kin_df)
            writer.write_table("animal_phase_kinetics", animal_kin)
            writer.write_table("kinetics_group_statistics", kin_stats)
            if not ss_delta_stats.empty:
                writer.write_table("steady_state_delta_statistics", ss_delta_stats)
        if not did_stats.empty:
            writer.write_table("vehicle_did_statistics", did_stats)

        from ephysflow.downstream import publication

        final_figs = publication.save(
            writer, "phases", publication.phases,
            phase_src_df, animal_phases, phases, animal_bins,
            sources=["unit_phase_summary" if not unit_phase_df.empty else "unit_sliding_window_rates",
                     "animal_phase_summary", "animal_sliding_timecourse"],
        )
        # Keep the original filenames available to existing notebooks.
        final_figs += _save_sliding_figure(writer, animal_bins)
        writer.set_extra("declared_windows_by_recording", declared_windows_by_rec)
        writer.set_extra("expected_analysis_labels", phases if not animal_phases.empty else [])
        writer.set_extra("zero_sua_recordings", zero_sua_recs)
        if mua_fallback_recs:
            writer.set_extra("mua_fallback_recordings", mua_fallback_recs)
        writer.set_extra(
            "n_curated_units_total",
            int(coverage_df["n_curated_sua_units"].sum()) if not coverage_df.empty else 0,
        )
        writer.set_extra("has_kinetics", not unit_kin_df.empty)
        if not unit_kin_df.empty and "t50_onset_s" in unit_kin_df.columns:
            r2g_k = dict(
                zip(
                    bundle.recordings["recording_id"].astype(str).str.strip(),
                    bundle.recordings["group"].astype(str).str.strip(),
                )
            )
            uk_g = unit_kin_df["recording_id"].astype(str).str.strip().map(r2g_k).fillna("unknown")
            t50_fin = pd.to_numeric(unit_kin_df["t50_onset_s"], errors="coerce").notna()
            resp_frac_by_grp = {
                str(g_k): round(float(t50_fin.loc[uk_g == g_k].mean()), 4)
                for g_k in sorted(set(uk_g.tolist()))
            }
            writer.set_extra("t50_responder_fraction_by_group", resp_frac_by_grp)
        writer.set_extra(
            "kinetics_t50_caution",
            "t50_onset_s is conditioned on responder units with |steady_state_delta_hz| >= 0.05 Hz "
            "(subject to survivorship bias in unperturbed control/vehicle arms; check t50_responder_fraction_by_group "
            "and use steady_state_delta_hz as the primary effect-magnitude endpoint).",
        )
        writer.set_extra("has_vehicle_did", not did_stats.empty)

    return {
        "output_dir": str(final_out),
        "phases": phases,
        "n_phases": len(phases),
        "zero_sua_recordings": zero_sua_recs,
        "mua_fallback_recordings": mua_fallback_recs,
        "has_kinetics": not animal_kin.empty,
        "figures": final_figs,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--derivatives", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--window-s", type=float, default=30.0)
    parser.add_argument("--step-s", type=float, default=None)
    parser.add_argument("--min-valid-fraction", type=float, default=0.5)
    parser.add_argument(
        "--baseline-phase",
        default=None,
        help="Explicit baseline/pre-drug phase name (validated against chronological epoch times).",
    )
    parser.add_argument(
        "--treatment-phase",
        default=None,
        help="Explicit treatment/post-drug phase name (validated against chronological epoch times).",
    )
    parser.add_argument("--vehicle-arm", default=None)
    parser.add_argument("--treatment-arm", default=None)
    parser.add_argument("--min-n", type=int, default=6)
    parser.add_argument("--primary-test", default="auto")
    parser.add_argument("--use-mua-fallback", action="store_true", default=False)
    args = parser.parse_args(argv)
    run_phase_sliding_dynamics(
        args.derivatives,
        args.output_dir,
        window_s=args.window_s,
        step_s=args.step_s,
        min_valid_fraction=args.min_valid_fraction,
        baseline_phase=args.baseline_phase,
        treatment_phase=args.treatment_phase,
        vehicle_arm=args.vehicle_arm,
        treatment_arm=args.treatment_arm,
        minimum_n_for_test=args.min_n,
        primary_test=args.primary_test,
        use_mua_fallback=args.use_mua_fallback,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
