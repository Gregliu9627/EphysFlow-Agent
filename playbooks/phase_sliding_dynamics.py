#!/usr/bin/env python3
"""Playbook 2: Multi-Scale Sliding-Window Phase / Pharmacology Dynamics & Kinetics.

Tiles declared recording epochs (`bundle.epochs`) into mask-audited sliding
windows via `ExposureClock.build_sliding_windows`, computes complete zero-preserving
SUA rates (using per-unit `mask_key` so one contact's local mask never drops another
contact's clean window), extracts `t50_onset_s`, `steady_state_rate_hz`, and
`plateau_iqr_hz` plateau stability per unit and per animal (`SubjectInferenceEngine`),
and optionally runs Time-Matched Vehicle DiD.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from ephysflow.contracts import write_table_pair
from ephysflow.downstream import (
    ExposureClock,
    SubjectInferenceEngine,
    bundle_lock_path,
    load_canonical_bundle,
    resolve_ordered_epoch_phases,
    trial_label_sort_key,
    validate_min_valid_fraction,
)
from ephysflow.provenance import full_sha256, staged_output_transaction, write_run_manifest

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


def _collect_output_inventory(out: Path) -> tuple[list[str], dict[str, str]]:
    rels: list[str] = []
    hashes: dict[str, str] = {}
    candidates = list(out.glob("*.parquet")) + list(out.glob("*.csv"))
    fig_dir = out / "figures"
    if fig_dir.is_dir():
        candidates.extend(p for p in fig_dir.iterdir() if p.is_file() and p.suffix.lower() in {".png", ".svg", ".pdf"})
    for p in sorted(candidates):
        rel = str(p.resolve().relative_to(out.resolve()))
        rels.append(rel)
        hashes[rel] = full_sha256(p)
    return rels, hashes


def _compute_unit_kinetics(grp: pd.DataFrame, baseline_phase: str, treatment_phase: str) -> dict[str, Any]:
    ordered = grp.sort_values("start_s")
    base = ordered.loc[ordered["phase"].astype(str) == str(baseline_phase)]
    trt = ordered.loc[ordered["phase"].astype(str) == str(treatment_phase)]

    base_rates = pd.to_numeric(base["firing_rate_hz"], errors="coerce").dropna().to_numpy(float)
    base_mean = float(np.mean(base_rates)) if base_rates.size else np.nan
    if trt.empty:
        return {
            "baseline_mean_rate_hz": base_mean,
            "steady_state_rate_hz": np.nan,
            "steady_state_delta_hz": np.nan,
            "t50_onset_s": np.nan,
            "plateau_iqr_hz": np.nan,
        }

    t_onset = float(trt["start_s"].min())
    t_rel = (0.5 * (trt["start_s"].to_numpy(float) + trt["stop_s"].to_numpy(float))) - t_onset
    r_trt = pd.to_numeric(trt["firing_rate_hz"], errors="coerce").to_numpy(float)
    n_t = len(r_trt)
    tail_idx = max(0, (2 * n_t) // 3)
    tail_k = min(n_t, max(2, n_t // 3)) if n_t >= 2 else 0

    ss_vals = r_trt[tail_idx:]
    ss_rate = float(np.nanmean(ss_vals)) if np.isfinite(ss_vals).any() else np.nan
    ss_delta = float(ss_rate - base_mean) if (np.isfinite(ss_rate) and np.isfinite(base_mean)) else np.nan

    # Plateau stability: IQR of firing rate across the tail windows (NaN when < 2 finite windows; never fake 0.0!)
    tail_plat = r_trt[-tail_k:] if tail_k > 0 else np.empty(0, dtype=float)
    tail_fin = tail_plat[np.isfinite(tail_plat)]
    plateau_iqr = (
        float(np.percentile(tail_fin, 75) - np.percentile(tail_fin, 25))
        if tail_fin.size >= 2
        else np.nan
    )

    # T50 onset latency: 3-point median-smoothed crossing of >= 50% steady-state shift (suppressing 1-bin spikes)
    t50 = np.nan
    if np.isfinite(ss_delta) and abs(ss_delta) >= 0.05 and np.isfinite(base_mean):
        r_smooth = r_trt.copy()
        if np.count_nonzero(np.isfinite(r_trt)) >= 3 and n_t >= 3:
            for wi in range(n_t):
                lo_i = max(0, wi - 1)
                hi_i = min(n_t, wi + 2)
                seg_w = r_trt[lo_i:hi_i]
                seg_fin = seg_w[np.isfinite(seg_w)]
                if seg_fin.size > 0:
                    r_smooth[wi] = float(np.median(seg_fin))
        half_target = 0.5 * ss_delta
        for cand_r in (r_smooth, r_trt):
            deltas = cand_r - base_mean
            if ss_delta > 0:
                crossed = np.flatnonzero(np.isfinite(deltas) & (deltas >= half_target))
            else:
                crossed = np.flatnonzero(np.isfinite(deltas) & (deltas <= half_target))
            if crossed.size:
                t50 = float(max(0.0, t_rel[int(crossed[0])]))
                break

    return {
        "baseline_mean_rate_hz": base_mean,
        "steady_state_rate_hz": ss_rate,
        "steady_state_delta_hz": ss_delta,
        "t50_onset_s": t50,
        "plateau_iqr_hz": plateau_iqr,
    }


def _render_sliding_figure(out_dir: Path, animal_bins: pd.DataFrame) -> list[str]:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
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
    for gi, grp in enumerate(groups):
        color = palette[gi % len(palette)]
        sub = animal_bins.loc[animal_bins["group"].astype(str) == grp]
        gx, meds = [], []
        for lab in labels:
            vals = pd.to_numeric(sub.loc[sub["analysis_label"].astype(str) == lab, "firing_rate_hz"], errors="coerce").dropna().to_numpy(float)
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
    saved = []
    for ext in ("png", "svg"):
        p = fig_dir / f"phase_sliding_dynamics.{ext}"
        fig.savefig(p)
        saved.append(str(p))
    plt.close(fig)
    return saved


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

    with staged_output_transaction(final_out, legacy_owned_files=_LEGACY_OWNED_FILES) as stage_out:
        unit_parts: list[pd.DataFrame] = []
        unit_phase_parts: list[pd.DataFrame] = []
        kinetics_rows: list[dict[str, Any]] = []
        coverage_rows: list[dict[str, Any]] = []
        zero_sua_recs: list[str] = []
        declared_windows_by_rec: dict[str, list[str]] = {}
        last_empty_schema: pd.DataFrame | None = None

        for rid in bundle.recording_ids:
            clock = ExposureClock.from_bundle(bundle, rid, domain="WBC")
            units_df = bundle.curated_units(rid)
            mk_map = (
                dict(zip(units_df["unit_key"].astype(str), units_df["mask_key"].astype(str)))
                if not units_df.empty and "mask_key" in units_df.columns
                else {}
            )
            trains = bundle.unit_spike_trains(rid)
            n_units_rec = len(trains)
            if n_units_rec == 0:
                zero_sua_recs.append(rid)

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
                        unit_phase_parts.append(pd.DataFrame(p_rows_rec))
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
                    "n_curated_sua_units": int(n_units_rec),
                    "n_sliding_windows": int(sum(len(w) for w in win_parts)),
                    "has_analyzable_sua": bool(n_units_rec > 0),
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
            )
            measured = measured.merge(
                all_w[["window_id", "parent_epoch_id", "bin_label"]],
                on="window_id",
                how="left",
            )
            if not measured.empty:
                unit_parts.append(measured)
                if len(phases) >= 2:
                    for uk, ugrp in measured.groupby("unit_key", sort=False):
                        kin = _compute_unit_kinetics(ugrp, phases[0], phases[1])
                        kinetics_rows.append(
                            {"recording_id": rid, "unit_key": str(uk), "kinetics_scope": f"{phases[1]}_vs_{phases[0]}", **kin}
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
        paired_stats = (
            inf.paired_contrasts(animal_phases, contrasts, value_column="firing_rate_hz")
            if (contrasts and not animal_phases.empty)
            else pd.DataFrame(columns=["group", "contrast", "endpoint", "n_pairs", "mean_paired_delta", "median_paired_delta", "p_value", "fdr_q_value", "test_status"])
        )
        kin_stats = inf.compare_groups(animal_kin, value_column="t50_onset_s") if not animal_kin.empty else pd.DataFrame()
        ss_delta_stats = (
            inf.compare_groups(animal_kin, value_column="steady_state_delta_hz")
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

        write_table_pair(stage_out, "recording_sua_coverage", coverage_df)
        write_table_pair(stage_out, "unit_sliding_window_rates", unit_win_df)
        write_table_pair(stage_out, "animal_sliding_timecourse", animal_bins)
        if not unit_phase_df.empty:
            write_table_pair(stage_out, "unit_phase_summary", unit_phase_df)
        write_table_pair(stage_out, "animal_phase_summary", animal_phases)
        write_table_pair(stage_out, "phase_paired_statistics", paired_stats)
        if not unit_kin_df.empty:
            write_table_pair(stage_out, "unit_phase_kinetics", unit_kin_df)
            write_table_pair(stage_out, "animal_phase_kinetics", animal_kin)
            write_table_pair(stage_out, "kinetics_group_statistics", kin_stats)
            if not ss_delta_stats.empty:
                write_table_pair(stage_out, "steady_state_delta_statistics", ss_delta_stats)
        if not did_stats.empty:
            write_table_pair(stage_out, "vehicle_did_statistics", did_stats)

        _render_sliding_figure(stage_out, animal_bins)
        prod_files, out_hashes = _collect_output_inventory(stage_out)
        final_figs = [str(final_out / rel) for rel in prod_files if rel.startswith("figures/")]
        write_run_manifest(
            stage_out / "run_manifest.json",
            command="playbook:phase_sliding_dynamics",
            inputs=[bundle.lock_path],
            config={
                "window_s": valid_win_s,
                "step_s": valid_step_s if valid_step_s is not None else valid_win_s,
                "min_valid_fraction": valid_mvf,
                "baseline_phase": phases[0] if phases else None,
                "treatment_phase": phases[1] if len(phases) >= 2 else None,
                "vehicle_arm": norm_v_arm,
                "treatment_arm": norm_t_arm,
                "minimum_n_for_test": minimum_n_for_test,
            },
            extra={
                "declared_windows_by_recording": declared_windows_by_rec,
                "expected_analysis_labels": phases if not animal_phases.empty else [],
                "zero_sua_recordings": zero_sua_recs,
                "n_curated_units_total": int(coverage_df["n_curated_sua_units"].sum()) if not coverage_df.empty else 0,
                "has_kinetics": not unit_kin_df.empty,
                "kinetics_t50_caution": (
                    "t50_onset_s in unperturbed control/vehicle arms reflects spontaneous drift crossing time; "
                    "use steady_state_delta_hz (steady_state_delta_statistics) as the primary effect-magnitude endpoint."
                ),
                "has_vehicle_did": not did_stats.empty,
                "produced_files": prod_files,
                "output_fingerprints": out_hashes,
                "figures": final_figs,
            },
            pinned_input_fingerprints=bundle.pinned_input_fingerprints,
        )
    return {
        "output_dir": str(final_out),
        "phases": phases,
        "n_phases": len(phases),
        "zero_sua_recordings": zero_sua_recs,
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
    parser.add_argument("--baseline-phase", default=None, help="Explicit baseline/pre-drug phase name (validated against chronological epoch times).")
    parser.add_argument("--treatment-phase", default=None, help="Explicit treatment/post-drug phase name (validated against chronological epoch times).")
    parser.add_argument("--vehicle-arm", default=None)
    parser.add_argument("--treatment-arm", default=None)
    parser.add_argument("--min-n", type=int, default=6)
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
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
