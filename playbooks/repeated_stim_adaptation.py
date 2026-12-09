#!/usr/bin/env python3
"""Playbook 1: Repeated-Stimulus Sensitization / Habituation Kinetics.

Measures per-trial mask-exact SUA evoked responses via `EventEpochEngine`,
fits per-unit linear adaptation slopes across stimulus repetitions, rolls up via
strict `unit -> recording -> animal` aggregation (`SubjectInferenceEngine`),
and compares first-vs-late trial responses & group x trial interaction omnibus.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from ephysflow.contracts import write_table_pair
from ephysflow.downstream import (
    EventEpochEngine,
    ExposureClock,
    SubjectInferenceEngine,
    bundle_lock_path,
    compute_unit_adaptation_slopes,
    extract_trial_number,
    fit_centered_slope,
    load_canonical_bundle,
    sort_trial_labels,
    trial_label_sort_key,
)
from ephysflow.provenance import full_sha256, staged_output_transaction, write_run_manifest

_LEGACY_OWNED_FILES: tuple[str, ...] = (
    "unit_trial_responses.parquet",
    "unit_trial_responses.csv",
    "animal_trial_trajectory.parquet",
    "animal_trial_trajectory.csv",
    "animal_adaptation_slopes.parquet",
    "animal_adaptation_slopes.csv",
    "adaptation_slope_statistics.parquet",
    "adaptation_slope_statistics.csv",
    "adaptation_time_slope_statistics.parquet",
    "adaptation_time_slope_statistics.csv",
    "group_x_trial_omnibus.parquet",
    "group_x_trial_omnibus.csv",
    "first_vs_last_trial_paired.parquet",
    "first_vs_last_trial_paired.csv",
    "figures/repeated_stim_adaptation.png",
    "figures/repeated_stim_adaptation.svg",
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


def _fit_slope(xs: np.ndarray, ys: np.ndarray) -> float:
    """Back-compat alias: centered closed-form slope (exact 0.0 for constant responses)."""
    return fit_centered_slope(xs, ys)


def _render_adaptation_figure(out_dir: Path, animal_trial_df: pd.DataFrame, event_name: str) -> list[str]:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    if animal_trial_df.empty:
        return []
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = sort_trial_labels(animal_trial_df["analysis_label"])
    x_idx = {lab: (extract_trial_number(lab) or (i + 1)) for i, lab in enumerate(labels)}
    groups = list(dict.fromkeys(animal_trial_df["group"].astype(str)))
    palette = ["#2563eb", "#dc2626", "#059669", "#d97706"]

    fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=180)
    for gi, grp in enumerate(groups):
        color = palette[gi % len(palette)]
        sub = animal_trial_df.loc[animal_trial_df["group"].astype(str) == grp]
        for _, agrp in sub.groupby("inference_unit_id", sort=False):
            ordered_a = agrp.iloc[
                sorted(range(len(agrp)), key=lambda idx: trial_label_sort_key(agrp["analysis_label"].iat[idx]))
            ]
            xs = [x_idx[str(v)] for v in ordered_a["analysis_label"]]
            ys = pd.to_numeric(ordered_a["delta_rate_hz"], errors="coerce").to_numpy(float)
            ax.plot(xs, ys, marker="o" if len(labels) <= 30 else None, alpha=0.28, linewidth=1.0, color=color)
        gx, means, sems = [], [], []
        for lab in labels:
            vals = pd.to_numeric(sub.loc[sub["analysis_label"].astype(str) == lab, "delta_rate_hz"], errors="coerce").dropna().to_numpy(float)
            if vals.size:
                gx.append(x_idx[lab])
                means.append(float(np.mean(vals)))
                sems.append(float(np.std(vals, ddof=1) / np.sqrt(vals.size)) if vals.size >= 2 else 0.0)
        if gx:
            m_arr, s_arr = np.asarray(means), np.asarray(sems)
            ax.plot(gx, m_arr, marker="s" if len(labels) <= 30 else None, linewidth=2.2, color=color, label=f"{grp} (mean ± SEM)")
            ax.fill_between(gx, m_arr - s_arr, m_arr + s_arr, color=color, alpha=0.16)

    ax.axhline(0.0, color="#64748b", ls="--", lw=0.9)
    if len(labels) <= 20:
        ax.set_xticks([x_idx[lab] for lab in labels])
        ax.set_xticklabels(labels, rotation=18 if len(labels) > 8 else 0, ha="right" if len(labels) > 8 else "center")
    else:
        t_idx = sorted(set(np.linspace(0, len(labels) - 1, 10, dtype=int).tolist() + [0, len(labels) - 1]))
        ax.set_xticks([x_idx[labels[i]] for i in t_idx])
        ax.set_xticklabels([labels[i] for i in t_idx], rotation=22, ha="right", fontsize=8)
    ax.set_ylabel("Response - Baseline Firing Rate (Hz)")
    ax.set_title(f"Repeated-Stimulus Adaptation ({event_name}, Animal-Level)")
    ax.legend(frameon=False, fontsize=8.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    saved = []
    for ext in ("png", "svg"):
        p = fig_dir / f"repeated_stim_adaptation.{ext}"
        fig.savefig(p)
        saved.append(str(p))
    plt.close(fig)
    return saved


def run_repeated_stim_adaptation(
    derivatives: str | Path,
    output_dir: str | Path,
    *,
    event_name: str,
    pre_s: float = 5.0,
    post_s: float = 5.0,
    baseline_start_s: float = -5.0,
    baseline_stop_s: float = 0.0,
    response_start_s: float = 0.0,
    response_stop_s: float = 5.0,
    overlap_policy: str = "exclude",
    minimum_n_for_test: int = 6,
) -> dict[str, Any]:
    bundle = load_canonical_bundle(derivatives, verify_hashes=True)
    avail_ev = (
        set(bundle.events["event_name"].astype(str).str.strip())
        if not bundle.events.empty and "event_name" in bundle.events.columns
        else set()
    )
    norm_ev_name = str(event_name).strip()
    if not norm_ev_name or norm_ev_name not in avail_ev:
        raise ValueError(
            f"Requested event_name={event_name!r} not found in locked bundle.events (available: {sorted(avail_ev)})."
        )
    final_out = Path(output_dir).expanduser().resolve()

    with staged_output_transaction(final_out, legacy_owned_files=_LEGACY_OWNED_FILES) as stage_out:
        trial_parts: list[pd.DataFrame] = []
        zero_sua_recs: list[str] = []
        last_empty_tr = pd.DataFrame()
        for rid in bundle.recording_ids:
            clock = ExposureClock.from_bundle(bundle, rid, domain="WBC")
            units_df = bundle.curated_units(rid)
            mk_map = (
                dict(zip(units_df["unit_key"].astype(str), units_df["mask_key"].astype(str)))
                if not units_df.empty and "mask_key" in units_df.columns
                else {}
            )
            trains = bundle.unit_spike_trains(rid)
            if not trains:
                zero_sua_recs.append(rid)
            ev_eng = EventEpochEngine(clock, overlap_policy=overlap_policy)
            tr_df, _, _ = ev_eng.measure_event_responses(
                trains,
                bundle.events,
                event_name=norm_ev_name,
                pre_s=pre_s,
                post_s=post_s,
                baseline_start_s=baseline_start_s,
                baseline_stop_s=baseline_stop_s,
                response_start_s=response_start_s,
                response_stop_s=response_stop_s,
                mask_key_by_entity=mk_map,
            )
            if not tr_df.empty:
                tr_df["trial_label"] = tr_df["trial_index"].map(lambda i: f"trial_{int(i) + 1:02d}")
                trial_parts.append(tr_df)
            else:
                last_empty_tr = tr_df.assign(trial_label=pd.Series(dtype=str))

        trials_df = pd.concat(trial_parts, ignore_index=True) if trial_parts else last_empty_tr
        # Shared with the exit validator so unit slopes are derived identically from the exported trial rows.
        slopes_df = compute_unit_adaptation_slopes(trials_df)

        inf = SubjectInferenceEngine(
            bundle.recordings,
            experimental_design=bundle.experimental_design,
            minimum_n_for_test=minimum_n_for_test,
        )
        animal_trials = (
            inf.aggregate_to_inference_units(trials_df, label_column="trial_label")
            if not trials_df.empty
            else pd.DataFrame(columns=["inference_unit_id", "group", "analysis_label", "n_recordings_in_animal", "delta_rate_hz"])
        )
        animal_slopes = (
            inf.aggregate_to_inference_units(slopes_df, label_column="analysis_scope")
            if not slopes_df.empty
            else pd.DataFrame(columns=["inference_unit_id", "group", "analysis_label", "n_recordings_in_animal", "adaptation_slope_hz_per_trial"])
        )

        slope_stats = (
            inf.compare_groups(animal_slopes, value_column="adaptation_slope_hz_per_trial")
            if not animal_slopes.empty
            else pd.DataFrame(columns=["analysis_label", "endpoint", "experimental_design", "primary_test", "test_status", "p_value", "fdr_q_value"])
        )
        time_slope_stats = (
            inf.compare_groups(animal_slopes, value_column="adaptation_slope_hz_per_min")
            if (
                not animal_slopes.empty
                and "adaptation_slope_hz_per_min" in animal_slopes.columns
                and pd.to_numeric(animal_slopes["adaptation_slope_hz_per_min"], errors="coerce").notna().any()
            )
            else pd.DataFrame()
        )
        omnibus_df = (
            inf.repeated_factor_omnibus(animal_trials, value_column="delta_rate_hz")
            if not animal_trials.empty
            else pd.DataFrame(columns=["endpoint", "experimental_design", "n_animals", "primary_test", "statistic", "p_value", "test_status"])
        )

        if not animal_trials.empty:
            ord_idx = sorted(
                range(len(animal_trials)),
                key=lambda idx: (
                    trial_label_sort_key(animal_trials["analysis_label"].iat[idx]),
                    str(animal_trials["group"].iat[idx]),
                    str(animal_trials["inference_unit_id"].iat[idx]),
                ),
            )
            animal_trials = animal_trials.iloc[ord_idx].reset_index(drop=True)
        trial_labels = sort_trial_labels(animal_trials["analysis_label"]) if not animal_trials.empty else []
        paired_first_last = (
            inf.paired_contrasts(animal_trials, [(trial_labels[0], trial_labels[-1])], value_column="delta_rate_hz")
            if len(trial_labels) >= 2
            else pd.DataFrame()
        )

        write_table_pair(stage_out, "unit_trial_responses", trials_df)
        write_table_pair(stage_out, "animal_trial_trajectory", animal_trials)
        write_table_pair(stage_out, "animal_adaptation_slopes", animal_slopes)
        write_table_pair(stage_out, "adaptation_slope_statistics", slope_stats)
        if not time_slope_stats.empty:
            write_table_pair(stage_out, "adaptation_time_slope_statistics", time_slope_stats)
        write_table_pair(stage_out, "group_x_trial_omnibus", omnibus_df)
        if not paired_first_last.empty:
            write_table_pair(stage_out, "first_vs_last_trial_paired", paired_first_last)

        _render_adaptation_figure(stage_out, animal_trials, norm_ev_name)
        prod_files, out_hashes = _collect_output_inventory(stage_out)
        final_figs = [str(final_out / rel) for rel in prod_files if rel.startswith("figures/")]
        write_run_manifest(
            stage_out / "run_manifest.json",
            command="playbook:repeated_stim_adaptation",
            inputs=[bundle.lock_path],
            config={
                "event_name": norm_ev_name,
                "pre_s": pre_s,
                "post_s": post_s,
                "baseline_start_s": baseline_start_s,
                "baseline_stop_s": baseline_stop_s,
                "response_start_s": response_start_s,
                "response_stop_s": response_stop_s,
                "overlap_policy": overlap_policy,
                "minimum_n_for_test": minimum_n_for_test,
            },
            extra={
                "expected_analysis_labels": trial_labels,
                "has_first_vs_last_paired": not paired_first_last.empty,
                "zero_sua_recordings": zero_sua_recs,
                "produced_files": prod_files,
                "output_fingerprints": out_hashes,
                "figures": final_figs,
            },
            pinned_input_fingerprints=bundle.pinned_input_fingerprints,
        )
    return {"output_dir": str(final_out), "n_trial_labels": len(trial_labels), "zero_sua_recordings": zero_sua_recs, "figures": final_figs}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--derivatives", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--event-name", required=True)
    parser.add_argument("--pre-sec", type=float, default=5.0)
    parser.add_argument("--post-sec", type=float, default=5.0)
    parser.add_argument("--baseline-start-sec", type=float, default=-5.0)
    parser.add_argument("--baseline-stop-sec", type=float, default=0.0)
    parser.add_argument("--response-start-sec", type=float, default=0.0)
    parser.add_argument("--response-stop-sec", type=float, default=5.0)
    parser.add_argument("--overlap-policy", default="exclude")
    parser.add_argument("--min-n", type=int, default=6)
    args = parser.parse_args(argv)
    run_repeated_stim_adaptation(
        args.derivatives,
        args.output_dir,
        event_name=args.event_name,
        pre_s=args.pre_sec,
        post_s=args.post_sec,
        baseline_start_s=args.baseline_start_sec,
        baseline_stop_s=args.baseline_stop_sec,
        response_start_s=args.response_start_sec,
        response_stop_s=args.response_stop_sec,
        overlap_policy=args.overlap_policy,
        minimum_n_for_test=args.min_n,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
