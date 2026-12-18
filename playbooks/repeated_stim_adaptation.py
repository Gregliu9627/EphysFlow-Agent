#!/usr/bin/env python3
"""Playbook 1: Repeated-Stimulus Sensitization / Habituation Kinetics.

Measures per-trial mask-exact SUA (or optional MUA fallback) evoked responses via
`EventEpochEngine`, fits per-unit linear adaptation slopes across stimulus repetitions,
rolls up via strict `unit -> recording -> animal` aggregation (`SubjectInferenceEngine`),
and compares first-vs-late trial responses, ragged-trial `own_last_minus_first_delta_hz`,
and group x trial interaction omnibus.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from ephysflow.downstream import (
    CustomAnalysisWriter,
    EventEpochEngine,
    ExposureClock,
    SubjectInferenceEngine,
    compute_unit_adaptation_slopes,
    extract_trial_number,
    fit_centered_slope,
    load_canonical_bundle,
    sort_trial_labels,
    trial_label_sort_key,
)

try:
    from ._common import resolve_entity_trains as _resolve_entity_trains
except ImportError:
    from _common import resolve_entity_trains as _resolve_entity_trains  # type: ignore[no-redef]

_LEGACY_OWNED_FILES: tuple[str, ...] = (
    "unit_trial_responses.parquet",
    "unit_trial_responses.csv",
    "unit_adaptation_slopes.parquet",
    "unit_adaptation_slopes.csv",
    "animal_trial_trajectory.parquet",
    "animal_trial_trajectory.csv",
    "animal_adaptation_slopes.parquet",
    "animal_adaptation_slopes.csv",
    "adaptation_slope_statistics.parquet",
    "adaptation_slope_statistics.csv",
    "adaptation_time_slope_statistics.parquet",
    "adaptation_time_slope_statistics.csv",
    "own_last_minus_first_statistics.parquet",
    "own_last_minus_first_statistics.csv",
    "group_x_trial_omnibus.parquet",
    "group_x_trial_omnibus.csv",
    "first_vs_last_trial_paired.parquet",
    "first_vs_last_trial_paired.csv",
    "figures/repeated_stim_adaptation.png",
    "figures/repeated_stim_adaptation.svg",
)


def _fit_slope(xs: np.ndarray, ys: np.ndarray) -> float:
    """Back-compat alias: centered closed-form slope (exact 0.0 for constant responses)."""
    return fit_centered_slope(xs, ys)


def _save_adaptation_figure(
    writer: CustomAnalysisWriter, animal_trial_df: pd.DataFrame, event_name: str
) -> list[str]:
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
    try:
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
            gx, means, sems, counts = [], [], [], []
            for lab in labels:
                vals = pd.to_numeric(
                    sub.loc[sub["analysis_label"].astype(str) == lab, "delta_rate_hz"], errors="coerce"
                ).dropna().to_numpy(float)
                gx.append(x_idx[lab])
                counts.append(vals.size)
                means.append(float(np.mean(vals)) if vals.size else np.nan)
                sems.append(float(np.std(vals, ddof=1) / np.sqrt(vals.size)) if vals.size >= 2 else np.nan)
            if any(counts):
                m_arr, s_arr = np.asarray(means), np.asarray(sems)
                lo, hi = min(counts), max(counts)
                n_label = f"n={lo}" if lo == hi else f"n={lo}–{hi}"
                ax.plot(
                    gx,
                    m_arr,
                    marker="s" if len(labels) <= 30 else None,
                    linewidth=2.2,
                    color=color,
                    label=f"{grp} ({n_label})",
                )
                if np.isfinite(s_arr).any():
                    ax.fill_between(gx, m_arr - s_arr, m_arr + s_arr, color=color, alpha=0.16)

        ax.axhline(0.0, color="#64748b", ls="--", lw=0.9)
        if len(labels) <= 20:
            ax.set_xticks([x_idx[lab] for lab in labels])
            ax.set_xticklabels(
                labels,
                rotation=18 if len(labels) > 8 else 0,
                ha="right" if len(labels) > 8 else "center",
            )
        else:
            t_idx = sorted(set(np.linspace(0, len(labels) - 1, 10, dtype=int).tolist() + [0, len(labels) - 1]))
            ax.set_xticks([x_idx[labels[i]] for i in t_idx])
            ax.set_xticklabels([labels[i] for i in t_idx], rotation=22, ha="right", fontsize=8)
        ax.set_ylabel("Response - Baseline Firing Rate (Hz)")
        ax.set_title(f"Repeated-Stimulus Adaptation ({event_name}, Animal-Level)")
        ax.legend(frameon=False, fontsize=8.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.text(0.5, 0.015, "Mean of available animals per trial. Shading shows SEM for n ≥ 2.\n"
                 "Paired comparisons use complete pairs only.", ha="center", fontsize=8)
        fig.tight_layout(rect=(0, 0.095, 1, 1))
        saved_paths = writer.save_figure("repeated_stim_adaptation", fig, formats=("png", "svg"), dpi=180, close=True)
        return [str((writer.output_dir / "figures" / p.name).resolve()) for p in saved_paths]
    except Exception:
        plt.close(fig)
        raise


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
    primary_test: str = "auto",
    use_mua_fallback: bool = False,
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

    run_cfg = {
        "event_name": norm_ev_name,
        "pre_s": pre_s,
        "post_s": post_s,
        "baseline_start_s": baseline_start_s,
        "baseline_stop_s": baseline_stop_s,
        "response_start_s": response_start_s,
        "response_stop_s": response_stop_s,
        "overlap_policy": overlap_policy,
        "minimum_n_for_test": minimum_n_for_test,
        "primary_test": str(primary_test),
        "use_mua_fallback": bool(use_mua_fallback),
    }

    with CustomAnalysisWriter(
        bundle,
        final_out,
        command="playbook:repeated_stim_adaptation",
        config=run_cfg,
        script_path=Path(__file__).resolve(),
        legacy_owned_files=_LEGACY_OWNED_FILES,
    ) as writer:
        trial_parts: list[pd.DataFrame] = []
        zero_sua_recs: list[str] = []
        mua_fallback_recs: list[str] = []
        last_empty_tr = pd.DataFrame()
        for rid in bundle.recording_ids:
            clock = ExposureClock.from_bundle(bundle, rid, domain="WBC")
            if not bundle.unit_spike_trains(rid):
                zero_sua_recs.append(rid)
            trains, mk_map, src_kind = _resolve_entity_trains(bundle, rid, use_mua_fallback=use_mua_fallback)
            if src_kind == "mua_fallback":
                mua_fallback_recs.append(rid)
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
            if use_mua_fallback or src_kind == "mua_fallback":
                ent_tag = "channel_mua" if src_kind == "mua_fallback" else "sua"
                tr_df = tr_df.assign(entity_type=ent_tag)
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
            else pd.DataFrame(
                columns=["inference_unit_id", "group", "analysis_label", "n_recordings_in_animal", "delta_rate_hz"]
            )
        )
        animal_slopes = (
            inf.aggregate_to_inference_units(slopes_df, label_column="analysis_scope")
            if not slopes_df.empty
            else pd.DataFrame(
                columns=[
                    "inference_unit_id",
                    "group",
                    "analysis_label",
                    "n_recordings_in_animal",
                    "adaptation_slope_hz_per_trial",
                ]
            )
        )

        slope_stats = (
            inf.compare_groups(
                animal_slopes, value_column="adaptation_slope_hz_per_trial", primary_test=primary_test
            )
            if not animal_slopes.empty
            else pd.DataFrame(
                columns=["analysis_label", "endpoint", "experimental_design", "primary_test", "test_status", "p_value", "fdr_q_value"]
            )
        )
        time_slope_stats = (
            inf.compare_groups(
                animal_slopes, value_column="adaptation_slope_hz_per_min", primary_test=primary_test
            )
            if (
                not animal_slopes.empty
                and "adaptation_slope_hz_per_min" in animal_slopes.columns
                and pd.to_numeric(animal_slopes["adaptation_slope_hz_per_min"], errors="coerce").notna().any()
            )
            else pd.DataFrame()
        )
        own_lmf_stats = (
            inf.compare_groups(
                animal_slopes, value_column="own_last_minus_first_delta_hz", primary_test=primary_test
            )
            if (
                not animal_slopes.empty
                and "own_last_minus_first_delta_hz" in animal_slopes.columns
                and pd.to_numeric(animal_slopes["own_last_minus_first_delta_hz"], errors="coerce").notna().any()
            )
            else pd.DataFrame()
        )
        omnibus_df = (
            inf.repeated_factor_omnibus(animal_trials, value_column="delta_rate_hz")
            if not animal_trials.empty
            else pd.DataFrame(
                columns=["endpoint", "experimental_design", "n_animals", "primary_test", "statistic", "p_value", "test_status"]
            )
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
        pt_norm_pb1 = str(primary_test or "auto").strip().lower()
        paired_pt_pb1 = "paired_t" if pt_norm_pb1 in {"parametric", "paired_t"} else "wilcoxon_paired"
        paired_first_last = (
            inf.paired_contrasts(
                animal_trials,
                [(trial_labels[0], trial_labels[-1])],
                value_column="delta_rate_hz",
                primary_test=paired_pt_pb1,
            )
            if len(trial_labels) >= 2
            else pd.DataFrame()
        )

        writer.write_table("unit_trial_responses", trials_df)
        if not slopes_df.empty:
            writer.write_table("unit_adaptation_slopes", slopes_df)
        writer.write_table("animal_trial_trajectory", animal_trials)
        writer.write_table("animal_adaptation_slopes", animal_slopes)
        writer.write_table("adaptation_slope_statistics", slope_stats)
        if not time_slope_stats.empty:
            writer.write_table("adaptation_time_slope_statistics", time_slope_stats)
        if not own_lmf_stats.empty:
            writer.write_table("own_last_minus_first_statistics", own_lmf_stats)
        writer.write_table("group_x_trial_omnibus", omnibus_df)
        if not paired_first_last.empty:
            writer.write_table("first_vs_last_trial_paired", paired_first_last)

        from ephysflow.downstream import publication

        final_figs = publication.save(
            writer, "adaptation", publication.adaptation,
            trials_df, animal_trials, slopes_df,
            bundle.recordings, norm_ev_name,
            sources=["unit_trial_responses", "animal_trial_trajectory"]
            + (["unit_adaptation_slopes"] if not slopes_df.empty else []),
        )
        # Keep the original filenames available to existing notebooks.
        final_figs += _save_adaptation_figure(writer, animal_trials, norm_ev_name)
        writer.set_extra("expected_analysis_labels", trial_labels)
        writer.set_extra("first_vs_last_trial_rule", "global_trial_labels")
        writer.set_extra("own_last_minus_first_rule", "first_and_last_valid_within_unit")
        if not paired_first_last.empty:
            writer.set_extra("trial_pair_coverage", paired_first_last[
                ["group", "contrast", "n_eligible", "n_pairs", "n_unpaired_dropped"]
            ].to_dict(orient="records"))
        writer.set_extra("has_first_vs_last_paired", not paired_first_last.empty)
        writer.set_extra("has_own_last_minus_first", not own_lmf_stats.empty)
        writer.set_extra("zero_sua_recordings", zero_sua_recs)
        if mua_fallback_recs:
            writer.set_extra("mua_fallback_recordings", mua_fallback_recs)

    return {
        "output_dir": str(final_out),
        "n_trial_labels": len(trial_labels),
        "zero_sua_recordings": zero_sua_recs,
        "mua_fallback_recordings": mua_fallback_recs,
        "figures": final_figs,
    }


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
    parser.add_argument("--primary-test", default="auto")
    parser.add_argument("--use-mua-fallback", action="store_true", default=False)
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
        primary_test=args.primary_test,
        use_mua_fallback=args.use_mua_fallback,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
