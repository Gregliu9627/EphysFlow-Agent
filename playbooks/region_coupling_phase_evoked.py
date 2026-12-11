#!/usr/bin/env python3
"""Playbook 3: Region-Aware LFP Spectral, Region-Pair Coupling & Causal Phase-Evoked Response.

Key Guarantees:
1. Resolves brain regions strictly by `(recording_id, stream_id, channel_id)` first
   (including constituent-aware bipolar `'WB01-WB02'` / `'CA1-1-CA1-2'` resolution),
   falling back to global `("", stream_id, channel_id)` ONLY when `recording_id` is blank.
2. Consumes locked `bundle.lfp_coupling(rid)` to export region-pair coupling
   (`coherence`, `imaginary_coherence`, `wpli_debiased`, `plv`, `ppc`, `orth_aec`)
   stratified by canonical `region_pair` and `pair_scope`.
3. Consumes locked forward-only `bundle.event_pre_onset_phases(rid)` (or custom-band
   `bundle.compute_event_pre_onset_phases`) + `bundle.unit_spike_trains(rid)` to compute
   causal pre-stimulus phase vs evoked response probability, first-spike latency,
   modulation depth, and phase PPC (`phase_evoked_ppc_statistics`), plus Spike-Field PPC.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from ephysflow.downstream import (
    CustomAnalysisWriter,
    ExposureClock,
    SubjectInferenceEngine,
    has_sufficient_valid_duration,
    load_canonical_bundle,
    validate_min_valid_fraction,
)
from ephysflow.intervals import mask_times_to_intervals, total_interval_duration
from ephysflow.lfp import pairwise_phase_consistency

try:
    from ._common import (
        build_geometry_xy_map,
        select_single_phase_lfp_channel,
        split_lfp_constituents as _split_lfp_constituents,
    )
except ImportError:
    from _common import (  # type: ignore[no-redef]
        build_geometry_xy_map,
        select_single_phase_lfp_channel,
        split_lfp_constituents as _split_lfp_constituents,
    )

_LEGACY_OWNED_FILES: tuple[str, ...] = (
    "lfp_region_band_channels.parquet",
    "lfp_region_band_channels.csv",
    "animal_lfp_region_bands.parquet",
    "animal_lfp_region_bands.csv",
    "lfp_region_band_statistics.parquet",
    "lfp_region_band_statistics.csv",
    "lfp_region_band_abs_statistics.parquet",
    "lfp_region_band_abs_statistics.csv",
    "group_x_band_omnibus.parquet",
    "group_x_band_omnibus.csv",
    "animal_lfp_aperiodic.parquet",
    "animal_lfp_aperiodic.csv",
    "lfp_aperiodic_statistics.parquet",
    "lfp_aperiodic_statistics.csv",
    "animal_lfp_aperiodic_by_region.parquet",
    "animal_lfp_aperiodic_by_region.csv",
    "lfp_aperiodic_region_statistics.parquet",
    "lfp_aperiodic_region_statistics.csv",
    "lfp_region_pair_coupling.parquet",
    "lfp_region_pair_coupling.csv",
    "animal_lfp_coupling.parquet",
    "animal_lfp_coupling.csv",
    "lfp_coupling_statistics.parquet",
    "lfp_coupling_statistics.csv",
    "lfp_wpli_coupling_statistics.parquet",
    "lfp_wpli_coupling_statistics.csv",
    "unit_phase_evoked_summary.parquet",
    "unit_phase_evoked_summary.csv",
    "animal_phase_evoked_summary.parquet",
    "animal_phase_evoked_summary.csv",
    "phase_evoked_statistics.parquet",
    "phase_evoked_statistics.csv",
    "phase_evoked_modulation_statistics.parquet",
    "phase_evoked_modulation_statistics.csv",
    "phase_evoked_ppc_statistics.parquet",
    "phase_evoked_ppc_statistics.csv",
    "unit_spike_field_ppc.parquet",
    "unit_spike_field_ppc.csv",
    "animal_spike_field_ppc.parquet",
    "animal_spike_field_ppc.csv",
    "spike_field_ppc_statistics.parquet",
    "spike_field_ppc_statistics.csv",
    "figures/region_lfp_band_power.png",
    "figures/region_lfp_band_power.svg",
)


def _build_region_lookup(
    regions_df: pd.DataFrame,
    *,
    stream_id: str = "LFP",
    allow_wbc_fallback: bool = False,
) -> tuple[dict[tuple[str, str], str], dict[str, str]]:
    """Return `(per_recording_map[(rec_id, ch_id)], global_map[ch_id])` with strict stream precedence."""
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


def _resolve_region_for_recording(
    bundle: Any,
    rec_id: str,
    ch_id: str,
    lfp_strict: tuple[dict[tuple[str, str], str], dict[str, str]],
    lfp_from_wbc: tuple[dict[tuple[str, str], str], dict[str, str]],
) -> str:
    rid_s = str(rec_id).strip()
    cid_s = str(ch_id).strip()
    src_dom = bundle.lfp_source_domain(rid_s) if hasattr(bundle, "lfp_source_domain") else "WBC"
    per_rec, glob = lfp_from_wbc if str(src_dom).upper() == "WBC" else lfp_strict
    direct = per_rec.get((rid_s, cid_s), glob.get(cid_s, ""))
    if direct:
        return direct
    if "-" in cid_s:
        known = {c for (r, c) in per_rec.keys() if r == rid_s} | set(glob.keys())
        parts = _split_lfp_constituents(cid_s, known)
        if len(parts) >= 2:
            part_regs = [per_rec.get((rid_s, p), glob.get(p, "")) for p in parts]
            if all(part_regs) and len(set(part_regs)) == 1:
                return part_regs[0]
    return "unmapped"


def _select_band_power_metric(df: pd.DataFrame) -> str:
    """Choose primary relative band power column; when Nyquist < 100 Hz, use covered fraction only if Nyquist is uniform."""
    if "band_power_fraction" in df.columns and pd.to_numeric(df["band_power_fraction"], errors="coerce").notna().any():
        return "band_power_fraction"
    nyq = (
        pd.to_numeric(df["nyquist_hz"], errors="coerce").dropna().to_numpy(float)
        if "nyquist_hz" in df.columns
        else np.empty(0, dtype=float)
    )
    uniform_nyq = bool(nyq.size > 0 and (float(np.max(nyq)) - float(np.min(nyq))) <= 0.5)
    if (
        uniform_nyq
        and "covered_band_power_fraction" in df.columns
        and pd.to_numeric(df["covered_band_power_fraction"], errors="coerce").notna().any()
    ):
        return "covered_band_power_fraction"
    return "band_power"


def _save_lfp_figure(writer: CustomAnalysisWriter, animal_bp: pd.DataFrame) -> list[str]:
    if animal_bp.empty:
        return []
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    val_col = _select_band_power_metric(animal_bp)
    labels = list(dict.fromkeys(animal_bp["analysis_label"].astype(str)))
    groups = list(dict.fromkeys(animal_bp["group"].astype(str)))
    palette = ["#2563eb", "#dc2626", "#059669", "#d97706"]
    base = np.arange(len(labels), dtype=float)
    width = 0.72 / max(1, len(groups))
    offsets = np.linspace(-0.36 + width / 2, 0.36 - width / 2, len(groups)) if len(groups) > 1 else [0.0]

    fig, ax = plt.subplots(figsize=(max(6.2, 1.2 * len(labels)), 4.2), dpi=180)
    try:
        for gi, grp in enumerate(groups):
            color = palette[gi % len(palette)]
            sub = animal_bp.loc[animal_bp["group"].astype(str) == grp]
            means, sems = [], []
            for lab in labels:
                vals = pd.to_numeric(
                    sub.loc[sub["analysis_label"].astype(str) == lab, val_col], errors="coerce"
                ).dropna().to_numpy(float)
                means.append(float(np.mean(vals)) if vals.size else np.nan)
                sems.append(float(np.std(vals, ddof=1) / np.sqrt(vals.size)) if vals.size >= 2 else 0.0)
            ax.bar(base + offsets[gi], means, width=width * 0.85, yerr=sems, color=color, alpha=0.72, label=grp, capsize=3)
        ax.set_xticks(base)
        ax.set_xticklabels(labels, rotation=22, ha="right", fontsize=8.5)
        if val_col == "band_power_fraction":
            ylabel = "Relative Band Power Fraction (1–100 Hz)"
        elif val_col == "covered_band_power_fraction":
            ylabel = "Covered-Range Band Power Fraction"
        else:
            ylabel = "Band Power (uV^2)"
        ax.set_ylabel(ylabel)
        ax.set_title("Region-Aware LFP Relative Band Power (Animal-Level)")
        ax.legend(frameon=False, fontsize=8.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        saved_paths = writer.save_figure("region_lfp_band_power", fig, formats=("png", "svg"), dpi=180, close=True)
        return [str((writer.output_dir / "figures" / p.name).resolve()) for p in saved_paths]
    except Exception:
        plt.close(fig)
        raise


def _validate_causal_evoked_window_ms(evoked_window_ms: Any) -> tuple[float, float]:
    """Enforce finite causal post-onset evoked window `0.0 <= start_ms < stop_ms` before any output write."""
    if not isinstance(evoked_window_ms, (list, tuple)) or len(evoked_window_ms) != 2:
        raise ValueError(
            f"evoked_window_ms must be a 2-element (start_ms, stop_ms) pair; got {evoked_window_ms!r}."
        )
    try:
        start_ms = float(evoked_window_ms[0])
        stop_ms = float(evoked_window_ms[1])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"evoked_window_ms endpoints must be numeric; got {evoked_window_ms!r}.") from exc
    if not (np.isfinite(start_ms) and np.isfinite(stop_ms)):
        raise ValueError(f"evoked_window_ms endpoints must be finite; got ({start_ms!r}, {stop_ms!r}).")
    if start_ms < 0.0 or stop_ms <= start_ms:
        raise ValueError(
            f"Causal phase-evoked response window requires 0.0 <= start_ms < stop_ms (post-onset); "
            f"got ({start_ms}, {stop_ms}) ms."
        )
    return start_ms, stop_ms


def _derive_phase_band_tag(sub_ph: pd.DataFrame, phase_band_hz: tuple[float, float] | None) -> str:
    if phase_band_hz is not None:
        return f"pre_onset_{float(phase_band_hz[0]):g}_{float(phase_band_hz[1]):g}Hz_evoked"
    for lo_col, hi_col in (("phase_band_lo_hz", "phase_band_hi_hz"), ("band_lo_hz", "band_hi_hz")):
        if lo_col in sub_ph.columns and hi_col in sub_ph.columns:
            lo_vals = pd.to_numeric(sub_ph[lo_col], errors="coerce").dropna().unique()
            hi_vals = pd.to_numeric(sub_ph[hi_col], errors="coerce").dropna().unique()
            if lo_vals.size == 1 and hi_vals.size == 1:
                lo_v, hi_v = float(lo_vals[0]), float(hi_vals[0])
                if np.isfinite(lo_v) and np.isfinite(hi_v) and 0.0 < lo_v < hi_v:
                    if abs(lo_v - 4.0) <= 1e-6 and abs(hi_v - 8.0) <= 1e-6:
                        return "pre_onset_theta_evoked"
                    return f"pre_onset_{lo_v:g}_{hi_v:g}Hz_evoked"
    return "pre_onset_theta_evoked"


def _compute_phase_evoked_from_bundle(
    bundle: Any,
    *,
    event_name: str | None = None,
    evoked_window_ms: tuple[float, float] = (0.0, 200.0),
    n_phase_bins: int = 4,
    min_valid_fraction: float = 0.5,
    phase_band_hz: tuple[float, float] | None = None,
) -> pd.DataFrame:
    """Compute forward-only pre-onset phase vs evoked spike probability, latency, modulation depth & PPC per unit."""
    start_ms, stop_ms = _validate_causal_evoked_window_ms(evoked_window_ms)
    valid_mvf = validate_min_valid_fraction(min_valid_fraction)
    if event_name is not None:
        req_name = str(event_name).strip()
        avail_names = (
            set(bundle.events["event_name"].astype(str).str.strip())
            if not bundle.events.empty and "event_name" in bundle.events.columns
            else set()
        )
        if req_name not in avail_names:
            raise ValueError(
                f"Requested event_name={req_name!r} not found in locked bundle.events (available: {sorted(avail_names)})."
            )

    regions_df = getattr(bundle, "regions", pd.DataFrame())
    lfp_strict = _build_region_lookup(regions_df, stream_id="LFP", allow_wbc_fallback=False)
    lfp_from_wbc = _build_region_lookup(regions_df, stream_id="LFP", allow_wbc_fallback=True)
    wbc_reg_lookup = _build_region_lookup(regions_df, stream_id="WBC", allow_wbc_fallback=False)

    def _safe_lfp_region(rid_s: str, cid_s: str) -> str:
        return _resolve_region_for_recording(bundle, rid_s, cid_s, lfp_strict, lfp_from_wbc)

    def _safe_unit_region(rid_s: str, cid_s: str) -> str:
        if not cid_s:
            return "unmapped"
        pr_m, gl_m = wbc_reg_lookup
        reg_w = pr_m.get((rid_s, cid_s), gl_m.get(cid_s, "unmapped"))
        if reg_w != "unmapped":
            return reg_w
        src_dom_u = str(bundle.lfp_source_domain(rid_s)).strip().upper() if hasattr(bundle, "lfp_source_domain") else "WBC"
        if src_dom_u == "WBC":
            return _safe_lfp_region(rid_s, cid_s)
        return "unmapped"

    def _circular_mean_phase_rad(series: pd.Series) -> float:
        arr = pd.to_numeric(series, errors="coerce").dropna().to_numpy(float)
        if arr.size == 0:
            return float("nan")
        z = np.mean(np.exp(1j * arr))
        if not np.isfinite(z.real) or not np.isfinite(z.imag) or float(np.abs(z)) <= 1.0e-6:
            return float("nan")
        return float(np.angle(z))

    w_s = start_ms / 1000.0
    w_e = stop_ms / 1000.0
    decl_w = w_e - w_s
    geom_df_b = getattr(bundle, "geometry", None)
    rows: list[dict[str, Any]] = []
    for rid in bundle.recording_ids:
        geom_xy = build_geometry_xy_map(geom_df_b, recording_id=rid)
        if phase_band_hz is not None:
            ph_df = bundle.compute_event_pre_onset_phases(
                rid,
                band_hz=(float(phase_band_hz[0]), float(phase_band_hz[1])),
                event_name=event_name,
            )
        else:
            ph_df = bundle.event_pre_onset_phases(rid)
        if ph_df is None or ph_df.empty:
            continue
        work_ph = ph_df.copy()
        if "event_name" not in work_ph.columns:
            work_ph["event_name"] = "default_event"
        work_ph["event_name"] = work_ph["event_name"].fillna("").astype(str).str.strip()
        if event_name is not None:
            work_ph = work_ph.loc[work_ph["event_name"] == str(event_name).strip()]
        valid_ph = work_ph.dropna(subset=["phase_rad"])
        if valid_ph.empty:
            continue

        clock = ExposureClock.from_bundle(bundle, rid, domain="WBC")
        units_df = bundle.curated_units(rid)
        mk_map = (
            dict(zip(units_df["unit_key"].astype(str), units_df["mask_key"].astype(str)))
            if not units_df.empty and "mask_key" in units_df.columns
            else {}
        )
        pk_ch_map: dict[str, str] = {}
        if not units_df.empty and "unit_key" in units_df.columns:
            for ur in units_df.itertuples(index=False):
                uk_s = str(getattr(ur, "unit_key", "")).strip()
                pch = str(
                    getattr(ur, "peak_channel_id", "") or getattr(ur, "channel_id", "") or getattr(ur, "mask_key", "") or ""
                ).strip()
                if uk_s and pch:
                    pk_ch_map[uk_s] = pch
        trains = bundle.unit_spike_trains(rid)
        known_u_chs = set(pk_ch_map.values())
        known_unipolar_chs: set[str] = (
            known_u_chs
            | set(geom_xy.keys())
            | {cid for (r_k, cid) in lfp_from_wbc[0] if r_k == str(rid)}
            | set(lfp_from_wbc[1].keys())
            | {cid for (r_k, cid) in lfp_strict[0] if r_k == str(rid)}
            | set(lfp_strict[1].keys())
        )
        for qc_attr in ("channel_qc", "lfp_channel_qc"):
            qc_fn = getattr(bundle, qc_attr, None)
            if callable(qc_fn):
                try:
                    qc_df_u = qc_fn(rid)
                    if qc_df_u is not None and not qc_df_u.empty and "channel_id" in qc_df_u.columns:
                        known_unipolar_chs.update(
                            str(c).strip() for c in qc_df_u["channel_id"].dropna().tolist() if str(c).strip()
                        )
                except Exception:
                    pass

        has_ch_col = "channel_id" in valid_ph.columns
        for ev_nm, sub_ph in valid_ph.groupby("event_name", sort=False):
            sub_ph = sub_ph.copy()
            if has_ch_col:
                sub_ph["_ch_str"] = sub_ph["channel_id"].fillna("").astype(str).str.strip()
                avail_lfp_chs = sorted({c for c in sub_ph["_ch_str"].tolist() if c})
                lfp_reg_by_ch = {c: _safe_lfp_region(str(rid), c) for c in avail_lfp_chs}
                constituents_by_lfp = {
                    c: _split_lfp_constituents(c, known_unipolar_chs) for c in avail_lfp_chs
                }
                phase_by_ch = {
                    c: grp_c[["event_id", "event_time_s", "phase_rad"]]
                    .drop_duplicates(subset=["event_id", "event_time_s"])
                    .sort_values("event_time_s")
                    for c, grp_c in sub_ph.groupby("_ch_str", sort=False)
                }
            else:
                avail_lfp_chs = []
                lfp_reg_by_ch = {}
                constituents_by_lfp = {}
                phase_by_ch = {}

            rec_ev_phase = (
                sub_ph.groupby(["event_id", "event_time_s"], as_index=False)["phase_rad"]
                .agg(_circular_mean_phase_rad)
                .dropna(subset=["phase_rad"])
                .sort_values("event_time_s")
            )
            band_tag = _derive_phase_band_tag(sub_ph, phase_band_hz)
            scope_label = f"{band_tag}__{ev_nm}" if ev_nm else band_tag

            reg_ev_phase_cache: dict[str, pd.DataFrame] = {}
            for uk, spikes in trains.items():
                uk_s = str(uk)
                u_ch = pk_ch_map.get(uk_s, "")
                u_reg = _safe_unit_region(str(rid), u_ch)
                if has_ch_col and avail_lfp_chs:
                    chosen_lfp_ch, pair_scope = select_single_phase_lfp_channel(
                        u_ch,
                        u_reg,
                        avail_lfp_chs,
                        lfp_reg_by_ch=lfp_reg_by_ch,
                        constituents_by_lfp=constituents_by_lfp,
                        geom_xy=geom_xy,
                    )
                    if chosen_lfp_ch:
                        ev_phase = phase_by_ch.get(chosen_lfp_ch, pd.DataFrame())
                    elif pair_scope == "same_region" and u_reg and u_reg != "unmapped":
                        if u_reg not in reg_ev_phase_cache:
                            reg_chs = [c for c in avail_lfp_chs if lfp_reg_by_ch.get(c, "unmapped") == u_reg]
                            reg_ev_phase_cache[u_reg] = (
                                sub_ph.loc[sub_ph["_ch_str"].isin(reg_chs)]
                                .groupby(["event_id", "event_time_s"], as_index=False)["phase_rad"]
                                .agg(_circular_mean_phase_rad)
                                .dropna(subset=["phase_rad"])
                                .sort_values("event_time_s")
                            )
                        ev_phase = reg_ev_phase_cache[u_reg]
                    else:
                        ev_phase = rec_ev_phase
                else:
                    ev_phase = rec_ev_phase
                    pair_scope = "recording_fallback"

                if ev_phase.empty:
                    continue

                ev_times = ev_phase["event_time_s"].to_numpy(float)
                ev_rads = ev_phase["phase_rad"].to_numpy(float)
                ev_deg = np.degrees(ev_rads) % 360.0
                bin_idx = np.clip((ev_deg / (360.0 / n_phase_bins)).astype(int), 0, n_phase_bins - 1)

                sp = np.sort(np.asarray(spikes, dtype=float))
                mk = mk_map.get(uk_s)
                obs_mask = np.zeros(len(ev_times), dtype=bool)
                responded = np.zeros(len(ev_times), dtype=bool)
                latencies_ms: list[float] = []
                for i, t0 in enumerate(ev_times):
                    spans = clock.clean_spans(t0 + w_s, t0 + w_e, mask_key=mk)
                    val_dur = total_interval_duration(spans)
                    if not has_sufficient_valid_duration(val_dur, decl_w, valid_mvf):
                        continue
                    obs_mask[i] = True
                    if sp.size and spans:
                        kept = sp[mask_times_to_intervals(sp, spans)]
                        if kept.size:
                            responded[i] = True
                            latencies_ms.append(float((kept[0] - t0) * 1000.0))

                n_obs = int(np.count_nonzero(obs_mask))
                bin_probs = []
                for b in range(n_phase_bins):
                    sel = obs_mask & (bin_idx == b)
                    if int(np.count_nonzero(sel)) >= 2:
                        bin_probs.append(float(np.mean(responded[sel])))
                mean_p = float(np.mean(bin_probs)) if bin_probs else np.nan
                mod_depth = (
                    float((max(bin_probs) - min(bin_probs)) / mean_p)
                    if (n_obs >= 6 and len(bin_probs) >= 2 and np.isfinite(mean_p) and mean_p > 0)
                    else np.nan
                )
                resp_phases = ev_rads[obs_mask & responded]
                ph_ppc = pairwise_phase_consistency(resp_phases) if resp_phases.size >= 5 else np.nan
                stim_ph_ppc = pairwise_phase_consistency(ev_rads[obs_mask]) if n_obs >= 5 else np.nan
                rows.append(
                    {
                        "recording_id": rid,
                        "unit_key": uk_s,
                        "event_name": str(ev_nm),
                        "phase_scope": scope_label,
                        "lfp_pairing_scope": pair_scope,
                        "n_events_with_phase": int(len(ev_times)),
                        "n_observable_events": n_obs,
                        "evoked_response_probability": float(np.mean(responded[obs_mask])) if n_obs > 0 else np.nan,
                        "median_first_spike_latency_ms": float(np.median(latencies_ms)) if latencies_ms else np.nan,
                        "phase_modulation_depth_prob": mod_depth,
                        "phase_ppc": ph_ppc,
                        "stimulus_phase_ppc": stim_ph_ppc,
                    }
                )
    return pd.DataFrame(rows)


def run_region_lfp_coupling(
    derivatives: str | Path,
    output_dir: str | Path,
    *,
    event_name: str | None = None,
    evoked_window_ms: tuple[float, float] = (0.0, 200.0),
    min_valid_fraction: float = 0.5,
    minimum_n_for_test: int = 6,
    primary_test: str = "auto",
    phase_band_hz: tuple[float, float] | None = None,
) -> dict[str, Any]:
    start_ms, stop_ms = _validate_causal_evoked_window_ms(evoked_window_ms)
    valid_mvf = validate_min_valid_fraction(min_valid_fraction)
    valid_ev_win = (start_ms, stop_ms)
    if phase_band_hz is not None:
        if not isinstance(phase_band_hz, (list, tuple)) or len(phase_band_hz) != 2:
            raise ValueError(f"phase_band_hz must be a 2-tuple (lo_hz, hi_hz); got {phase_band_hz!r}")
        p_lo, p_hi = float(phase_band_hz[0]), float(phase_band_hz[1])
        if not (np.isfinite(p_lo) and np.isfinite(p_hi) and 0.0 < p_lo < p_hi):
            raise ValueError(f"phase_band_hz must satisfy finite 0 < lo_hz < hi_hz; got {phase_band_hz!r}")
        phase_band_hz = (p_lo, p_hi)

    bundle = load_canonical_bundle(derivatives, verify_hashes=True)
    norm_ev_name: str | None = None
    if event_name is not None:
        req_ev = str(event_name).strip()
        avail_ev = (
            set(bundle.events["event_name"].astype(str).str.strip())
            if not bundle.events.empty and "event_name" in bundle.events.columns
            else set()
        )
        if not req_ev or req_ev not in avail_ev:
            raise ValueError(
                f"Requested event_name={event_name!r} not found in locked bundle.events (available: {sorted(avail_ev)})."
            )
        norm_ev_name = req_ev
    final_out = Path(output_dir).expanduser().resolve()

    run_cfg: dict[str, Any] = {
        "event_name": norm_ev_name,
        "evoked_window_ms": list(valid_ev_win),
        "min_valid_fraction": valid_mvf,
        "n_phase_bins": 4,
        "minimum_n_for_test": minimum_n_for_test,
        "primary_test": str(primary_test),
    }
    if phase_band_hz is not None:
        run_cfg["phase_band_hz"] = [float(phase_band_hz[0]), float(phase_band_hz[1])]

    with CustomAnalysisWriter(
        bundle,
        final_out,
        command="playbook:region_coupling_phase_evoked",
        config=run_cfg,
        script_path=Path(__file__).resolve(),
        legacy_owned_files=_LEGACY_OWNED_FILES,
    ) as writer:
        bp_parts, ap_parts, cpl_parts = [], [], []
        for rid in bundle.recording_ids:
            bp = bundle.lfp_band_power(rid)
            if bp is not None and not bp.empty:
                bp_parts.append(bp)
            ap = bundle.lfp_aperiodic(rid)
            if ap is not None and not ap.empty:
                ap_parts.append(ap)
            cpl = bundle.lfp_coupling(rid)
            if cpl is not None and not cpl.empty:
                cpl_parts.append(cpl)
        if not bp_parts:
            raise ValueError("No LFP band-power artifacts found in locked bundle.")

        lfp_strict = _build_region_lookup(bundle.regions, stream_id="LFP", allow_wbc_fallback=False)
        lfp_from_wbc = _build_region_lookup(bundle.regions, stream_id="LFP", allow_wbc_fallback=True)
        has_regions = any(
            _resolve_region_for_recording(bundle, rid, cid, lfp_strict, lfp_from_wbc) != "unmapped"
            for bp in bp_parts
            for rid, cid in zip(bp["recording_id"].astype(str), bp["channel_id"].astype(str))
        )

        bp_all = pd.concat(bp_parts, ignore_index=True)
        bp_all["region"] = [
            _resolve_region_for_recording(bundle, rid, cid, lfp_strict, lfp_from_wbc)
            for rid, cid in zip(bp_all["recording_id"].astype(str), bp_all["channel_id"].astype(str))
        ]
        if has_regions:
            bp_all["region_band"] = bp_all["region"].astype(str) + "__" + bp_all["band"].astype(str)
            bp_for_agg = bp_all.loc[bp_all["region"].astype(str) != "unmapped"].copy()
            label_col = "region_band"
        else:
            bp_for_agg = bp_all
            label_col = "band"

        inf = SubjectInferenceEngine(
            bundle.recordings,
            experimental_design=bundle.experimental_design,
            minimum_n_for_test=minimum_n_for_test,
        )
        animal_bp = inf.aggregate_to_inference_units(bp_for_agg, label_column=label_col)
        bp_stats = inf.compare_groups(animal_bp, value_column="band_power_fraction", primary_test=primary_test)
        omnibus = inf.repeated_factor_omnibus(animal_bp, value_column="band_power_fraction")

        writer.write_table("lfp_region_band_channels", bp_all)
        writer.write_table("animal_lfp_region_bands", animal_bp)
        writer.write_table("lfp_region_band_statistics", bp_stats)
        writer.write_table("group_x_band_omnibus", omnibus)
        if pd.to_numeric(animal_bp["band_power_fraction"], errors="coerce").isna().all():
            alt_bp_col = _select_band_power_metric(animal_bp)
            if alt_bp_col in animal_bp.columns:
                bp_abs_stats = inf.compare_groups(animal_bp, value_column=alt_bp_col, primary_test=primary_test)
                writer.write_table("lfp_region_band_abs_statistics", bp_abs_stats)

        if ap_parts:
            from ephysflow.lfp import resolve_aperiodic_fit_labels

            ap_all = pd.concat(ap_parts, ignore_index=True)
            ap_all["region"] = [
                _resolve_region_for_recording(bundle, rid, cid, lfp_strict, lfp_from_wbc)
                for rid, cid in zip(ap_all["recording_id"].astype(str), ap_all["channel_id"].astype(str))
            ]
            ap_all["aperiodic_fit_range"] = resolve_aperiodic_fit_labels(ap_all, bundle=bundle)
            animal_ap = inf.aggregate_to_inference_units(ap_all, label_column="aperiodic_fit_range")
            ap_stats = inf.compare_groups(animal_ap, value_column="aperiodic_exponent", primary_test=primary_test)
            writer.write_table("animal_lfp_aperiodic", animal_ap)
            writer.write_table("lfp_aperiodic_statistics", ap_stats)
            if has_regions:
                ap_mapped = ap_all.loc[ap_all["region"].astype(str) != "unmapped"].copy()
                if not ap_mapped.empty:
                    ap_mapped["region_aperiodic"] = (
                        ap_mapped["region"].astype(str) + "__" + ap_mapped["aperiodic_fit_range"].astype(str)
                    )
                    animal_ap_reg = inf.aggregate_to_inference_units(ap_mapped, label_column="region_aperiodic")
                    ap_reg_stats = inf.compare_groups(
                        animal_ap_reg, value_column="aperiodic_exponent", primary_test=primary_test
                    )
                    writer.write_table("animal_lfp_aperiodic_by_region", animal_ap_reg)
                    writer.write_table("lfp_aperiodic_region_statistics", ap_reg_stats)

        # Region-aware LFP pairwise coupling
        has_coupling = False
        if cpl_parts:
            cpl_all = pd.concat(cpl_parts, ignore_index=True)
            reg_i = [
                _resolve_region_for_recording(bundle, rid, ci, lfp_strict, lfp_from_wbc)
                for rid, ci in zip(cpl_all["recording_id"].astype(str), cpl_all["channel_i"].astype(str))
            ]
            reg_j = [
                _resolve_region_for_recording(bundle, rid, cj, lfp_strict, lfp_from_wbc)
                for rid, cj in zip(cpl_all["recording_id"].astype(str), cpl_all["channel_j"].astype(str))
            ]
            cpl_all["region_i"] = reg_i
            cpl_all["region_j"] = reg_j
            cpl_all["region_pair"] = ["|".join(sorted((a, b))) for a, b in zip(reg_i, reg_j)]
            cpl_all["pair_scope"] = [
                "unmapped" if (a == "unmapped" or b == "unmapped") else ("within_region" if a == b else "between_region")
                for a, b in zip(reg_i, reg_j)
            ]
            has_mapped_cpl_pairs = has_regions and bool((cpl_all["pair_scope"] != "unmapped").any())
            cpl_all["pair_band_label"] = (
                cpl_all["region_pair"].astype(str) + "__" + cpl_all["band"].astype(str)
                if has_mapped_cpl_pairs
                else cpl_all["band"].astype(str)
            )
            cpl_for_agg_src = (
                cpl_all.loc[cpl_all["pair_scope"] != "unmapped"].copy() if has_mapped_cpl_pairs else cpl_all
            )
            cpl_for_agg = cpl_for_agg_src.assign(
                channel_id=cpl_for_agg_src["channel_i"].astype(str) + "|" + cpl_for_agg_src["channel_j"].astype(str)
            )
            animal_cpl = inf.aggregate_to_inference_units(cpl_for_agg, label_column="pair_band_label")
            cpl_stats = inf.compare_groups(animal_cpl, value_column="coherence", primary_test=primary_test)
            writer.write_table("lfp_region_pair_coupling", cpl_all)
            writer.write_table("animal_lfp_coupling", animal_cpl)
            writer.write_table("lfp_coupling_statistics", cpl_stats)
            if "wpli_debiased" in animal_cpl.columns:
                wpli_stats = inf.compare_groups(animal_cpl, value_column="wpli_debiased", primary_test=primary_test)
                writer.write_table("lfp_wpli_coupling_statistics", wpli_stats)
            has_coupling = True

        # Causal pre-onset slow-wave phase vs evoked spiking (filtered or stratified by event_name!)
        phase_evoked_units = _compute_phase_evoked_from_bundle(
            bundle,
            event_name=norm_ev_name,
            evoked_window_ms=valid_ev_win,
            min_valid_fraction=valid_mvf,
            phase_band_hz=phase_band_hz,
        )
        has_phase_evoked = False
        if not phase_evoked_units.empty:
            animal_pe = inf.aggregate_to_inference_units(phase_evoked_units, label_column="phase_scope")
            pe_stats = inf.compare_groups(
                animal_pe, value_column="evoked_response_probability", primary_test=primary_test
            )
            writer.write_table("unit_phase_evoked_summary", phase_evoked_units)
            writer.write_table("animal_phase_evoked_summary", animal_pe)
            writer.write_table("phase_evoked_statistics", pe_stats)
            if "phase_modulation_depth_prob" in animal_pe.columns:
                pe_mod_stats = inf.compare_groups(
                    animal_pe, value_column="phase_modulation_depth_prob", primary_test=primary_test
                )
                writer.write_table("phase_evoked_modulation_statistics", pe_mod_stats)
            if (
                "phase_ppc" in animal_pe.columns
                and pd.to_numeric(animal_pe["phase_ppc"], errors="coerce").notna().any()
            ):
                pe_ppc_stats = inf.compare_groups(animal_pe, value_column="phase_ppc", primary_test=primary_test)
                writer.write_table("phase_evoked_ppc_statistics", pe_ppc_stats)
            has_phase_evoked = True

        # Section B: Locked or custom-band unbiased Spike-Field PPC
        has_spike_field_ppc = False
        ppc_parts = []
        if phase_band_hz is not None and hasattr(bundle, "compute_spike_field_ppc"):
            custom_ppc_key = f"custom_{float(phase_band_hz[0]):g}_{float(phase_band_hz[1]):g}Hz"
            for rid in bundle.recording_ids:
                if bundle.lfp_traces(rid) is not None:
                    ppc_r = bundle.compute_spike_field_ppc(rid, bands={custom_ppc_key: phase_band_hz})
                    if ppc_r is not None and not ppc_r.empty:
                        ppc_parts.append(ppc_r)
        elif hasattr(bundle, "spike_field_ppc"):
            for rid in bundle.recording_ids:
                ppc_r = bundle.spike_field_ppc(rid)
                if ppc_r is not None and not ppc_r.empty:
                    ppc_parts.append(ppc_r)
        if ppc_parts:
            ppc_all = pd.concat(ppc_parts, ignore_index=True)
            animal_ppc = inf.aggregate_to_inference_units(ppc_all, label_column="band")
            ppc_stats = inf.compare_groups(animal_ppc, value_column="spike_field_ppc", primary_test=primary_test)
            writer.write_table("unit_spike_field_ppc", ppc_all)
            writer.write_table("animal_spike_field_ppc", animal_ppc)
            writer.write_table("spike_field_ppc_statistics", ppc_stats)
            has_spike_field_ppc = True

        final_figs = _save_lfp_figure(writer, animal_bp)
        writer.set_extra("has_aperiodic", bool(ap_parts))
        writer.set_extra("has_coupling", has_coupling)
        writer.set_extra("has_phase_evoked", has_phase_evoked)
        writer.set_extra("has_spike_field_ppc", has_spike_field_ppc)

    return {
        "output_dir": str(final_out),
        "has_coupling": has_coupling,
        "has_phase_evoked": has_phase_evoked,
        "has_spike_field_ppc": has_spike_field_ppc,
        "figures": final_figs,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--derivatives", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--event-name",
        default=None,
        help="Optional target stimulus event_name (stratifies per event_name if omitted).",
    )
    parser.add_argument("--evoked-start-ms", type=float, default=0.0, help="Causal post-onset response window start in ms (>= 0).")
    parser.add_argument("--evoked-stop-ms", type=float, default=200.0, help="Causal post-onset response window stop in ms (> start).")
    parser.add_argument("--min-valid-fraction", type=float, default=0.5, help="Minimum unmasked fraction of evoked window required per trial.")
    parser.add_argument("--phase-band-lo", type=float, default=None, help="Optional custom causal phase band low cutoff (Hz) via locked 1 kHz LFP trace.")
    parser.add_argument("--phase-band-hi", type=float, default=None, help="Optional custom causal phase band high cutoff (Hz) via locked 1 kHz LFP trace.")
    parser.add_argument("--min-n", type=int, default=6)
    parser.add_argument("--primary-test", default="auto")
    args = parser.parse_args(argv)
    if (args.phase_band_lo is None) != (args.phase_band_hi is None):
        parser.error("Provide BOTH --phase-band-lo and --phase-band-hi together (or omit both).")
    custom_band = (
        (float(args.phase_band_lo), float(args.phase_band_hi))
        if (args.phase_band_lo is not None and args.phase_band_hi is not None)
        else None
    )
    run_region_lfp_coupling(
        args.derivatives,
        args.output_dir,
        event_name=args.event_name,
        evoked_window_ms=(args.evoked_start_ms, args.evoked_stop_ms),
        min_valid_fraction=args.min_valid_fraction,
        minimum_n_for_test=args.min_n,
        primary_test=args.primary_test,
        phase_band_hz=custom_band,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
