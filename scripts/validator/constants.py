"""Shared constants, issue constructors, table discovery, and manifest filter helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ephysflow.contracts import read_table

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
        "stimulus_phase_ppc",
        "evoked_response_probability",
        "adaptation_slope_hz_per_trial",
        "adaptation_slope_hz_per_min",
        "own_last_minus_first_delta_hz",
        "own_valid_trial_span",
        "own_delta_hz_per_trial_span",
        "t50_onset_s",
        "t50_peak_onset_s",
        "steady_state_rate_hz",
        "steady_state_delta_hz",
        "plateau_iqr_hz",
        "peak_delta_hz",
        "t_peak_s",
        "cluster_fraction",
        "inference_unit_id",
    }
)
_EPHYS_DOMAIN_METRIC_COLS = _PIPELINE_METRIC_COLS - {"inference_unit_id"}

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
    "own_last_minus_first_",
    "burst_rate_",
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
_KNOWN_PHASE_STEMS = frozenset(
    {
        "animal_phase_summary",
        "unit_phase_summary",
        "unit_phase_rates",
        "phase_paired_statistics",
        "paired_phase_contrasts",
        "burst_rate_statistics",
        "group_x_phase_omnibus",
        "sub_animal_phase_summary",
        "sub_animal_paired_phase_contrasts",
        "animal_phase_kinetics",
        "unit_phase_kinetics",
        "animal_sliding_timecourse",
        "unit_sliding_window_rates",
    }
)
_KNOWN_LFP_BAND_STEMS = frozenset(
    {
        "lfp_band_power_channels",
        "lfp_band_power_animal",
        "lfp_band_power_statistics",
        "lfp_band_power_abs_statistics",
        "lfp_region_band_channels",
        "animal_lfp_region_bands",
        "lfp_region_band_statistics",
        "lfp_region_band_abs_statistics",
        "group_x_band_omnibus",
        "lfp_epoch_band_power_animal",
        "lfp_epoch_band_power_statistics",
        "sub_animal_lfp_band_power_summary",
        "sub_animal_lfp_band_power_statistics",
    }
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
    """Return `(global_channel_set, per_recording_channel_map, is_explicit_lfp_key)` declared in `run_manifest.json`."""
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
            return {p.strip() for p in val.split(",") if p.strip()}
        if isinstance(val, (list, tuple, set)):
            return {str(c).strip() for c in val if str(c).strip()}
        return set()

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
    """Return an explicitly declared LFP band subset from `run_manifest.json`, or `None` if all locked bands are in scope."""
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


def _extract_declared_unit_filter(
    manifest_cfg: dict[str, Any],
    manifest_extra: dict[str, Any],
) -> tuple[set[str] | None, dict[str, set[str]] | None]:
    """Return `(global_unit_set, per_recording_unit_map)` declared in `run_manifest.json`."""
    unit_keys = ("unit_keys", "selected_unit_keys", "units", "selected_units")
    containers: list[dict[str, Any]] = []
    for src in (manifest_cfg, manifest_extra):
        if isinstance(src, dict):
            containers.append(src)
            if isinstance(src.get("filters"), dict):
                containers.append(src["filters"])

    def _parse_u(val: Any) -> set[str]:
        if isinstance(val, str):
            return {p.strip() for p in val.split(",") if p.strip()}
        if isinstance(val, (list, tuple, set)):
            return {str(u).strip() for u in val if str(u).strip()}
        return set()

    for cont in containers:
        for key in unit_keys:
            raw = cont.get(key)
            if raw is None:
                continue
            if isinstance(raw, dict):
                per_rec = {str(r).strip(): _parse_u(v) for r, v in raw.items() if _parse_u(v)}
                if per_rec:
                    return None, per_rec
            else:
                parsed = _parse_u(raw)
                if parsed:
                    return parsed, None
    return None, None


def _extract_declared_region_filter(
    manifest_cfg: dict[str, Any],
    manifest_extra: dict[str, Any],
) -> set[str] | None:
    """Return an explicitly declared brain-region subset from `run_manifest.json`, or `None`."""
    reg_keys = ("regions", "selected_regions", "target_regions", "region")
    containers: list[dict[str, Any]] = []
    for src in (manifest_cfg, manifest_extra):
        if isinstance(src, dict):
            containers.append(src)
            if isinstance(src.get("filters"), dict):
                containers.append(src["filters"])
    for cont in containers:
        for key in reg_keys:
            raw = cont.get(key)
            if raw is None:
                continue
            if isinstance(raw, str):
                parts = {p.strip() for p in raw.split(",") if p.strip()}
                if parts:
                    return parts
            elif isinstance(raw, (list, tuple, set)):
                parts = {str(x).strip() for x in raw if str(x).strip()}
                if parts:
                    return parts
    return None


def _extract_declared_coupling_scope_filter(
    manifest_cfg: dict[str, Any],
    manifest_extra: dict[str, Any],
) -> set[str] | None:
    """Return declared `coupling_pair_scope` (`within_region` / `between_region`) filter if present."""
    scope_keys = ("coupling_pair_scope", "pair_scope", "coupling_scopes")
    containers: list[dict[str, Any]] = []
    for src in (manifest_cfg, manifest_extra):
        if isinstance(src, dict):
            containers.append(src)
            if isinstance(src.get("filters"), dict):
                containers.append(src["filters"])
    for cont in containers:
        for key in scope_keys:
            raw = cont.get(key)
            if raw is None:
                continue
            if isinstance(raw, str):
                parts = {p.strip().lower() for p in raw.split(",") if p.strip()}
                if parts:
                    return parts
            elif isinstance(raw, (list, tuple, set)):
                parts = {str(x).strip().lower() for x in raw if str(x).strip()}
                if parts:
                    return parts
    return None


def _tables_values_equal(df_pq: pd.DataFrame, df_csv: pd.DataFrame) -> tuple[bool, str]:
    """Value-level comparison between Parquet and CSV (not just row/col counts!)."""
    if len(df_pq) != len(df_csv) or list(df_pq.columns) != list(df_csv.columns):
        return False, f"shape/column mismatch ({df_pq.shape} vs {df_csv.shape})"
    for col in df_pq.columns:
        s_pq = df_pq[col]
        s_csv = df_csv[col]
        if pd.api.types.is_bool_dtype(s_pq) or pd.api.types.is_bool_dtype(s_csv):
            _true_toks = {"true", "1"}
            _false_toks = {"false", "0"}
            _null_b_toks = {"", "nan", "none", "null", "na", "<na>", "nat"}
            norm_sides: list[np.ndarray] = []
            for side_lbl, s_side in (("parquet", s_pq), ("csv", s_csv)):
                out_b = np.full(len(s_side), -1, dtype=np.int8)
                na_m = s_side.isna().to_numpy()
                toks = s_side.astype(str).str.strip().str.lower()
                null_m = na_m | toks.isin(_null_b_toks).to_numpy()
                tr_m = (~null_m) & toks.isin(_true_toks).to_numpy()
                fa_m = (~null_m) & toks.isin(_false_toks).to_numpy()
                if not bool(np.all(null_m | tr_m | fa_m)):
                    return False, f"boolean column {col!r} ({side_lbl}) contains non-boolean text"
                out_b[tr_m] = 1
                out_b[fa_m] = 0
                norm_sides.append(out_b)
            if not np.array_equal(norm_sides[0], norm_sides[1]):
                return False, f"boolean column {col!r} differs between parquet and csv"
        elif pd.api.types.is_numeric_dtype(s_pq):
            v_pq = pd.to_numeric(s_pq, errors="coerce").to_numpy(float)
            v_csv = pd.to_numeric(s_csv, errors="coerce").to_numpy(float)
            _null_toks = {"", "nan", "none", "null", "na", "<na>", "nat"}
            for side_lbl, s_side, v_side in (("parquet", s_pq, v_pq), ("csv", s_csv, v_csv)):
                bad_txt_m = (
                    s_side.notna()
                    & np.isnan(v_side)
                    & (~s_side.astype(str).str.strip().str.lower().isin(_null_toks))
                )
                if bool(bad_txt_m.any()):
                    return False, f"numeric column {col!r} ({side_lbl}) contains non-numeric text"
            if not np.allclose(v_pq, v_csv, rtol=1e-5, atol=1e-6, equal_nan=True):
                return False, f"numeric column {col!r} values differ between parquet and csv"
        else:
            t_pq = s_pq.fillna("").astype(str).str.strip().to_numpy()
            t_csv = s_csv.fillna("").astype(str).str.strip().to_numpy()
            if not np.array_equal(t_pq, t_csv):
                return False, f"string column {col!r} values differ between parquet and csv"
    return True, ""
