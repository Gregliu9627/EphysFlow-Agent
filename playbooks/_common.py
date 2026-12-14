"""Shared helpers for EphysFlow-Agent downstream playbooks (Zero-Fork compliant)."""

from __future__ import annotations

import math
import re
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

_WIRE_TOKEN_RE = re.compile(
    r"^(?P<probe>(?:imec|obx|probe|shank|bank)\d+[_.:-])?"
    r"(?P<stream>wb|wbc|fp|fpl|lfp|lf|spkc|spk|ap|ch|csc|ad)[_-]?0*(?P<num>\d+)$",
    re.IGNORECASE,
)


def _canonical_wire_token(ch_id: str) -> tuple[str, int] | None:
    """Return canonical `(probe_prefix, wire_index)` for standard stream-prefixed channel names."""
    s = str(ch_id).strip()
    if not s:
        return None
    m = _WIRE_TOKEN_RE.match(s)
    if not m:
        return None
    probe = (m.group("probe") or "").strip().lower().rstrip("_.:-")
    return (probe, int(m.group("num")))


def _is_same_physical_wire(ch_a: str, ch_b: str) -> bool:
    """True when two channel IDs map to the same physical electrode wire (e.g. `WB01` and `FP01`)."""
    a = str(ch_a).strip()
    b = str(ch_b).strip()
    if not a or not b:
        return False
    if a == b:
        return True
    ta = _canonical_wire_token(a)
    tb = _canonical_wire_token(b)
    return ta is not None and tb is not None and ta == tb


def resolve_entity_trains(
    bundle: Any,
    rid: str,
    *,
    use_mua_fallback: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, str], str]:
    """Resolve curated SUA spike trains or optional channel-level MUA fallback with per-entity mask keys."""
    units_df = bundle.curated_units(rid)
    trains = bundle.unit_spike_trains(rid)
    if trains or not use_mua_fallback:
        mk_map = (
            dict(zip(units_df["unit_key"].astype(str), units_df["mask_key"].astype(str)))
            if not units_df.empty and "mask_key" in units_df.columns
            else {}
        )
        return trains, mk_map, "sua"
    if hasattr(bundle, "channel_mua_spike_trains"):
        mua_trains = bundle.channel_mua_spike_trains(rid)
        if mua_trains:
            mua_sum = bundle.channel_mua_summary(rid)
            mk_map: dict[str, str] = {}
            if mua_sum is not None and not mua_sum.empty and "channel_id" in mua_sum.columns:
                for rm in mua_sum.itertuples(index=False):
                    cid_m = str(getattr(rm, "channel_id", "")).strip()
                    mk_m = str(getattr(rm, "mask_key", "") or "").strip() or f"mua__{cid_m}"
                    if cid_m:
                        mk_map[cid_m] = mk_m
            for cid_k in mua_trains:
                mk_map.setdefault(str(cid_k), f"mua__{cid_k}")
            return mua_trains, mk_map, "mua_fallback"
    return {}, {}, "sua"


def split_lfp_constituents(ch_id: str, known_channels: set[str]) -> list[str]:
    """Split bipolar channel names (`WB01-WB02` or `CA1-1-CA1-2`) into constituent unipolar IDs.

    Checks exact two-sided match (`left in known and right in known`) BEFORE falling back to a
    one-sided match so hyphenated names like `CA1-1-CA1-2` never split prematurely at `CA1` vs `1-CA1-2`.
    """
    ch_s = str(ch_id).strip()
    if not ch_s or "-" not in ch_s or ch_s in known_channels:
        return [ch_s] if ch_s else []
    for idx_c, ch in enumerate(ch_s):
        if ch == "-":
            left = ch_s[:idx_c].strip()
            right = ch_s[idx_c + 1 :].strip()
            if left and right and (left in known_channels and right in known_channels):
                return [left, right]
    for idx_c, ch in enumerate(ch_s):
        if ch == "-":
            left = ch_s[:idx_c].strip()
            right = ch_s[idx_c + 1 :].strip()
            if left and right and (left in known_channels or right in known_channels):
                return [left, right]
    parts = [p.strip() for p in ch_s.split("-") if p.strip()]
    return parts or [ch_s]


def build_geometry_xy_map(
    geometry_df: pd.DataFrame | None,
    *,
    recording_id: str | None = None,
) -> dict[str, tuple[float, float]]:
    """Extract finite `(x_um, y_um)` coordinates keyed by `channel_id` (per-recording rows override global rows)."""
    out: dict[str, tuple[float, float]] = {}
    if geometry_df is None or geometry_df.empty or not {"channel_id", "x_um", "y_um"} <= set(geometry_df.columns):
        return out
    if recording_id is not None and "recording_id" in geometry_df.columns:
        rid_s = geometry_df["recording_id"].astype(object).where(geometry_df["recording_id"].notna(), "").astype(str).str.strip()
        parts = (geometry_df.loc[rid_s == ""], geometry_df.loc[rid_s == str(recording_id).strip()])
    else:
        parts = (geometry_df,)
    for part_df in parts:
        for row in part_df.itertuples(index=False):
            cid = str(getattr(row, "channel_id", "")).strip()
            try:
                xv = float(getattr(row, "x_um"))
                yv = float(getattr(row, "y_um"))
            except (TypeError, ValueError):
                continue
            if cid and math.isfinite(xv) and math.isfinite(yv):
                out[cid] = (xv, yv)
    return out


def _channel_xy(
    ch_id: str,
    geom_xy: Mapping[str, tuple[float, float]],
    constituents: Sequence[str] = (),
) -> tuple[float, float] | None:
    if ch_id in geom_xy:
        return geom_xy[ch_id]
    pts = [geom_xy[p] for p in constituents if p in geom_xy]
    if pts:
        return (
            float(sum(p[0] for p in pts) / len(pts)),
            float(sum(p[1] for p in pts) / len(pts)),
        )
    return None


def select_single_phase_lfp_channel(
    u_ch: str,
    u_reg: str,
    avail_lfp_chs: Sequence[str],
    *,
    lfp_reg_by_ch: Mapping[str, str],
    constituents_by_lfp: Mapping[str, Sequence[str]],
    geom_xy: Mapping[str, tuple[float, float]] | None = None,
) -> tuple[str | None, str]:
    """Select ONE best/nearest LFP channel (`cap=1`) for pre-onset phase-evoked pairing.

    Eliminates laminar dipole phase cancellation caused by circular-averaging across dozens of
    contacts in a region. Priority:
      1. `same_channel` (exact channel or bipolar constituent containing `u_ch`),
      2. `same_region` (mapped region match),
      3. `recording_fallback` (any available LFP channel in recording).
    Within the highest non-empty tier, picks the single Euclidean-nearest contact when `geom_xy`
    has coordinates for both `u_ch` and candidate(s), with deterministic lexicographic tie-break.
    """
    avail = sorted({str(c).strip() for c in avail_lfp_chs if str(c).strip()})
    if not avail:
        return None, "recording_fallback"
    gmap = geom_xy or {}
    u_pt = _channel_xy(u_ch, gmap) if u_ch else None

    def _pick_nearest(cands: list[str], *, allow_lex_fallback: bool = False) -> str | None:
        if len(cands) == 1:
            return cands[0]
        if u_pt is not None:
            scored: list[tuple[float, str]] = []
            for c in cands:
                pt = _channel_xy(c, gmap, constituents_by_lfp.get(c, ()))
                dist = math.hypot(pt[0] - u_pt[0], pt[1] - u_pt[1]) if pt is not None else float("inf")
                scored.append((dist, c))
            scored.sort(key=lambda item: (item[0], item[1]))
            if math.isfinite(scored[0][0]):
                return scored[0][1]
        return sorted(cands)[0] if allow_lex_fallback else None

    if u_ch:
        same_ch = [
            c
            for c in avail
            if _is_same_physical_wire(c, u_ch)
            or any(_is_same_physical_wire(p, u_ch) for p in constituents_by_lfp.get(c, ()))
        ]
        if same_ch:
            # Prefer exact unipolar wire match (including cross-prefix WB01 <-> FP01) over bipolar pair
            exact_wire = [c for c in same_ch if _is_same_physical_wire(c, u_ch)]
            if exact_wire:
                if u_ch in exact_wire:
                    return u_ch, "same_channel"
                return sorted(exact_wire)[0], "same_channel"
            return _pick_nearest(same_ch, allow_lex_fallback=True), "same_channel"
    if u_reg and u_reg != "unmapped":
        same_reg = [c for c in avail if lfp_reg_by_ch.get(c, "unmapped") == u_reg]
        if same_reg:
            return _pick_nearest(same_reg, allow_lex_fallback=False), "same_region"
    return _pick_nearest(avail, allow_lex_fallback=False), "recording_fallback"
