"""Constituent-aware region lookup and single-channel LFP pairing helpers shared with Playbook 3 and `lfp-spectral`."""

from __future__ import annotations

import math
import re
from typing import Any, Mapping, Sequence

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


def split_lfp_constituents(ch_id: str, known_channels: set[str]) -> list[str]:
    """Split bipolar channel names (`WB01-WB02` or `CA1-1-CA1-2`) into constituent unipolar channel IDs."""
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
    """Select ONE nearest/best LFP channel (`cap=1`) matching `playbooks/_common.py` identically."""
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


def resolve_locked_lfp_region(
    bundle: Any,
    rid_v: str,
    cid_v: str,
    lfp_strict_reg: tuple[dict[tuple[str, str], str], dict[str, str]],
    lfp_wbc_reg: tuple[dict[tuple[str, str], str], dict[str, str]],
) -> str:
    """Resolve LFP channel region respecting `lfp_source_domain` and bipolar constituent channels."""
    rid_s = str(rid_v).strip()
    cid_s = str(cid_v).strip()
    use_wbc_fb = str(bundle.lfp_source_domain(rid_s)).upper() == "WBC" if hasattr(bundle, "lfp_source_domain") else True
    pr_map, gl_map = lfp_wbc_reg if use_wbc_fb else lfp_strict_reg
    direct = pr_map.get((rid_s, cid_s), gl_map.get(cid_s, ""))
    if direct:
        return direct
    if "-" in cid_s:
        known = {c for (r, c) in pr_map.keys() if r == rid_s} | set(gl_map.keys())
        parts = split_lfp_constituents(cid_s, known)
        if len(parts) >= 2:
            part_regs = [pr_map.get((rid_s, p), gl_map.get(p, "")) for p in parts]
            if all(part_regs) and len(set(part_regs)) == 1:
                return part_regs[0]
    return "unmapped"
