"""Regression tests for EphysFlow-Agent fixes motivated by real 202607_S1_SC data.

Covers:
- Cross-prefix physical wire matching (`WB01` <-> `FP01`, `imec0.ap0` <-> `imec0.lf0`) with
  strict parity between `playbooks._common` and `scripts.validator.regions`.
- End-to-end Playbook 3 (`run_region_lfp_coupling`) + `validate_custom_analysis_dir` on a
  multi-region (`S1` + `SC`) cross-prefix (`WB*` units vs `FP*` LFP) cohort without geometry.
- Fast custom-band causal pre-onset phase (`phase_band_hz=(4.0, 8.0)`) passing Playbook 3 + validator.
"""

from __future__ import annotations

from pathlib import Path
import sys
import time
from unittest.mock import patch

import pandas as pd

from ephysflow.downstream import load_canonical_bundle

from playbooks._common import (
    _canonical_wire_token as pb_wire_token,
    _is_same_physical_wire as pb_same_wire,
    select_single_phase_lfp_channel as pb_select_lfp,
)
from playbooks.region_coupling_phase_evoked import run_region_lfp_coupling
from scripts.validate_custom_analysis import validate_custom_analysis_dir
from scripts.validator.regions import (
    _canonical_wire_token as val_wire_token,
    _is_same_physical_wire as val_same_wire,
    select_single_phase_lfp_channel as val_select_lfp,
)
from tests.test_skill_playbooks_and_validator import locked_ephys_derivatives  # noqa: F401


def test_cross_prefix_wire_matching_parity_playbook_vs_validator() -> None:
    pairs = [
        ("WB01", "FP01", True),
        ("WB1", "FP01", True),
        ("imec0.ap0", "imec0.lf0", True),
        ("imec0.ap0", "imec1.lf0", False),
        ("WB01", "FP02", False),
        ("S1_01", "SC_01", False),
        ("CA1-1", "CA1-2", False),
    ]
    for a, b, expected in pairs:
        assert pb_wire_token(a) == val_wire_token(a)
        assert pb_wire_token(b) == val_wire_token(b)
        assert pb_same_wire(a, b) is expected
        assert val_same_wire(a, b) is expected

    # Unipolar cross-prefix WB01 -> FP01 (no geometry!)
    avail = ["FP01", "FP02", "FP25"]
    reg_map = {"FP01": "S1", "FP02": "S1", "FP25": "SC"}
    const_map = {c: [c] for c in avail}
    r_pb = pb_select_lfp("WB01", "S1", avail, lfp_reg_by_ch=reg_map, constituents_by_lfp=const_map)
    r_val = val_select_lfp("WB01", "S1", avail, lfp_reg_by_ch=reg_map, constituents_by_lfp=const_map)
    assert r_pb == ("FP01", "same_channel")
    assert r_val == r_pb

    # Bipolar cross-prefix WB01 -> FP01-FP02
    avail_bip = ["FP01-FP02", "FP03-FP04"]
    reg_bip = {"FP01-FP02": "S1", "FP03-FP04": "S1"}
    const_bip = {"FP01-FP02": ["FP01", "FP02"], "FP03-FP04": ["FP03", "FP04"]}
    rb_pb = pb_select_lfp("WB01", "S1", avail_bip, lfp_reg_by_ch=reg_bip, constituents_by_lfp=const_bip)
    rb_val = val_select_lfp("WB01", "S1", avail_bip, lfp_reg_by_ch=reg_bip, constituents_by_lfp=const_bip)
    assert rb_pb == ("FP01-FP02", "same_channel")
    assert rb_val == rb_pb

    # Region-prefixed names S1_01 vs SC_01 must NEVER collide as same_channel
    rn_pb = pb_select_lfp(
        "S1_01",
        "S1",
        ["SC_01", "S1_02"],
        lfp_reg_by_ch={"SC_01": "SC", "S1_02": "S1"},
        constituents_by_lfp={"SC_01": ["SC_01"], "S1_02": ["S1_02"]},
    )
    rn_val = val_select_lfp(
        "S1_01",
        "S1",
        ["SC_01", "S1_02"],
        lfp_reg_by_ch={"SC_01": "SC", "S1_02": "S1"},
        constituents_by_lfp={"SC_01": ["SC_01"], "S1_02": ["S1_02"]},
    )
    assert rn_pb == ("S1_02", "same_region")
    assert rn_val == rn_pb


def test_cross_prefix_wb_fp_cohort_passes_playbook3_and_validator(
    locked_ephys_derivatives: Path, tmp_path: Path
) -> None:
    """Separate-stream cohort where spikes are on `WB01..` and LFP is on `FP01..` across S1/SC
    MUST pair units to their own wire (`same_channel`) without geometry and pass validator cleanly."""
    bnd = load_canonical_bundle(locked_ephys_derivatives, verify_hashes=True)

    # Remap LFP channel IDs from WB* / ch* -> FP01..FP0N while keeping WBC peak_channel_id as WB01..WB0N
    orig_curated = bnd.curated_units
    orig_lfp_bp = bnd.lfp_band_power
    orig_lfp_ap = bnd.lfp_aperiodic
    orig_lfp_cpl = bnd.lfp_coupling
    orig_ev_ph = bnd.event_pre_onset_phases
    orig_sf_ppc = bnd.spike_field_ppc

    ch_map_wb: dict[str, str] = {}
    ch_map_fp: dict[str, str] = {}
    reg_rows: list[dict[str, str]] = []
    for rid in bnd.recording_ids:
        bp0 = orig_lfp_bp(rid)
        assert bp0 is not None and not bp0.empty
        orig_chs = sorted(bp0["channel_id"].astype(str).unique())
        half = max(1, len(orig_chs) // 2)
        for idx_c, old_c in enumerate(orig_chs):
            wb_c = f"WB{idx_c + 1:02d}"
            fp_c = f"FP{idx_c + 1:02d}"
            ch_map_wb[old_c] = wb_c
            ch_map_fp[old_c] = fp_c
            reg = "S1" if idx_c < half else "SC"
            reg_rows.append({"recording_id": rid, "stream_id": "WBC", "channel_id": wb_c, "region": reg})
            reg_rows.append({"recording_id": rid, "stream_id": "LFP", "channel_id": fp_c, "region": reg})

    bnd.regions = pd.DataFrame(reg_rows).drop_duplicates().reset_index(drop=True)
    bnd.geometry = pd.DataFrame(columns=["channel_id", "x_um", "y_um"])

    def _curated(rid: str) -> pd.DataFrame:
        df = orig_curated(rid).copy()
        if not df.empty and "peak_channel_id" in df.columns:
            df["peak_channel_id"] = df["peak_channel_id"].astype(str).map(lambda c: ch_map_wb.get(c, c))
        return df

    def _remap_lfp_col(df: pd.DataFrame | None, cols: tuple[str, ...] = ("channel_id",)) -> pd.DataFrame | None:
        if df is None:
            return None
        out = df.copy()
        for col in cols:
            if col in out.columns:
                out[col] = out[col].astype(str).map(lambda c: ch_map_fp.get(c, c))
        return out

    bnd.curated_units = _curated  # type: ignore[method-assign]
    bnd.lfp_band_power = lambda rid: _remap_lfp_col(orig_lfp_bp(rid))  # type: ignore[method-assign]
    bnd.lfp_aperiodic = lambda rid: _remap_lfp_col(orig_lfp_ap(rid))  # type: ignore[method-assign]
    bnd.lfp_coupling = lambda rid: _remap_lfp_col(orig_lfp_cpl(rid), ("channel_i", "channel_j"))  # type: ignore[method-assign]
    bnd.event_pre_onset_phases = lambda rid: _remap_lfp_col(orig_ev_ph(rid))  # type: ignore[method-assign]
    bnd.spike_field_ppc = lambda rid: _remap_lfp_col(orig_sf_ppc(rid))  # type: ignore[method-assign]
    bnd.lfp_source_domain = lambda rid: "LFP"  # type: ignore[method-assign]

    import playbooks.region_coupling_phase_evoked as pb3_mod

    val_mod = sys.modules[validate_custom_analysis_dir.__module__]
    out_dir = tmp_path / "pb3_wb_fp"
    with patch.object(pb3_mod, "load_canonical_bundle", return_value=bnd), patch.object(
        val_mod, "load_canonical_bundle", return_value=bnd
    ):
        run_region_lfp_coupling(locked_ephys_derivatives, out_dir, event_name="stim")
        ok, issues = validate_custom_analysis_dir(out_dir, locked_ephys_derivatives)

    assert ok, f"Cross-prefix WB/FP cohort failed validator: {issues}"
    pe_u = pd.read_parquet(out_dir / "unit_phase_evoked_summary.parquet")
    assert not pe_u.empty
    assert (pe_u["lfp_pairing_scope"].astype(str) == "same_channel").all()
    assert pe_u["n_paired_lfp_channels"].eq(1).all()
    assert pe_u["paired_lfp_channel"].str.startswith("FP").all()
    pe_u.loc[0, "paired_lfp_channel"] = "FP99"
    pe_u.loc[0, "n_paired_lfp_channels"] = 7
    pe_u.to_parquet(out_dir / "unit_phase_evoked_summary.parquet", index=False)
    pe_u.to_csv(out_dir / "unit_phase_evoked_summary.csv", index=False)
    with patch.object(val_mod, "load_canonical_bundle", return_value=bnd):
        ok, issues = validate_custom_analysis_dir(out_dir, locked_ephys_derivatives)
    assert not ok and any(i["code"] == "EVENT_ATTRIBUTION_MISMATCH" for i in issues), issues


def test_custom_phase_band_playbook3_and_validator_pass_fast(
    locked_ephys_derivatives: Path, tmp_path: Path
) -> None:
    out_dir = tmp_path / "pb3_custom_theta"
    t0 = time.perf_counter()
    run_region_lfp_coupling(
        locked_ephys_derivatives,
        out_dir,
        event_name="stim",
        phase_band_hz=(4.0, 8.0),
    )
    ok, issues = validate_custom_analysis_dir(out_dir, locked_ephys_derivatives)
    elapsed = time.perf_counter() - t0
    assert ok, f"Custom phase band Playbook 3 failed validator: {issues}"
    assert elapsed < 30.0, f"Custom phase band execution unexpectedly slow: {elapsed:.2f}s"
    pe_u = pd.read_parquet(out_dir / "unit_phase_evoked_summary.parquet")
    assert not pe_u.empty
    import json

    mf = json.loads((out_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert mf.get("config", {}).get("phase_band_hz") == [4.0, 8.0]


def test_ambiguous_seven_channel_phase_is_excluded_until_geometry_resolves_it():
    from types import SimpleNamespace

    from playbooks.region_coupling_phase_evoked import ExposureClock, _compute_phase_evoked_from_bundle

    channels = ["FP33", "FP34", "FP35", "FP37", "FP38", "FP39", "FP40"]
    regions = pd.DataFrame([
        dict(recording_id="R", stream_id="WBC" if c == "WB36" else "LFP", channel_id=c, region="SC")
        for c in ["WB36", *channels]
    ])
    phases = pd.DataFrame([
        dict(event_time_s=1., event_id="E", event_name="BRUSH", phase_rad=j / 2., channel_id=c)
        for j, c in enumerate(channels)
    ])
    bundle = SimpleNamespace(
        recording_ids=["R"], regions=regions, lfp_source_domain=lambda rid: "LFP",
        event_pre_onset_phases=lambda rid: phases,
        curated_units=lambda rid: pd.DataFrame([dict(unit_key="U", peak_channel_id="WB36")]),
        unit_spike_trains=lambda rid: {"U": [1.1]},
    )
    exclusions = []
    with patch.object(ExposureClock, "from_bundle") as clock:
        clock.return_value.clean_spans.return_value = [(1., 1.2)]
        assert _compute_phase_evoked_from_bundle(bundle, unpaired=exclusions).empty
        assert exclusions == [dict(recording_id="R", unit_key="U", event_name="BRUSH",
                                    reason="no_unique_lfp_channel", scope="same_region")]
        bundle.geometry = pd.DataFrame([dict(channel_id=c, x_um=i, y_um=0)
                                        for i, c in enumerate(["WB36", *channels])])
        row = _compute_phase_evoked_from_bundle(bundle).iloc[0]
        assert row.paired_lfp_channel == "FP33" and row.n_paired_lfp_channels == 1


def test_friedman_audit_checks_tied_permutation_bound_and_method():
    import numpy as np

    from scripts.validator.inference_oracle import _friedman_reference

    data = np.tile([0, 0, 2], (6, 1))
    p, p_min, method = _friedman_reference(data)
    assert p == p_min == 1 / 3**5
    assert method == "exact_permutation"
