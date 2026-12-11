"""Comprehensive Cycle-1 4D maturation regression tests for EphysFlow-Agent v2.0.1."""

from __future__ import annotations

import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from ephysflow.contracts import write_table_pair
from ephysflow.downstream import CustomAnalysisWriter, SubjectInferenceEngine, load_canonical_bundle
from ephysflow.provenance import full_sha256

from playbooks.phase_sliding_dynamics import _compute_unit_kinetics
from playbooks.region_coupling_phase_evoked import run_region_lfp_coupling
from scripts.validate_custom_analysis import (
    _verify_independent_math_invariants,
    validate_custom_analysis_dir,
    validate_script_zero_fork,
)
from tests.test_skill_playbooks_and_validator import locked_ephys_derivatives  # noqa: F401


def _sync_manifest_hashes(out_dir: Path, written_paths: list[Path]) -> None:
    mf_p = out_dir / "run_manifest.json"
    mf = json.loads(mf_p.read_text(encoding="utf-8"))
    for wp in written_paths:
        rel = wp.resolve().relative_to(out_dir.resolve()).as_posix()
        mf["extra"]["output_fingerprints"][rel] = full_sha256(wp)
    mf_p.write_text(json.dumps(mf, indent=2) + "\n", encoding="utf-8")


def test_heterogeneous_region_cohort_passes_playbook3_and_validator(
    locked_ephys_derivatives: Path, tmp_path: Path
) -> None:
    """Animals implanted in different subsets of brain regions (Animal A=IL only, Animal B=LS only)
    MUST NOT self-reject with `INCOMPLETE_ANIMAL_LABEL_GRID` in Playbook 3 + exit validator!"""
    import sys as _sys
    from unittest.mock import patch as _patch

    bnd = load_canonical_bundle(locked_ephys_derivatives, verify_hashes=True)
    # Give first 3 recordings ONLY IL (all channels IL) and last 3 recordings ONLY LS (all channels LS)
    rids = list(bnd.recording_ids)
    hetero_rows = []
    for idx_r, rid in enumerate(rids):
        reg_name = "IL" if idx_r < 3 else "LS"
        bp_r = bnd.lfp_band_power(rid)
        assert bp_r is not None and not bp_r.empty
        for cid in sorted(bp_r["channel_id"].astype(str).unique()):
            hetero_rows.append({"recording_id": rid, "stream_id": "WBC", "channel_id": cid, "region": reg_name})
    bnd.regions = pd.DataFrame(hetero_rows)

    out_h = tmp_path / "pb3_hetero_regions"
    import playbooks.region_coupling_phase_evoked as pb3_mod

    _val_mod = _sys.modules[validate_custom_analysis_dir.__module__]
    with _patch.object(pb3_mod, "load_canonical_bundle", return_value=bnd), _patch.object(
        _val_mod, "load_canonical_bundle", return_value=bnd
    ):
        run_region_lfp_coupling(locked_ephys_derivatives, out_h, event_name="stim")
        ok_h, iss_h = validate_custom_analysis_dir(out_h, locked_ephys_derivatives)

    assert ok_h, f"Heterogeneous-region cohort falsely rejected: {iss_h}"


def test_validator_catches_tampered_phase_ppc_and_spike_field_ppc(
    locked_ephys_derivatives: Path, tmp_path: Path
) -> None:
    out_ok = tmp_path / "pb3_src_ppc"
    run_region_lfp_coupling(locked_ephys_derivatives, out_ok, event_name="stim")
    ok0, iss0 = validate_custom_analysis_dir(out_ok, locked_ephys_derivatives)
    assert ok0, iss0

    # 1) Tamper phase_ppc on unit_phase_evoked_summary -> PHASE_EVOKED_RESPONSE_MISMATCH
    out_bad_pe = tmp_path / "pb3_bad_phase_ppc"
    shutil.copytree(out_ok, out_bad_pe)
    pe_u = pd.read_parquet(out_bad_pe / "unit_phase_evoked_summary.parquet")
    pe_u["phase_ppc"] = 0.777
    _sync_manifest_hashes(out_bad_pe, list(write_table_pair(out_bad_pe, "unit_phase_evoked_summary", pe_u)))
    ok_pe, iss_pe = validate_custom_analysis_dir(out_bad_pe, locked_ephys_derivatives)
    assert not ok_pe and any(i["code"] == "PHASE_EVOKED_RESPONSE_MISMATCH" for i in iss_pe), iss_pe

    # 2) Tamper spike_field_ppc on unit_spike_field_ppc (if generated) -> SPIKE_FIELD_PPC_MISMATCH
    if (out_ok / "unit_spike_field_ppc.parquet").is_file():
        out_bad_sf = tmp_path / "pb3_bad_sf_ppc"
        shutil.copytree(out_ok, out_bad_sf)
        sf_u = pd.read_parquet(out_bad_sf / "unit_spike_field_ppc.parquet")
        sf_u["spike_field_ppc"] = 0.888
        _sync_manifest_hashes(out_bad_sf, list(write_table_pair(out_bad_sf, "unit_spike_field_ppc", sf_u)))
        ok_sf, iss_sf = validate_custom_analysis_dir(out_bad_sf, locked_ephys_derivatives)
        assert not ok_sf and any(i["code"] == "SPIKE_FIELD_PPC_MISMATCH" for i in iss_sf), iss_sf


def test_independent_math_invariants_covers_nonparametric_multigroup_and_did() -> None:
    # 1) Forged Mann-Whitney U p-value caught
    src_2g = pd.DataFrame(
        [
            {"inference_unit_id": f"C{i}", "group": "Ctrl", "analysis_label": "L1", "y": float(i)}
            for i in range(1, 5)
        ]
        + [
            {"inference_unit_id": f"D{i}", "group": "Drug", "analysis_label": "L1", "y": float(i + 10)}
            for i in range(1, 5)
        ]
    )
    obs_mwu_bad = pd.DataFrame(
        [
            {
                "analysis_label": "L1",
                "endpoint": "y",
                "primary_test": "mannwhitney_u",
                "test_status": "tested",
                "p_value": 0.99,
                "fdr_q_value": 0.99,
            }
        ]
    )
    assert _verify_independent_math_invariants(obs_mwu_bad, [src_2g])

    # 2) Forged one_way_anova & kruskal_wallis p-values caught
    src_3g = pd.DataFrame(
        [
            {"inference_unit_id": f"{g}_{i}", "group": g, "analysis_label": "L1", "y": float(base + i * 0.1)}
            for g, base in (("G1", 1.0), ("G2", 5.0), ("G3", 10.0))
            for i in range(4)
        ]
    )
    for pt in ("one_way_anova", "kruskal_wallis"):
        obs_bad = pd.DataFrame(
            [
                {
                    "analysis_label": "L1",
                    "endpoint": "y",
                    "primary_test": pt,
                    "test_status": "tested",
                    "p_value": 0.95,
                    "fdr_q_value": 0.95,
                }
            ]
        )
        assert _verify_independent_math_invariants(obs_bad, [src_3g]), f"Failed to catch forged {pt}"

    # 3) Forged Friedman p-value caught
    src_fr = pd.DataFrame(
        [
            {"inference_unit_id": f"A{i}", "group": g, "analysis_label": "L1", "y": float(base + i * 0.2)}
            for i in range(6)
            for g, base in (("Pre", 1.0), ("Mid", 4.0), ("Post", 8.0))
        ]
    )
    obs_fr_bad = pd.DataFrame(
        [
            {
                "analysis_label": "L1",
                "endpoint": "y",
                "primary_test": "friedman_repeated",
                "test_status": "tested",
                "p_value": 0.85,
                "fdr_q_value": 0.85,
            }
        ]
    )
    assert _verify_independent_math_invariants(obs_fr_bad, [src_fr])

    # 4) Forged DiD p-value caught
    src_did = pd.DataFrame(
        [
            {"inference_unit_id": f"V{i}", "group": "Vehicle", "analysis_label": "Pre", "y": float(2.0 + 0.1 * i)}
            for i in range(4)
        ]
        + [
            {"inference_unit_id": f"V{i}", "group": "Vehicle", "analysis_label": "Post", "y": float(2.0 + 0.1 * i)}
            for i in range(4)
        ]
        + [
            {"inference_unit_id": f"D{i}", "group": "Drug", "analysis_label": "Pre", "y": float(2.0 + 0.1 * i)}
            for i in range(4)
        ]
        + [
            {"inference_unit_id": f"D{i}", "group": "Drug", "analysis_label": "Post", "y": float(10.0 + 0.2 * i)}
            for i in range(4)
        ]
    )
    obs_did_bad = pd.DataFrame(
        [
            {
                "pre_label": "Pre",
                "post_label": "Post",
                "vehicle_arm": "Vehicle",
                "treatment_arm": "Drug",
                "endpoint": "y",
                "did_mean": 8.0,
                "test_status": "tested_welch_did",
                "p_value": 0.90,
            }
        ]
    )
    assert _verify_independent_math_invariants(obs_did_bad, [src_did])


def test_zero_fork_ast_hardening_and_sibling_helper_audit(tmp_path: Path) -> None:
    # 1) Pure window functions (`scipy.signal.windows`) are allowed!
    good_sc = tmp_path / "good_windows.py"
    good_sc.write_text(
        "from scipy.signal.windows import hann\n"
        "from ephysflow.downstream import load_canonical_bundle\n"
        "w = hann(16)\n",
        encoding="utf-8",
    )
    assert validate_script_zero_fork(good_sc) == []

    # 2) Sibling helper smuggling forbidden import is caught!
    bad_dir = tmp_path / "smuggle"
    bad_dir.mkdir()
    (bad_dir / "_sneaky_helper.py").write_text("import spikeinterface\n", encoding="utf-8")
    main_sc = bad_dir / "analysis.py"
    main_sc.write_text("import _sneaky_helper\n", encoding="utf-8")
    iss_sib = validate_script_zero_fork(main_sc)
    assert any(i["code"] == "ZERO_FORK_VIOLATION" for i in iss_sib), iss_sib

    # 3) `from numpy import memmap`, `.file_path`, and `Path / "raw.bin"` are all caught!
    bad_ev = tmp_path / "evasion.py"
    bad_ev.write_text(
        "from numpy import memmap\n"
        "x = row.file_path\n"
        "p = root / 'rec.bin'\n",
        encoding="utf-8",
    )
    iss_ev = validate_script_zero_fork(bad_ev)
    assert len(iss_ev) >= 3, iss_ev


def test_per_group_unbalanced_min_n_gate_and_require_script(
    locked_ephys_derivatives: Path, tmp_path: Path
) -> None:
    bnd = load_canonical_bundle(locked_ephys_derivatives, verify_hashes=True)
    out_unbal = tmp_path / "custom_unbal_1_vs_5"
    bad_stats = pd.DataFrame(
        [
            {
                "analysis_label": "L1",
                "endpoint": "score",
                "n_Control": 1,
                "mean_Control": 1.0,
                "n_Treatment": 5,
                "mean_Treatment": 4.0,
                "primary_test": "welch_t",
                "test_status": "tested",
                "p_value": 0.02,
                "fdr_q_value": 0.02,
            }
        ]
    )
    with CustomAnalysisWriter(bnd, out_unbal, command="custom:unbal", config={"minimum_n_for_test": 6}) as w:
        w.write_table("unbal_statistics", bad_stats)
    ok_u, iss_u = validate_custom_analysis_dir(out_unbal, locked_ephys_derivatives, require_script=True)
    codes = {i["code"] for i in iss_u}
    assert not ok_u
    assert "UNDERPOWERED_TEST_MARKED_TESTED" in codes, iss_u
    assert "MISSING_CUSTOM_SCRIPT_PATH" in codes, iss_u


def test_playbook2_overlapping_window_median_width_and_peak_t50() -> None:
    # Overlapping windows (window_s=30, step_s=10): a 1-window spike smears across 3 adjacent steps!
    rows = [
        {"phase": "baseline", "start_s": float(i * 10), "stop_s": float(i * 10 + 30), "valid_duration_s": 30.0, "firing_rate_hz": 2.0}
        for i in range(4)
    ]
    # 13 treatment bins: bins 1,2,3 have smeared noise burst (50 Hz), 4 quiescent bins, then sustained step (6 Hz)
    trt_rates = [2.0, 50.0, 50.0, 50.0, 2.0, 2.0, 2.0, 2.0, 6.0, 6.0, 6.0, 6.0, 6.0]
    for i, r in enumerate(trt_rates):
        rows.append(
            {"phase": "treatment", "start_s": float(100 + i * 10), "stop_s": float(100 + i * 10 + 30), "valid_duration_s": 30.0, "firing_rate_hz": r}
        )
    kin = _compute_unit_kinetics(pd.DataFrame(rows), "baseline", "treatment")
    # Overlap factor = 30/10 = 3 -> k_med = 7 kills the 3-step smeared spike!
    assert kin["t50_onset_s"] >= 70.0, f"Overlapping smeared spike fooled t50_onset_s: {kin}"
    assert np.isfinite(kin["t50_peak_onset_s"])


# ===========================================================================
# Round 2 4D Audit Regression Tests (Wave 4 — EphysFlow-Agent)
# ===========================================================================
def test_r2_did_underpowered_arm_gate_not_masked_by_zero_n_pairs(
    locked_ephys_derivatives: Path, tmp_path: Path
) -> None:
    bnd = load_canonical_bundle(locked_ephys_derivatives, verify_hashes=True)
    # 1. Valid independent Welch DiD (n_vehicle=3, n_treatment=3, n_pairs=0) MUST NOT falsely fail n_pairs < 6!
    out_ok = tmp_path / "did_welch_ok"
    ok_did = pd.DataFrame(
        [
            {
                "pre_label": "baseline",
                "post_label": "treatment",
                "endpoint": "score",
                "vehicle_arm": "Vehicle",
                "treatment_arm": "Drug",
                "n_vehicle": 3,
                "n_treatment": 3,
                "n_pairs": 0,
                "did_mean": 1.5,
                "primary_test": "welch_t",
                "test_status": "tested_welch_did",
                "p_value": 0.04,
            }
        ]
    )
    with CustomAnalysisWriter(bnd, out_ok, command="custom:did_ok", config={"minimum_n_for_test": 6}) as w:
        w.write_table("did_statistics", ok_did)
    _, iss_ok = validate_custom_analysis_dir(out_ok, locked_ephys_derivatives)
    assert "UNDERPOWERED_TEST_MARKED_TESTED" not in {i["code"] for i in iss_ok}, iss_ok

    # 2. Underpowered independent Welch DiD (n_vehicle=1, n_treatment=5, n_pairs=0) MUST fail!
    out_bad = tmp_path / "did_welch_bad"
    bad_did = ok_did.copy()
    bad_did["n_vehicle"] = 1
    bad_did["n_treatment"] = 5
    with CustomAnalysisWriter(bnd, out_bad, command="custom:did_bad", config={"minimum_n_for_test": 6}) as w:
        w.write_table("did_statistics", bad_did)
    ok_b, iss_b = validate_custom_analysis_dir(out_bad, locked_ephys_derivatives)
    assert not ok_b
    assert "UNDERPOWERED_TEST_MARKED_TESTED" in {i["code"] for i in iss_b}, iss_b


def test_r2_bipolar_constituent_split_and_symmetric_kinetics_edge_padding() -> None:
    from playbooks._common import select_single_phase_lfp_channel, split_lfp_constituents

    # Bipolar channel `L01-L02` must NOT be inside known_unipolar_chs -> splits cleanly to ['L01', 'L02']
    known_unipolar = {"L01", "L02", "L03", "L04"}
    avail_bipolar = ["L01-L02", "L03-L04"]
    const_map = {c: split_lfp_constituents(c, known_unipolar) for c in avail_bipolar}
    assert const_map["L01-L02"] == ["L01", "L02"]
    chosen, scope = select_single_phase_lfp_channel(
        "L01",
        "CA1",
        avail_bipolar,
        lfp_reg_by_ch={"L01-L02": "CA1", "L03-L04": "CA1"},
        constituents_by_lfp=const_map,
        geom_xy={},
    )
    assert chosen == "L01-L02"
    assert scope == "same_channel"

    # Symmetric edge padding in _compute_unit_kinetics preserves an instant step at wi=0
    # AND does not impute NaN when r_trt[wi] is NaN
    rows = [
        {"phase": "baseline", "start_s": 0.0, "stop_s": 10.0, "valid_duration_s": 10.0, "firing_rate_hz": 1.0},
        {"phase": "treatment", "start_s": 10.0, "stop_s": 20.0, "valid_duration_s": 10.0, "firing_rate_hz": 10.0},
        {"phase": "treatment", "start_s": 20.0, "stop_s": 30.0, "valid_duration_s": 10.0, "firing_rate_hz": 1.0},
        {"phase": "treatment", "start_s": 30.0, "stop_s": 40.0, "valid_duration_s": 10.0, "firing_rate_hz": 1.0},
        {"phase": "treatment", "start_s": 40.0, "stop_s": 50.0, "valid_duration_s": 10.0, "firing_rate_hz": 1.0},
        {"phase": "treatment", "start_s": 50.0, "stop_s": 60.0, "valid_duration_s": 10.0, "firing_rate_hz": 1.0},
    ]
    kin = _compute_unit_kinetics(pd.DataFrame(rows), "baseline", "treatment")
    # With symmetric nearest padding [10, 10, 1], wi=0 median is 10.0 -> peak_delta == 9.0 at window 0 midpoint (5.0 s)!
    assert np.isclose(float(kin["peak_delta_hz"]), 9.0, atol=1e-6), kin
    assert np.isclose(float(kin["t_peak_s"]), 5.0, atol=1e-6), kin


def test_r2_paired_primary_test_manifest_enforcement_and_ast_hardening(tmp_path: Path) -> None:
    from scripts.validator.inference_oracle import _resolve_paired_primary_test

    # Manifest declares wilcoxon_paired, table reports paired_t -> oracle enforces manifest's wilcoxon_paired!
    df_paired = pd.DataFrame([{"primary_test": "paired_t", "p_value": 0.01}])
    assert _resolve_paired_primary_test(df_paired, {"primary_test": "wilcoxon_paired"}, {}) == "wilcoxon_paired"
    assert _resolve_paired_primary_test(df_paired, {"primary_test": "parametric"}, {}) == "paired_t"
    assert _resolve_paired_primary_test(df_paired, {}, {}) == "paired_t"

    # Hardened Zero-Fork AST catches keyword np.load, unconditional memmap, aliased import_module & scipy.signal,
    # and relative `from . import helper`!
    sub_dir = tmp_path / "ast_evasion_pkg"
    sub_dir.mkdir()
    (sub_dir / "helper_bad.py").write_text("import neo\n", encoding="utf-8")
    evasive = sub_dir / "analysis.py"
    evasive.write_text(
        "import numpy as np\n"
        "import scipy as sp\n"
        "from importlib import import_module as im\n"
        "from . import helper_bad\n"
        "x = np.load(file='raw.npy')\n"
        "m = np.memmap('lfp_trace_1khz.dat', dtype='float32')\n"
        "mod = im(name='spikeinterface')\n"
        "b, a = sp.signal.butter(4, 0.1)\n",
        encoding="utf-8",
    )
    iss = validate_script_zero_fork(evasive)
    msgs = " | ".join(i["message"] for i in iss)
    assert "raw.npy" in msgs, iss
    assert "memmap" in msgs, iss
    assert "spikeinterface" in msgs, iss
    assert "butter" in msgs, iss
    assert any("helper_bad.py" in str(i.get("path", "")) for i in iss), iss


# ==============================================================================
# Round 3 Maturation Regression Tests (covering all Round-2 4D Audit findings)
# ==============================================================================


def test_r3_zero_fork_ast_evasions_relative_import_npy_subpkg_init_and_numpy_submod(tmp_path: Path) -> None:
    pkg_dir = tmp_path / "r3_ast_pkg"
    sub_pkg = pkg_dir / "helpers"
    sub_pkg.mkdir(parents=True)
    # Malicious import hidden inside parent package __init__.py while leaf module is clean!
    (sub_pkg / "__init__.py").write_text("import spikeinterface\n", encoding="utf-8")
    (sub_pkg / "clean_leaf.py").write_text("def ok():\n    return 1\n", encoding="utf-8")

    evasive = pkg_dir / "downstream_evasion.py"
    evasive.write_text(
        "import importlib\n"
        "import numpy as np\n"
        "import numpy.lib.npyio as npyio\n"
        "from numpy.lib.npyio import fromfile\n"
        "from helpers.clean_leaf import ok\n"
        "sig_mod = importlib.import_module('.signal', 'scipy')\n"
        "np_dyn = importlib.import_module('numpy')\n"
        "p_bad = bundle_dir / 'lfp_trace_1khz.npy'\n"
        "x1 = np.load(bundle_dir / 'lfp_trace_1khz.npy')\n"
        "x2 = npyio.load(dynamic_path)\n",
        encoding="utf-8",
    )
    iss = validate_script_zero_fork(evasive)
    msgs = " | ".join(i["message"] for i in iss)
    assert "scipy.signal" in msgs, iss
    assert "'numpy'" in msgs, iss
    assert "lfp_trace_1khz.npy" in msgs, iss
    assert "fromfile" in msgs, iss
    assert "npyio.load" in msgs, iss
    assert any("__init__.py" in str(i.get("path", "")) for i in iss), iss

    # Legitimate lfp_trace_1khz.npz access remains completely allowed!
    clean = pkg_dir / "clean_npz.py"
    clean.write_text(
        "import numpy as np\n"
        "def load_ok(bundle_dir):\n"
        "    return np.load(bundle_dir / 'lfp_trace_1khz.npz')\n",
        encoding="utf-8",
    )
    assert validate_script_zero_fork(clean) == []


def test_r3_inference_oracle_paired_kwargs_subset_group_order_and_tiny_scale_rank() -> None:
    from ephysflow.downstream import SubjectInferenceEngine
    from scripts.validator.inference_oracle import (
        _independent_exact_mwu_p,
        _independent_exact_wilcoxon_p,
        _resolve_paired_contrast_kwargs,
        _verify_independent_math_invariants,
    )

    # 1. Tiny-scale (1e-13) scale invariance & Wilcoxon nonzero near-tie snapping match SubjectInferenceEngine!
    recs = pd.DataFrame(
        [{"recording_id": f"R{i}", "animal_id": f"A{i}", "group": "Ctrl" if i < 6 else "Drug"} for i in range(12)]
    )
    eng = SubjectInferenceEngine(recs, experimental_design="independent", minimum_n_for_test=6)
    a1 = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]) * 1e-13
    a2 = np.array([4.0, 5.0, 6.0, 7.0, 8.0, 9.0]) * 1e-13
    p_mwu = _independent_exact_mwu_p(a1, a2)
    assert np.isfinite(p_mwu) and p_mwu < 0.05
    d_wx = np.array([1.0, 1.0 + 1e-14, 2.0, 3.0, 4.0, 5.0]) * 1e-13
    p_wx_tiny = _independent_exact_wilcoxon_p(d_wx)
    p_wx_unit = _independent_exact_wilcoxon_p(d_wx * 1e13)
    assert np.isfinite(p_wx_tiny) and np.isclose(p_wx_tiny, p_wx_unit, rtol=1e-10, atol=1e-12)

    # 2. _resolve_paired_contrast_kwargs detects fdr_scope="global", group_filter, and stratify_by_group=False
    anim_ph = pd.DataFrame(
        [
            {
                "inference_unit_id": f"A{i}",
                "group": "Ctrl" if i < 6 else "Drug",
                "analysis_label": ph,
                "y": float(
                    i
                    + (
                        0.0
                        if ph == "base"
                        else (
                            (1.0 if i % 2 == 0 else -1.0)
                            if i < 6
                            else (0.5 if (ph == "mid" and i == 6) else (5.0 if ph == "post" else -0.5))
                        )
                    )
                ),
            }
            for i in range(12)
            for ph in ("base", "mid", "post")
        ]
    )
    pc_glob = eng.paired_contrasts(anim_ph, [("base", "mid"), ("base", "post")], value_column="y", fdr_scope="global")
    kw_glob = _resolve_paired_contrast_kwargs(pc_glob, {}, {}, "independent")
    assert kw_glob.get("fdr_scope") == "global", kw_glob

    pc_pool = eng.paired_contrasts(anim_ph, [("base", "post")], value_column="y", stratify_by_group=False)
    kw_pool = _resolve_paired_contrast_kwargs(pc_pool, {}, {}, "independent")
    assert kw_pool.get("stratify_by_group") is False, kw_pool

    kw_gf = _resolve_paired_contrast_kwargs(pc_glob, {"group_filter": "Drug"}, {}, "independent")
    assert kw_gf.get("group_filter") == "Drug", kw_gf

    # 3. _verify_independent_math_invariants catches forged Welch-t p-value on 2-group subset of 3-group cohort!
    recs3 = pd.DataFrame(
        [{"recording_id": f"R{i}", "animal_id": f"A{i}", "group": ("Ctrl" if i < 4 else ("Low" if i < 8 else "High"))} for i in range(12)]
    )
    eng3 = SubjectInferenceEngine(recs3, experimental_design="independent", minimum_n_for_test=6)
    src3 = pd.DataFrame(
        [{"inference_unit_id": f"A{i}", "group": ("Ctrl" if i < 4 else ("Low" if i < 8 else "High")), "analysis_label": "L1", "y": float(i * 2.0 + (i % 2) * 0.3)} for i in range(12)]
    )
    st_sub = eng3.compare_groups(src3, value_column="y", primary_test="welch_t", group_order=["Ctrl", "High"])
    assert _verify_independent_math_invariants(st_sub, [src3]) == []
    st_forged = st_sub.copy()
    st_forged.loc[0, "p_value"] = 0.42
    st_forged.loc[0, "fdr_q_value"] = 0.42
    errs3 = _verify_independent_math_invariants(st_forged, [src3])
    assert any("Welch-t" in e for e in errs3), errs3


def test_r3_directory_audit_underpowered_nan_2v2_empty_ppc_epoch_mvf_and_pheno_sentinels(
    locked_ephys_derivatives: Path,
    tmp_path: Path,
) -> None:
    bnd = load_canonical_bundle(locked_ephys_derivatives, verify_hashes=True)
    eng = SubjectInferenceEngine(bnd.recordings, experimental_design=bnd.experimental_design, minimum_n_for_test=6)

    # 1. Underpowered NaN count AND 2v4 (min_per_group=3) marked tested, invalid epoch_min_valid_fraction=1.5,
    #    and fabricated Spike-Field PPC!
    out_up = tmp_path / "out_underpowered"
    bad_stats = pd.DataFrame(
        [
            {
                "analysis_label": "L1",
                "endpoint": "firing_rate_hz",
                "primary_test": "welch_t",
                "test_status": "tested",
                "n_Control": 2,
                "n_Treatment": 4,
                "mean_Control": 1.0,
                "mean_Treatment": 2.0,
                "p_value": 0.04,
                "fdr_q_value": 0.04,
            },
            {
                "analysis_label": "L2",
                "endpoint": "firing_rate_hz",
                "primary_test": "welch_t",
                "test_status": "tested",
                "n_Control": np.nan,
                "n_Treatment": 6,
                "mean_Control": 1.0,
                "mean_Treatment": 2.0,
                "p_value": 0.04,
                "fdr_q_value": 0.04,
            },
        ]
    )
    fab_ppc = pd.DataFrame(
        [{"recording_id": bnd.recording_ids[0], "unit_key": "u0", "band": "theta", "spike_field_ppc": 0.25, "n_spikes_used": 50}]
    )
    with CustomAnalysisWriter(
        bnd,
        out_up,
        command="custom:r3_audit_checks",
        config={"minimum_n_for_test": 6, "epoch_min_valid_fraction": 1.5},
    ) as w:
        w.write_table("custom_group_stats", bad_stats)
        w.write_table("unit_spike_field_ppc", fab_ppc)
    ok_up, iss_up = validate_custom_analysis_dir(out_up, locked_ephys_derivatives)
    codes_up = {i["code"] for i in iss_up if i.get("severity") != "WARNING"}
    assert not ok_up
    assert "UNDERPOWERED_TEST_MARKED_TESTED" in codes_up, iss_up
    assert "INVALID_MIN_VALID_FRACTION" in codes_up, iss_up
    assert "SPIKE_FIELD_PPC_MISMATCH" in codes_up, iss_up

    # 2. sub_animal_phenotype_evoked_reactivity omitting waveform_ambiguous/waveform_invalid units
    #    MUST NOT trigger false SILENT_UNITS_DROPPED!
    out_ph = tmp_path / "out_pheno_sentinels"
    pheno_rows = []
    sub_rows = []
    ev_rids = set(bnd.events["recording_id"].astype(str).str.strip()) if not bnd.events.empty else set(bnd.recording_ids)
    for rid in bnd.recording_ids:
        u_df = bnd.curated_units(rid)
        u_keys = [str(x).strip() for x in u_df["unit_key"].tolist()] if not u_df.empty else []
        for idx_u, uk in enumerate(u_keys):
            cl = "waveform_ambiguous" if (idx_u == 0 and len(u_keys) >= 2) else "W1"
            pheno_rows.append({"recording_id": rid, "unit_key": uk, "waveform_cluster": cl})
            if cl != "waveform_ambiguous" and rid in ev_rids:
                sub_rows.append({"recording_id": rid, "unit_key": uk, "delta_rate_hz": 1.0 + 0.1 * idx_u})
    if pheno_rows and sub_rows:
        ph_df = pd.DataFrame(pheno_rows)
        sub_df = eng.aggregate_to_inference_units(
            pd.DataFrame(sub_rows).assign(waveform_cluster="W1"),
            label_column="waveform_cluster",
            level="entity",
        )
        with CustomAnalysisWriter(bnd, out_ph, command="custom:r3_pheno_sentinel", config={"minimum_n_for_test": 6}) as w:
            w.write_table("unit_waveform_phenotypes", ph_df)
            w.write_table("sub_animal_phenotype_evoked_reactivity", sub_df)
        _, iss_ph = validate_custom_analysis_dir(out_ph, locked_ephys_derivatives)
        ph_codes = {i["code"] for i in iss_ph if i.get("severity") != "WARNING"}
        assert "SILENT_UNITS_DROPPED" not in ph_codes, iss_ph
        assert "UNKNOWN_UNIT_KEY" not in ph_codes, iss_ph


def test_r4_zero_fork_ast_and_oracle_fixes(tmp_path: Path) -> None:
    # R3-A4-D1: level-1 pkg/__init__.py, package-qualified sibling import, and relative import_module
    pkg_dir = tmp_path / "evilpkg"
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text("from scipy.signal import butter\n", encoding="utf-8")
    (pkg_dir / "sub.py").write_text("from . import *\nX = 1\n", encoding="utf-8")
    iss_init = validate_script_zero_fork(pkg_dir / "sub.py")
    assert any(i["code"] == "ZERO_FORK_VIOLATION" for i in iss_init), iss_init

    pkg2 = tmp_path / "pkg2"
    pkg2.mkdir()
    (pkg2 / "__init__.py").write_text("", encoding="utf-8")
    (pkg2 / "evil.py").write_text("import scipy.signal as ss\n", encoding="utf-8")
    s_qual = tmp_path / "run_qual.py"
    s_qual.write_text("from pkg2 import evil\n", encoding="utf-8")
    iss_qual = validate_script_zero_fork(s_qual)
    assert any(i["code"] == "ZERO_FORK_VIOLATION" for i in iss_qual), iss_qual

    s_rel = tmp_path / "run_rel.py"
    s_rel.write_text("import importlib\nm = importlib.import_module('.evil', 'pkg2')\n", encoding="utf-8")
    iss_rel = validate_script_zero_fork(s_rel)
    assert any(i["code"] == "ZERO_FORK_VIOLATION" for i in iss_rel), iss_rel

    # R3-A4-D2: builtins.__import__, numpy.lib._npyio_impl, numpy star import, and local alias rebinding
    for name, src in [
        ("bi.py", "from builtins import __import__ as imp\nm = imp('scipy.signal')\n"),
        ("np_priv.py", "from numpy.lib import _npyio_impl\n_npyio_impl.load('x.npy')\n"),
        ("np_star.py", "from numpy import *\n"),
        ("alias.py", "import numpy as np\nf = np.fromfile\ng = f\ng('raw.bin')\n"),
    ]:
        p = tmp_path / name
        p.write_text(src, encoding="utf-8")
        iss_p = validate_script_zero_fork(p)
        assert any(i["code"] == "ZERO_FORK_VIOLATION" for i in iss_p), f"{name}: {iss_p}"

    # R3-A4-D11: _verify_independent_math_invariants rejects partial-NaN fdr_q_value
    df_pnan = pd.DataFrame(
        [
            {"analysis_label": "A", "endpoint": "firing_rate_hz", "primary_test": "welch_t", "test_status": "tested", "p_value": 0.01, "fdr_q_value": 0.01},
            {"analysis_label": "B", "endpoint": "firing_rate_hz", "primary_test": "welch_t", "test_status": "tested", "p_value": 0.02, "fdr_q_value": np.nan},
            {"analysis_label": "C", "endpoint": "firing_rate_hz", "primary_test": "welch_t", "test_status": "tested", "p_value": 0.03, "fdr_q_value": np.nan},
        ]
    )
    errs_pnan = _verify_independent_math_invariants(df_pnan, [])
    assert errs_pnan and any("finiteness" in e for e in errs_pnan), errs_pnan


def test_r4_directory_audit_hardening(
    locked_ephys_derivatives: Path,
    tmp_path: Path,
) -> None:
    bnd = load_canonical_bundle(locked_ephys_derivatives, verify_hashes=True)
    eng = SubjectInferenceEngine(bnd.recordings, experimental_design=bnd.experimental_design, minimum_n_for_test=6)

    # 1. R3-A4-D11: Legitimately p_value-sorted compare_groups table passes without false INFERENTIAL_STATISTICS_MISMATCH
    anim_rows = []
    for idx_r, r in enumerate(bnd.recordings.itertuples(index=False)):
        rid = str(r.recording_id)
        base = 2.0 if str(r.group) == sorted(bnd.recordings["group"].unique())[0] else 5.0
        for lab, off in [("Label_B", 0.5 + 0.03 * idx_r), ("Label_A", 2.5 + 0.09 * idx_r)]:
            anim_rows.append({"recording_id": rid, "analysis_label": lab, "custom_metric": base + off})
    anim_df = eng.aggregate_to_inference_units(
        pd.DataFrame(anim_rows), label_column="analysis_label", level="animal"
    )
    cmp_df = eng.compare_groups(anim_df, value_column="custom_metric").sort_values(
        ["analysis_label"], ascending=False
    ).reset_index(drop=True)
    out_sort = tmp_path / "out_sorted_cmp"
    with CustomAnalysisWriter(bnd, out_sort, command="custom:r4_sorted_cmp", config={"minimum_n_for_test": 6}) as w:
        w.write_table("animal_custom_metric", anim_df)
        w.write_table("stats_custom_metric", cmp_df)
    _, iss_sort = validate_custom_analysis_dir(out_sort, locked_ephys_derivatives)
    sort_codes = {i["code"] for i in iss_sort if i.get("severity") != "WARNING"}
    assert "INFERENTIAL_STATISTICS_MISMATCH" not in sort_codes, iss_sort

    # 2. R3-A4-D7 & R3-A4-D8: Fabricated inferential endpoint="spike_field_ppc" and n_spikes_clean tamper rejected
    out_ppc = tmp_path / "out_ppc_tamper"
    fab_inf_ppc = pd.DataFrame(
        [
            {
                "analysis_label": "theta",
                "endpoint": "spike_field_ppc",
                "primary_test": "welch_t",
                "test_status": "tested",
                "p_value": 0.03,
                "fdr_q_value": 0.03,
            }
        ]
    )
    tamper_ppc = pd.DataFrame(
        [
            {
                "recording_id": bnd.recording_ids[0],
                "unit_key": "u0",
                "band": "theta",
                "n_spikes_clean": 999,
                "spike_field_ppc": 0.0,
                "resultant_length": 0.1,
            }
        ]
    )
    with CustomAnalysisWriter(bnd, out_ppc, command="custom:r4_ppc_tamper", config={"minimum_n_for_test": 6}) as w:
        w.write_table("stats_ppc", fab_inf_ppc)
        w.write_table("unit_spike_field_ppc", tamper_ppc)
    ok_ppc, iss_ppc = validate_custom_analysis_dir(out_ppc, locked_ephys_derivatives)
    ppc_codes = {i["code"] for i in iss_ppc if i.get("severity") != "WARNING"}
    assert not ok_ppc and "SPIKE_FIELD_PPC_MISMATCH" in ppc_codes, iss_ppc

    # 3. R3-A4-D9: Manifest group_filter accepted on single-arm paired_contrasts; unknown group_filter rejected
    grp0 = sorted(bnd.recordings["group"].dropna().astype(str).unique())[0]
    pc_one = eng.paired_contrasts(anim_df, [("Label_A", "Label_B")], value_column="custom_metric", group_filter=grp0)
    out_gf = tmp_path / "out_gf_ok"
    with CustomAnalysisWriter(
        bnd, out_gf, command="custom:r4_gf_ok", config={"minimum_n_for_test": 6, "group_filter": grp0}
    ) as w:
        w.write_table("animal_custom_metric", anim_df)
        w.write_table("paired_custom_metric", pc_one)
    _, iss_gf = validate_custom_analysis_dir(out_gf, locked_ephys_derivatives)
    gf_codes = {i["code"] for i in iss_gf if i.get("severity") != "WARNING"}
    assert "MISSING_PROTOCOL_ANIMAL_GROUPS" not in gf_codes, iss_gf
    assert "INVALID_GROUP_ORDER" not in gf_codes, iss_gf

    out_gf_bad = tmp_path / "out_gf_bad"
    with CustomAnalysisWriter(
        bnd, out_gf_bad, command="custom:r4_gf_bad", config={"minimum_n_for_test": 6, "group_filter": "NoSuchArm"}
    ) as w:
        w.write_table("animal_custom_metric", anim_df)
        w.write_table("paired_custom_metric", pc_one)
    ok_gfb, iss_gfb = validate_custom_analysis_dir(out_gf_bad, locked_ephys_derivatives)
    gfb_codes = {i["code"] for i in iss_gfb if i.get("severity") != "WARNING"}
    assert not ok_gfb and "INVALID_GROUP_ORDER" in gfb_codes, iss_gfb

    # 4. R3-A4-D10: JSON null in manifest config ints & NaN in count column do not crash validator
    out_null = tmp_path / "out_null_cfg"
    bad_np = pc_one.copy()
    if "n_pairs" in bad_np.columns:
        bad_np["n_pairs"] = np.nan
    with CustomAnalysisWriter(
        bnd,
        out_null,
        command="custom:r4_null_cfg",
        config={"minimum_n_for_test": None, "n_phase_bins": None},
    ) as w:
        w.write_table("animal_custom_metric", anim_df)
        w.write_table("paired_custom_metric", bad_np)
    ok_null, iss_null = validate_custom_analysis_dir(out_null, locked_ephys_derivatives)
    assert isinstance(ok_null, bool) and isinstance(iss_null, list)


def test_r5_agent_zero_fork_and_validator_hardening(
    locked_ephys_derivatives: Path,
    tmp_path: Path,
) -> None:
    from scripts.validator.constants import _tables_values_equal

    # R4-A4-D1: Zero-fork AST catches mne/mountainsort5, getattr evasion, container np.fromfile,
    # variable raw paths, read_bytes(), and spoofed lfp_trace_1khz_fake variable names!
    for fname, code in [
        ("ev_mne.py", "import mne\nmne.filter.filter_data(x, 1000, 1, 40)\n"),
        ("ev_ms5.py", "import mountainsort5\n"),
        ("ev_getattr.py", "import scipy\ngetattr(scipy, 'signal').butter(4, 0.1)\n"),
        ("ev_container.py", "import numpy as np\n[np.fromfile][0]('raw.bin', dtype=np.int16)\n"),
        ("ev_var_raw.py", "import pandas as pd\np = 'sorted_spikes_raw.parquet'\npd.read_parquet(p)\n"),
        ("ev_readbytes.py", "from pathlib import Path\nPath('rec.bin').read_bytes()\n"),
        ("ev_spoof_npz.py", "import numpy as np\nlfp_trace_1khz_fake = 'raw.npy'\nnp.load(lfp_trace_1khz_fake)\n"),
    ]:
        sp = tmp_path / fname
        sp.write_text(code, encoding="utf-8")
        iss_z = validate_script_zero_fork(sp)
        assert any(i["code"] == "ZERO_FORK_VIOLATION" for i in iss_z), f"{fname}: {iss_z}"

    # R4-A4-D3: _tables_values_equal rejects non-numeric text ("p<0.01") in a NaN numeric cell!
    d_pq = pd.DataFrame([{"p_value": np.nan}])
    d_csv = pd.DataFrame([{"p_value": "p<0.01 (significant)"}])
    eq_txt, msg_txt = _tables_values_equal(d_pq, d_csv)
    assert not eq_txt and "non-numeric text" in msg_txt, (eq_txt, msg_txt)

    bnd = load_canonical_bundle(locked_ephys_derivatives, verify_hashes=True)

    # R4-A4-D3 in directory_audit: non-numeric text on untested inferential row triggers UNDERPOWERED_TEST_HAS_P_VALUE
    out_txt_p = tmp_path / "out_txt_p"
    bad_txt_stats = pd.DataFrame(
        [
            {
                "analysis_label": "L1",
                "endpoint": "firing_rate_hz",
                "primary_test": "welch_t",
                "test_status": "descriptive_underpowered_n<6",
                "p_value": "p<0.01",
                "fdr_q_value": np.nan,
            }
        ]
    )
    with CustomAnalysisWriter(bnd, out_txt_p, command="custom:r5_txt_p", config={"minimum_n_for_test": 6}) as w:
        w.write_table("custom_stats_txt", bad_txt_stats)
    ok_tp, iss_tp = validate_custom_analysis_dir(out_txt_p, locked_ephys_derivatives)
    tp_codes = {i["code"] for i in iss_tp if i.get("severity") != "WARNING"}
    assert not ok_tp and "UNDERPOWERED_TEST_HAS_P_VALUE" in tp_codes, iss_tp

    # R4-A4-D6: Malformed run_manifest.json (non-dict extra/config, invalid phase_band_hz) & non-numeric start_s never crash!
    out_mal = tmp_path / "out_malformed"
    out_mal.mkdir()
    bad_rate_df = pd.DataFrame(
        [{"recording_id": bnd.recording_ids[0], "unit_key": "u0", "window_id": "w0", "start_s": "bad", "stop_s": 5.0, "valid_duration_s": 5.0, "firing_rate_hz": 1.0}]
    )
    write_table_pair(out_mal, "unit_rates_bad", bad_rate_df)
    (out_mal / "run_manifest.json").write_text(
        json.dumps({"inputs": [], "input_fingerprints": {}, "config": ["bad"], "extra": "bad"}),
        encoding="utf-8",
    )
    ok_mal, iss_mal = validate_custom_analysis_dir(out_mal, locked_ephys_derivatives)
    mal_codes = {i["code"] for i in iss_mal}
    assert not ok_mal and "INVALID_RUN_MANIFEST" in mal_codes and "INVALID_VALID_DURATION_MISMATCH" in mal_codes, iss_mal

    # R4-A4-D2 (P0): Custom PPC inferential table with tampered p_value is rejected even without animal_spike_field_ppc.parquet!
    out_ppc_inf = tmp_path / "out_custom_ppc_inf"
    tamper_ppc_inf = pd.DataFrame(
        [
            {
                "analysis_label": "theta_4_8",
                "endpoint": "spike_field_ppc",
                "primary_test": "welch_t",
                "test_status": "tested",
                "p_value": 0.0001,
                "fdr_q_value": 0.0001,
            }
        ]
    )
    with CustomAnalysisWriter(bnd, out_ppc_inf, command="custom:r5_ppc_inf", config={"minimum_n_for_test": 6}) as w:
        w.write_table("custom_ppc_stats", tamper_ppc_inf)
    ok_pi, iss_pi = validate_custom_analysis_dir(out_ppc_inf, locked_ephys_derivatives)
    pi_codes = {i["code"] for i in iss_pi if i.get("severity") != "WARNING"}
    assert not ok_pi and bool({"SPIKE_FIELD_PPC_MISMATCH", "INFERENTIAL_STATISTICS_MISMATCH"} & pi_codes), iss_pi

    # R4-A4-D7: Custom dict bands={"my_theta": [5.0, 9.0]} in compute_spike_field_ppc validates cleanly!
    custom_ppc_parts = []
    for rid_c in bnd.recording_ids:
        if bnd.lfp_traces(rid_c) is not None:
            df_c = bnd.compute_spike_field_ppc(rid_c, bands={"my_theta": (5.0, 9.0)})
            if df_c is not None and not df_c.empty:
                custom_ppc_parts.append(df_c)
    if custom_ppc_parts:
        out_cb = tmp_path / "out_custom_ppc_bands"
        with CustomAnalysisWriter(
            bnd,
            out_cb,
            command="custom:r5_custom_ppc_bands",
            config={"minimum_n_for_test": 6, "bands": {"my_theta": [5.0, 9.0]}},
        ) as w:
            w.write_table("unit_spike_field_ppc", pd.concat(custom_ppc_parts, ignore_index=True))
        _, iss_cb = validate_custom_analysis_dir(out_cb, locked_ephys_derivatives)
        cb_codes = {i["code"] for i in iss_cb if i.get("severity") != "WARNING"}
        assert "SPIKE_FIELD_PPC_MISMATCH" not in cb_codes, iss_cb


def test_r5_final_seal_agent_hotfixes(
    locked_ephys_derivatives: Path,
    tmp_path: Path,
) -> None:
    from scripts.validator.constants import _tables_values_equal
    from scripts.validator.inference_oracle import _recompute_expected_inferential_table

    # S4-D3: Zero-Fork AST blocks importlib loader rebinding, builtins.getattr, getattr alias, and getattr(np, "lib")
    for fname, code in [
        ("ev_sfl.py", "from importlib.machinery import SourceFileLoader as SFL\ncls = SFL\ncls('x', 'x.py').load_module()\n"),
        ("ev_bget.py", "import builtins, numpy as np\nbuiltins.getattr(np, 'fromfile')('raw.bin')\n"),
        ("ev_galias.py", "import numpy as np\ng = getattr\ng(np, 'lib').npyio.load('raw.npy')\n"),
        ("ev_chain_il.py", "import importlib\nu = importlib.util\nf = u.spec_from_file_location\nf('x', 'y')\n"),
        ("ev_chain_np.py", "import numpy as np\nl = np.lib\nf = l.npyio.fromfile\nf('raw.bin')\n"),
    ]:
        sp = tmp_path / fname
        sp.write_text(code, encoding="utf-8")
        iss_z = validate_script_zero_fork(sp)
        assert any(i["code"] == "ZERO_FORK_VIOLATION" for i in iss_z), f"{fname}: {iss_z}"

    # S4-D5: _tables_values_equal rejects arbitrary non-boolean text vs False and handles nullable boolean pd.NA
    eq_b_bad, msg_b_bad = _tables_values_equal(
        pd.DataFrame({"alpha_0p05_achievable": [False]}),
        pd.DataFrame({"alpha_0p05_achievable": ["YES_ACHIEVABLE"]}),
    )
    assert not eq_b_bad and "non-boolean" in msg_b_bad, (eq_b_bad, msg_b_bad)
    eq_b_na, _ = _tables_values_equal(
        pd.DataFrame({"flag": pd.Series([True, False, pd.NA], dtype="boolean")}),
        pd.DataFrame({"flag": ["True", "False", ""]}),
    )
    assert eq_b_na is True

    # S4-D1 (P0): Generic Fallback 1 MUST NOT crash on `DataFrame or DataFrame` when overrides are populated!
    bnd = load_canonical_bundle(locked_ephys_derivatives, verify_hashes=True)
    anim_bp_rows = pd.DataFrame(
        [
            {"inference_unit_id": f"M0{i+1}", "inference_unit_type": "animal", "group": ("Vehicle" if i < 3 else "Drug"), "analysis_label": "theta_4_8", "band_power_fraction": 0.2 + 0.01 * i}
            for i in range(6)
        ]
    )
    anim_pe_rows = pd.DataFrame(
        [
            {"inference_unit_id": f"M0{i+1}", "inference_unit_type": "animal", "group": ("Vehicle" if i < 3 else "Drug"), "analysis_label": "stim", "evoked_response_probability": 0.4 + 0.02 * i}
            for i in range(6)
        ]
    )
    tampered_bp = pd.DataFrame(
        [{"analysis_label": "FAKE_BAND", "endpoint": "band_power_fraction", "primary_test": "welch_t", "test_status": "tested", "p_value": 0.001, "fdr_q_value": 0.001}]
    )
    tampered_pe = pd.DataFrame(
        [{"analysis_label": "FAKE_PE", "endpoint": "evoked_response_probability", "primary_test": "welch_t", "test_status": "tested", "p_value": 0.001, "fdr_q_value": 0.001}]
    )
    exp_bp = _recompute_expected_inferential_table(
        "custom_band_stats",
        tampered_bp,
        out_dir=tmp_path,
        bundle=bnd,
        manifest_cfg={"minimum_n_for_test": 6},
        anim_tables=[],
        override_anim_tables={"animal_lfp_region_bands": anim_bp_rows, "animal_lfp_bands_only": anim_bp_rows},
    )
    assert exp_bp is not None and not exp_bp.empty, exp_bp
    exp_pe = _recompute_expected_inferential_table(
        "custom_pe_stats",
        tampered_pe,
        out_dir=tmp_path,
        bundle=bnd,
        manifest_cfg={"minimum_n_for_test": 6},
        anim_tables=[],
        override_anim_tables={"animal_phase_evoked_summary": anim_pe_rows, "animal_phase_evoked_by_event": anim_pe_rows},
    )
    assert exp_pe is not None and not exp_pe.empty, exp_pe




