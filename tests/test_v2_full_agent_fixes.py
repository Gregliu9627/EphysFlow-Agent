"""Comprehensive regression tests for EphysFlow-Agent full audit fixes (v2.0.2)."""

from __future__ import annotations

import inspect
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import pytest

import ephysflow.downstream as ds
from ephysflow.contracts import write_table_pair
from ephysflow.downstream import CustomAnalysisWriter, SubjectInferenceEngine, load_canonical_bundle
from ephysflow.provenance import full_sha256

from playbooks.phase_sliding_dynamics import _compute_unit_kinetics, run_phase_sliding_dynamics
from playbooks.region_coupling_phase_evoked import (
    _resolve_region_for_recording,
    main as pb3_main,
    run_region_lfp_coupling,
)
from playbooks.repeated_stim_adaptation import run_repeated_stim_adaptation
from scripts.validate_custom_analysis import (
    _build_bundle_region_lookup,
    _verify_independent_math_invariants,
    resolve_locked_lfp_region,
    validate_custom_analysis_dir,
    validate_script_zero_fork,
)
from tests.test_skill_playbooks_and_validator import locked_ephys_derivatives  # noqa: F401

AGENT_ROOT = Path(__file__).resolve().parents[1]


def test_downstream_api_doc_parity_with_inspect_signature() -> None:
    """Every public symbol in `ephysflow.downstream.__all__` and key signatures must match `references/downstream-primitives-api.md`."""
    doc_text = (AGENT_ROOT / "references" / "downstream-primitives-api.md").read_text(encoding="utf-8")
    for sym in ds.__all__:
        assert sym in doc_text, f"Missing ephysflow.downstream symbol {sym!r} in references/downstream-primitives-api.md"

    # Verify critical keyword-only and parameter names match inspect.signature
    sig_meas = inspect.signature(ds.ExposureClock.measure_spike_trains)
    assert sig_meas.parameters["min_valid_fraction"].default is None
    assert "min_valid_fraction: float | None = None" in doc_text

    sig_comp = inspect.signature(ds.SubjectInferenceEngine.aggregate_composition)
    assert sig_comp.parameters["cluster_column"].default is inspect.Parameter.empty
    assert "cluster_column: str" in doc_text

    sig_ppc = inspect.signature(ds.CanonicalEphysBundle.compute_spike_field_ppc)
    assert sig_ppc.parameters["bands"].default is None
    assert "bands: dict[str, tuple[float, float]] | None = None" in doc_text

    sig_writer = inspect.signature(ds.CustomAnalysisWriter.__init__)
    assert "script_path" in sig_writer.parameters and "legacy_owned_files" in sig_writer.parameters
    assert "script_path: str | Path | None = None" in doc_text
    assert "annotate_exploratory_rs_fs" in doc_text
    assert "comp_label - ref_label" in doc_text


def test_playbook2_kinetics_1bin_spike_immunity_unified_tail_and_peak() -> None:
    """Playbook 2 kinetics must ignore a 1-bin noise spike on t50_onset_s, unify tail slices, and emit peak_delta_hz."""
    rows = []
    # Baseline: 4 bins at 2.0 Hz
    for i in range(4):
        rows.append({"phase": "baseline", "start_s": float(i * 10), "stop_s": float((i + 1) * 10), "firing_rate_hz": 2.0})
    # Treatment: 9 bins starting at t=40s.
    # Bin 0 = 2.0, Bin 1 = 50.0 (1-bin noise spike!), Bins 2..4 = 2.0, Bins 5..8 = 6.0 (true sustained step at t_rel=55s)
    trt_rates = [2.0, 50.0, 2.0, 2.0, 2.0, 6.0, 6.0, 6.0, 6.0]
    for i, r in enumerate(trt_rates):
        rows.append({"phase": "treatment", "start_s": float(40 + i * 10), "stop_s": float(50 + i * 10), "firing_rate_hz": r})
    kin = _compute_unit_kinetics(pd.DataFrame(rows), "baseline", "treatment")
    # 3-point median kills the 1-bin 50.0 spike at bin 1 -> t50 MUST cross at bin 5 (t_rel = 55s), NOT bin 1 (15s)!
    assert kin["t50_onset_s"] >= 50.0, f"1-bin spike fooled t50_onset_s: {kin}"
    assert np.isclose(kin["steady_state_rate_hz"], 6.0, atol=1e-6)
    assert np.isclose(kin["steady_state_delta_hz"], 4.0, atol=1e-6)
    assert np.isclose(kin["plateau_iqr_hz"], 0.0, atol=1e-6)
    assert np.isclose(kin["peak_delta_hz"], 4.0, atol=1e-6)
    assert np.isfinite(kin["t_peak_s"]) and kin["t_peak_s"] >= 50.0


def test_playbook3_bipolar_region_resolution_and_half_flag_fail_closed() -> None:
    """Bipolar 'WB01-WB02' resolves shared constituent region cleanly; half-specified --phase-band-lo fails closed."""
    regs = pd.DataFrame(
        [
            {"recording_id": "R1", "stream_id": "WBC", "channel_id": "WB01", "region": "CA1"},
            {"recording_id": "R1", "stream_id": "WBC", "channel_id": "WB02", "region": "CA1"},
            {"recording_id": "R1", "stream_id": "WBC", "channel_id": "WB03", "region": "PFC"},
        ]
    )

    class _DummyBundle:
        def lfp_source_domain(self, rid: str) -> str:
            return "WBC"

    bnd = _DummyBundle()
    lfp_strict = _build_bundle_region_lookup(regs, stream_id="LFP", allow_wbc_fallback=False)
    lfp_wbc = _build_bundle_region_lookup(regs, stream_id="LFP", allow_wbc_fallback=True)
    # Same-region bipolar pair -> "CA1"
    assert resolve_locked_lfp_region(bnd, "R1", "WB01-WB02", lfp_strict, lfp_wbc) == "CA1"
    assert _resolve_region_for_recording(bnd, "R1", "WB01-WB02", lfp_strict, lfp_wbc) == "CA1"
    # Cross-region bipolar pair -> "unmapped"
    assert resolve_locked_lfp_region(bnd, "R1", "WB02-WB03", lfp_strict, lfp_wbc) == "unmapped"
    assert _resolve_region_for_recording(bnd, "R1", "WB02-WB03", lfp_strict, lfp_wbc) == "unmapped"

    with pytest.raises(SystemExit):
        pb3_main(["--derivatives", "/nonexistent", "--output-dir", "/tmp/out_err", "--phase-band-lo", "6.0"])


def test_hardened_zero_fork_ast_checks(tmp_path: Path) -> None:
    """Verify safe scipy.signal utility whitelist vs blocked raw DSP, dynamic imports, variable np.load, and raw path lookups."""
    safe_script = tmp_path / "safe_custom.py"
    safe_script.write_text(
        "from scipy.signal import find_peaks, savgol_filter\n"
        "from ephysflow.downstream import load_canonical_bundle, CustomAnalysisWriter\n"
        "def run(d):\n"
        "    return find_peaks([0, 1, 0])\n",
        encoding="utf-8",
    )
    assert validate_script_zero_fork(safe_script) == []

    bad_script = tmp_path / "bad_custom.py"
    bad_script.write_text(
        "import importlib\n"
        "import numpy as np\n"
        "from scipy import signal\n"
        "from scipy.signal import butter\n"
        "import ephysflow.io\n"
        "m = importlib.import_module('spikeinterface')\n"
        "def sneaky(bundle):\n"
        "    p = bundle.recordings['file_path'].iloc[0]\n"
        "    return np.load(p)\n",
        encoding="utf-8",
    )
    issues = validate_script_zero_fork(bad_script)
    msgs = "\n".join(i["message"] for i in issues)
    assert len(issues) >= 6, issues
    assert "scipy" in msgs and "butter" in msgs and "ephysflow.io" in msgs
    assert "import_module" in msgs or "spikeinterface" in msgs
    assert "file_path" in msgs
    assert "np.load" in msgs


def test_playbooks_writer_manifests_sub_animal_tamper_and_custom_behavioral_table(
    locked_ephys_derivatives: Path, tmp_path: Path
) -> None:
    """Verify all 3 playbooks emit CustomAnalysisWriter manifests + script_path, missing script_path fails,
    forged sub-animal p-value fails, and custom behavioral `animal_maze_phase` passes cleanly."""
    # 1. Run all 3 playbooks and verify CustomAnalysisWriter script_path + validator PASS
    out1 = tmp_path / "pb1_out"
    run_repeated_stim_adaptation(
        locked_ephys_derivatives, out1, event_name="stim", pre_s=1.0, post_s=1.0,
        baseline_start_s=-1.0, baseline_stop_s=0.0, response_start_s=0.0, response_stop_s=1.0,
    )
    mf1 = json.loads((out1 / "run_manifest.json").read_text(encoding="utf-8"))
    assert Path(mf1["extra"]["script_path"]).name == "repeated_stim_adaptation.py"
    assert (out1 / "unit_adaptation_slopes.parquet").is_file()
    assert (out1 / "own_last_minus_first_statistics.parquet").is_file()
    ok1, iss1 = validate_custom_analysis_dir(out1, locked_ephys_derivatives)
    assert ok1, iss1

    out2 = tmp_path / "pb2_out"
    run_phase_sliding_dynamics(locked_ephys_derivatives, out2, window_s=4.0, step_s=4.0)
    mf2 = json.loads((out2 / "run_manifest.json").read_text(encoding="utf-8"))
    assert Path(mf2["extra"]["script_path"]).name == "phase_sliding_dynamics.py"
    kin2 = pd.read_parquet(out2 / "unit_phase_kinetics.parquet")
    assert {"peak_delta_hz", "t_peak_s"} <= set(kin2.columns)
    ok2, iss2 = validate_custom_analysis_dir(out2, locked_ephys_derivatives)
    assert ok2, iss2

    out3 = tmp_path / "pb3_out"
    run_region_lfp_coupling(locked_ephys_derivatives, out3, event_name="stim", evoked_window_ms=(0.0, 200.0))
    mf3 = json.loads((out3 / "run_manifest.json").read_text(encoding="utf-8"))
    assert Path(mf3["extra"]["script_path"]).name == "region_coupling_phase_evoked.py"
    ok3, iss3 = validate_custom_analysis_dir(out3, locked_ephys_derivatives)
    assert ok3, iss3

    # 2. Missing declared extra['script_path'] must fail closed with ZERO_FORK_VIOLATION!
    out_missing_sp = tmp_path / "pb1_missing_sp"
    shutil.copytree(out1, out_missing_sp)
    mf_m = json.loads((out_missing_sp / "run_manifest.json").read_text(encoding="utf-8"))
    mf_m["extra"]["script_path"] = str(tmp_path / "does_not_exist_999.py")
    (out_missing_sp / "run_manifest.json").write_text(json.dumps(mf_m, indent=2) + "\n", encoding="utf-8")
    ok_msp, iss_msp = validate_custom_analysis_dir(out_missing_sp, locked_ephys_derivatives)
    assert not ok_msp and any(i["code"] == "ZERO_FORK_VIOLATION" for i in iss_msp), iss_msp

    # 3. Forged sub-animal p-value must fail with INFERENTIAL_STATISTICS_MISMATCH!
    bnd = load_canonical_bundle(locked_ephys_derivatives, verify_hashes=True)
    inf = SubjectInferenceEngine(bnd.recordings, experimental_design=bnd.experimental_design, minimum_n_for_test=4)
    u_rows = pd.read_parquet(out1 / "unit_trial_responses.parquet")
    sub_sum = inf.aggregate_to_inference_units(u_rows, label_column="trial_label", level="entity")
    sub_st = inf.compare_groups(sub_sum, value_column="delta_rate_hz", primary_test="welch_t")
    sub_st_bad = sub_st.copy()
    sub_st_bad["p_value"] = 0.0001
    sub_st_bad["fdr_q_value"] = 0.0001
    out_sub_bad = tmp_path / "custom_sub_tamper"
    with CustomAnalysisWriter(bnd, out_sub_bad, command="custom:sub_tamper", config={"minimum_n_for_test": 4}) as w:
        w.write_table("sub_animal_trial_summary", sub_sum)
        w.write_table("sub_animal_trial_statistics", sub_st_bad)
    ok_sb, iss_sb = validate_custom_analysis_dir(out_sub_bad, locked_ephys_derivatives)
    assert not ok_sb and any(i["code"] == "INFERENTIAL_STATISTICS_MISMATCH" for i in iss_sb), iss_sb

    # 4. Independent BH-FDR / Welch-t invariant checker catches forged q-values directly
    fake_q = pd.DataFrame([{"p_value": 0.01, "fdr_q_value": 0.01}, {"p_value": 0.04, "fdr_q_value": 0.01}])
    assert _verify_independent_math_invariants(fake_q, [])

    # 5. Custom behavioral table `animal_maze_phase` (contains 'phase' in stem, non-ephys metric `speed_cm_s`) passes cleanly!
    anim_recs = bnd.recordings[["animal_id", "group"]].drop_duplicates().reset_index(drop=True)
    beh_rows = [
        {"inference_unit_id": r.animal_id, "group": r.group, "analysis_label": ph, "speed_cm_s": float(10.0 + idx + pi)}
        for idx, r in enumerate(anim_recs.itertuples(index=False))
        for pi, ph in enumerate(("habituation", "exploration"))
    ]
    beh_df = pd.DataFrame(beh_rows)
    beh_st = inf.compare_groups(beh_df, value_column="speed_cm_s", primary_test="welch_t")
    out_beh = tmp_path / "custom_behavioral_phase"
    with CustomAnalysisWriter(bnd, out_beh, command="custom:maze_behavior", config={"minimum_n_for_test": 4}) as w:
        w.write_table("animal_maze_phase", beh_df)
        w.write_table("maze_phase_statistics", beh_st)
    ok_beh, iss_beh = validate_custom_analysis_dir(out_beh, locked_ephys_derivatives)
    assert ok_beh, iss_beh
