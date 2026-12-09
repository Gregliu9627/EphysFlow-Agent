"""Comprehensive v2 overhaul tests for EphysFlow-Agent playbooks, exit-contract validator,
5-recipe interoperability, Section B capabilities, and Zero-Fork AST auditing.
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from ephysflow.cli import app
from ephysflow.cli_human.excel_sheet import read_excel_workbook, write_excel_workbook
from ephysflow.contracts import write_table_pair
from ephysflow.downstream import CustomAnalysisWriter, SubjectInferenceEngine, load_canonical_bundle
from ephysflow.paths import RecordingLayout
from ephysflow.provenance import full_sha256, write_run_manifest
from playbooks.phase_sliding_dynamics import run_phase_sliding_dynamics
from playbooks.region_coupling_phase_evoked import run_region_lfp_coupling
from playbooks.repeated_stim_adaptation import run_repeated_stim_adaptation
from scripts.validate_custom_analysis import validate_custom_analysis_dir, validate_script_zero_fork


@pytest.fixture(scope="module")
def v2_locked_project(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """Create a 6-animal (Vehicle vs Drug) locked v2 bundle with 1 kHz persisted LFP,
    epochs, events, regions, Spike-Field PPC, and channel MUA."""
    tmp = tmp_path_factory.mktemp("agent_v2_overhaul")
    raw_dir = tmp / "raw"
    raw_dir.mkdir()
    proj_dir = tmp / "study"

    sf = 10000.0
    dur_s = 30.0
    n = int(dur_s * sf)
    t = np.arange(n) / sf
    wf_t = np.linspace(-0.4, 0.8, 13)
    wf = (-120.0 * np.exp(-0.5 * (wf_t / 0.14) ** 2) + 38.0 * np.exp(-0.5 * ((wf_t - 0.32) / 0.18) ** 2)).astype(np.float32)

    for idx in range(6):
        grp = "Vehicle" if idx < 3 else "Drug"
        rng = np.random.default_rng(900 + idx)
        sig = rng.normal(0.0, 7.0, size=(n, 2)).astype(np.float32)
        sig[:, 0] += (30.0 * np.cos(2 * np.pi * 8.0 * t)).astype(np.float32)
        sig[:, 1] += (25.0 * np.sin(2 * np.pi * 8.0 * t)).astype(np.float32)
        for st in np.arange(0.5, dur_s - 0.5, 0.25 if grp == "Drug" else 0.35):
            k = int(round(st * sf))
            sig[k : k + len(wf), 0] += wf
            sig[k : k + len(wf), 1] += wf * 0.9
        np.save(raw_dir / f"M0{idx + 1}_{grp}.npy", sig)

    runner = CliRunner()
    assert runner.invoke(app, ["init", "--raw-dir", str(raw_dir), "--out", str(proj_dir), "--fs", "10000"]).exit_code == 0
    sheet_p = proj_dir / "experiment_sheet.xlsx"
    sh = read_excel_workbook(sheet_p)
    recs = sh["Recordings"]
    recs["group"] = ["Vehicle" if "Vehicle" in str(r) else "Drug" for r in recs["recording_id"]]
    recs["animal_id"] = [str(r).split("_")[0] for r in recs["recording_id"]]
    recs["wb_input_reference"] = "hardware_native"
    recs["lfp_input_reference"] = "hardware_native"
    sh["Recordings"] = recs

    hw = sh["Hardware"].set_index("key")
    hw.loc["experimental_design", "value"] = "independent"
    hw.loc["electrode_type", "value"] = "microwire"
    hw.loc["sorting_mode", "value"] = "per_channel"
    hw.loc["sorter_name", "value"] = "mock_threshold"
    hw.loc["spike_reference", "value"] = "none"
    hw.loc["enable_channel_mua", "value"] = "true"
    sh["Hardware"] = hw.reset_index()

    ev_rows, ep_rows, reg_rows = [], [], []
    for idx_r, rid in enumerate(recs["recording_id"].tolist()):
        ev_rows.append({"recording_id": rid, "event_id": f"{rid}_e1", "event_name": "stim", "event_time_s": "8"})
        ev_rows.append({"recording_id": rid, "event_id": f"{rid}_e2", "event_name": "stim", "event_time_s": "18"})
        ep_rows.append({"recording_id": rid, "epoch_id": "ep_base", "phase": "baseline", "start_time": "0", "stop_time": "15"})
        ep_rows.append({"recording_id": rid, "epoch_id": "ep_drug", "phase": "treatment", "start_time": "15", "stop_time": "END"})
        reg_rows.append({"recording_id": rid, "stream_id": "WBC", "channel_id": "WB01", "region": "IL" if idx_r % 2 == 0 else "LS"})
        reg_rows.append({"recording_id": rid, "stream_id": "WBC", "channel_id": "WB02", "region": "LS" if idx_r % 2 == 0 else "IL"})
    sh["Events"] = pd.DataFrame(ev_rows)
    sh["Epochs"] = pd.DataFrame(ep_rows)
    sh["Regions"] = pd.DataFrame(reg_rows)
    write_excel_workbook(sheet_p, sh)

    assert runner.invoke(app, ["precheck", str(proj_dir)]).exit_code == 0
    assert runner.invoke(app, ["upstream", str(proj_dir)]).exit_code == 0
    deriv = proj_dir / "derivatives"
    for rid in recs["recording_id"].tolist():
        lay = RecordingLayout(deriv, rid, sorting_mode="per_channel", sorter="mock_threshold")
        tpl = pd.read_csv(lay.review / "curation_overrides_template.csv", dtype=str, keep_default_na=False)
        tpl["decision"] = np.where(tpl["auto_tier"] == "empty_cohort", "confirm_empty", "retain")
        tpl["reviewer"] = "DrV2Agent"
        tpl.to_csv(lay.review / "curation_overrides.csv", index=False)
    assert runner.invoke(app, ["resume", str(proj_dir)]).exit_code == 0
    return proj_dir, deriv


def test_all_five_standard_recipes_pass_agent_exit_validator(v2_locked_project: tuple[Path, Path]) -> None:
    proj_dir, deriv = v2_locked_project
    runner = CliRunner()
    recipe_cmds = [
        ["analyze", str(proj_dir), "--recipe", "evoked-psth", "--event-name", "stim",
         "--pre-sec", "3", "--post-sec", "3", "--baseline-start-sec", "-3", "--baseline-stop-sec", "0",
         "--response-start-sec", "0", "--response-stop-sec", "3"],
        ["analyze", str(proj_dir), "--recipe", "repeated-stim", "--event-name", "stim",
         "--pre-sec", "3", "--post-sec", "3", "--baseline-start-sec", "-3", "--baseline-stop-sec", "0",
         "--response-start-sec", "0", "--response-stop-sec", "3"],
        ["analyze", str(proj_dir), "--recipe", "phase-pharmacology"],
        ["analyze", str(proj_dir), "--recipe", "phenotype-compare"],
        ["analyze", str(proj_dir), "--recipe", "lfp-spectral"],
    ]
    for cmd in recipe_cmds:
        r_name = cmd[cmd.index("--recipe") + 1]
        res = runner.invoke(app, cmd)
        assert res.exit_code == 0, f"Recipe {r_name} failed: {res.output}"
        ok, issues = validate_custom_analysis_dir(deriv / "recipes" / r_name, deriv)
        assert ok, f"Standard recipe {r_name} failed Agent exit validator: {issues}"


def test_upgraded_playbooks_1_2_3_and_custom_band_phase_pass_validator(
    v2_locked_project: tuple[Path, Path], tmp_path: Path
) -> None:
    _, deriv = v2_locked_project

    # Playbook 1: per-trial + per-minute slopes & group-stratified first_vs_last_trial_paired
    out1 = tmp_path / "pb1_v2"
    run_repeated_stim_adaptation(
        deriv, out1, event_name="stim", pre_s=3.0, post_s=3.0,
        baseline_start_s=-3.0, baseline_stop_s=0.0, response_start_s=0.0, response_stop_s=3.0,
    )
    assert (out1 / "adaptation_time_slope_statistics.parquet").is_file()
    fl = pd.read_parquet(out1 / "first_vs_last_trial_paired.parquet")
    assert set(fl["group"].astype(str)) == {"Vehicle", "Drug"}
    ok1, iss1 = validate_custom_analysis_dir(out1, deriv)
    assert ok1, iss1

    # Playbook 2: exact non-overlapping epoch unit_phase_summary + steady_state_delta_statistics
    out2 = tmp_path / "pb2_v2"
    run_phase_sliding_dynamics(deriv, out2, window_s=5.0, step_s=5.0, vehicle_arm="Vehicle", treatment_arm="Drug")
    assert (out2 / "unit_phase_summary.parquet").is_file()
    assert (out2 / "steady_state_delta_statistics.parquet").is_file()
    ok2, iss2 = validate_custom_analysis_dir(out2, deriv)
    assert ok2, iss2

    # Playbook 3: custom causal phase_band_hz=(6.0, 10.0) + region aperiodic + unbiased coupling + Spike-Field PPC!
    out3 = tmp_path / "pb3_v2"
    res3 = run_region_lfp_coupling(deriv, out3, event_name="stim", phase_band_hz=(6.0, 10.0))
    assert res3["has_spike_field_ppc"] is True
    assert (out3 / "animal_lfp_aperiodic_by_region.parquet").is_file()
    assert (out3 / "lfp_aperiodic_region_statistics.parquet").is_file()
    assert (out3 / "spike_field_ppc_statistics.parquet").is_file()
    assert (out3 / "phase_evoked_modulation_statistics.parquet").is_file()
    assert (out3 / "lfp_wpli_coupling_statistics.parquet").is_file()
    pe3 = pd.read_parquet(out3 / "unit_phase_evoked_summary.parquet")
    assert {"lfp_pairing_scope", "phase_ppc"} <= set(pe3.columns)
    assert set(pe3["lfp_pairing_scope"].astype(str)) <= {"same_channel", "same_region", "recording_fallback"}
    cpl3 = pd.read_parquet(out3 / "lfp_region_pair_coupling.parquet")
    assert {"wpli_debiased", "ppc", "orth_amplitude_envelope_correlation"} <= set(cpl3.columns)
    ok3, iss3 = validate_custom_analysis_dir(out3, deriv)
    assert ok3, iss3


def test_validator_zero_fork_ast_did_word_boundary_underpowered_and_grid_checks(
    v2_locked_project: tuple[Path, Path], tmp_path: Path
) -> None:
    _, deriv = v2_locked_project
    bnd = load_canonical_bundle(deriv, verify_hashes=True)

    # 1. Zero-Fork AST audit catches forbidden imports & raw file loads, accepts clean downstream script
    bad_script = tmp_path / "bad_custom.py"
    bad_script.write_text(
        "import spikeinterface as si\nfrom scipy import signal\nimport numpy as np\nx = np.load('M01.npy')\n",
        encoding="utf-8",
    )
    zf_issues = validate_script_zero_fork(bad_script)
    assert len(zf_issues) >= 3 and all(i["code"] == "ZERO_FORK_VIOLATION" for i in zf_issues)

    good_script = tmp_path / "good_custom.py"
    good_script.write_text(
        "from ephysflow.downstream import load_canonical_bundle, CustomAnalysisWriter\n",
        encoding="utf-8",
    )
    assert validate_script_zero_fork(good_script) == []

    # 2. CustomAnalysisWriter + word-boundary "did" check (stem 'unit_candidates' must NOT trigger has_vehicle_did=False!)
    out_cand = tmp_path / "custom_candidates"
    with CustomAnalysisWriter(
        bnd, out_cand, command="custom:candidates",
        extra={"has_vehicle_did": False, "script_path": str(good_script)},
    ) as w:
        w.write_table("unit_candidates", pd.DataFrame([{"recording_id": r, "score": 1.0} for r in bnd.recording_ids]))
    ok_c, iss_c = validate_custom_analysis_dir(out_cand, deriv)
    assert ok_c, iss_c

    # Passing bad_script via --script / script_path fails with ZERO_FORK_VIOLATION
    ok_zf, iss_zf = validate_custom_analysis_dir(out_cand, deriv, script_path=bad_script)
    assert not ok_zf and any(i["code"] == "ZERO_FORK_VIOLATION" for i in iss_zf)

    # 3. Universal UNDERPOWERED_TEST_MARKED_TESTED & expanded _FORBIDDEN_ENTITY_COLS & universal multi-label grid
    out_bad = tmp_path / "custom_bad_stats"
    with CustomAnalysisWriter(bnd, out_bad, command="custom:bad_stats", config={"minimum_n_for_test": 6}) as w:
        # Forged underpowered tested row (n_pairs = 3 < 6)
        w.write_table(
            "bad_underpowered_stats",
            pd.DataFrame([{"group": "Vehicle", "contrast": "b_vs_a", "n_pairs": 3, "test_status": "tested", "p_value": 0.04, "fdr_q_value": 0.04}]),
        )
        # Forbidden entity column `channel_i` in inferential table
        w.write_table(
            "bad_pseudorep_stats",
            pd.DataFrame([{"channel_i": "WB01", "p_value": 0.01}]),
        )
        # Multi-label animal table missing one (animal, label) cell WITHOUT expected_analysis_labels declared
        w.write_table(
            "bad_multilabel_grid",
            pd.DataFrame(
                [
                    {"inference_unit_id": "M01", "group": "Vehicle", "analysis_label": "L1", "metric": 1.0},
                    {"inference_unit_id": "M01", "group": "Vehicle", "analysis_label": "L2", "metric": 2.0},
                    {"inference_unit_id": "M02", "group": "Vehicle", "analysis_label": "L1", "metric": 1.5},
                    # M02/L2 intentionally dropped!
                    {"inference_unit_id": "M03", "group": "Vehicle", "analysis_label": "L1", "metric": 1.1},
                    {"inference_unit_id": "M03", "group": "Vehicle", "analysis_label": "L2", "metric": 2.1},
                    {"inference_unit_id": "M04", "group": "Drug", "analysis_label": "L1", "metric": 1.2},
                    {"inference_unit_id": "M04", "group": "Drug", "analysis_label": "L2", "metric": 2.2},
                    {"inference_unit_id": "M05", "group": "Drug", "analysis_label": "L1", "metric": 1.3},
                    {"inference_unit_id": "M05", "group": "Drug", "analysis_label": "L2", "metric": 2.3},
                    {"inference_unit_id": "M06", "group": "Drug", "analysis_label": "L1", "metric": 1.4},
                    {"inference_unit_id": "M06", "group": "Drug", "analysis_label": "L2", "metric": 2.4},
                ]
            ),
        )
    ok_b, iss_b = validate_custom_analysis_dir(out_bad, deriv)
    codes_b = {i["code"] for i in iss_b}
    assert not ok_b
    assert "UNDERPOWERED_TEST_MARKED_TESTED" in codes_b
    assert "PSEUDOREPLICATION_CAUTION" in codes_b
    assert any(i["code"] == "PSEUDOREPLICATION_CAUTION" and i.get("severity") == "warning" for i in iss_b)
    assert "INCOMPLETE_ANIMAL_LABEL_GRID" in codes_b

    # 4. Clean sub-animal exploratory analysis via SubjectInferenceEngine + CustomAnalysisWriter.save_figure
    #    MUST pass exit validator (`ok_sub is True`) with non-blocking `PSEUDOREPLICATION_CAUTION` warning!
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from ephysflow.downstream import SubjectInferenceEngine

    unit_rows_sub = []
    for rid in bnd.recording_ids:
        cur_u = bnd.curated_units(rid)
        for u_i, uk in enumerate(cur_u["unit_key"].astype(str).tolist()):
            unit_rows_sub.append(
                {
                    "recording_id": rid,
                    "unit_key": uk,
                    "phase": "stim",
                    "delta_hz": float(1.0 + 0.1 * u_i) if "Vehicle" in rid else float(4.0 + 0.1 * u_i),
                }
            )
    inf_sub = SubjectInferenceEngine(bnd.recordings, experimental_design=bnd.experimental_design, minimum_n_for_test=6)
    sub_tbl = inf_sub.aggregate_to_inference_units(pd.DataFrame(unit_rows_sub), label_column="phase", level="entity")
    sub_stats = inf_sub.compare_groups(sub_tbl, value_column="delta_hz")
    assert bool(sub_stats["pseudoreplication_caution"].all())

    out_sub = tmp_path / "custom_sub_animal_ok"
    fig_s, ax_s = plt.subplots(figsize=(3.5, 2.5))
    ax_s.plot([0, 1], [1, 4])
    with CustomAnalysisWriter(bnd, out_sub, command="custom:sub_animal_demo", config={"minimum_n_for_test": 6}) as w:
        w.write_table("sub_animal_summary", sub_tbl)
        w.write_table("sub_animal_statistics", sub_stats)
        w.save_figure("sub_animal_plot", fig_s)
    ok_sub, iss_sub = validate_custom_analysis_dir(out_sub, deriv)
    assert ok_sub, f"Sub-animal analysis should pass with warning, got: {iss_sub}"
    assert any(i["code"] == "PSEUDOREPLICATION_CAUTION" and i.get("severity") == "warning" for i in iss_sub)
    assert (out_sub / "figures" / "sub_animal_plot.png").is_file()
    assert (out_sub / "figures" / "sub_animal_plot.svg").is_file()


def test_validator_accepts_mua_fallback_and_verifies_unbiased_animal_lfp_coupling(
    v2_locked_project: tuple[Path, Path], tmp_path: Path
) -> None:
    _, deriv_sua = v2_locked_project
    bnd_sua = load_canonical_bundle(deriv_sua, verify_hashes=True)

    # 1. Zero-SUA cohort using --use-mua-fallback across evoked-psth, repeated-stim, phase-pharmacology
    #    MUST pass validate_custom_analysis_dir with 0 issues!
    sf = 10000.0
    dur_s = 24.0
    n = int(dur_s * sf)
    t = np.arange(n) / sf
    wf_t = np.linspace(-0.4, 0.8, 13)
    wf = (-120.0 * np.exp(-0.5 * (wf_t / 0.14) ** 2) + 38.0 * np.exp(-0.5 * ((wf_t - 0.32) / 0.18) ** 2)).astype(np.float32)

    raw_zero = tmp_path / "raw_zero_sua"
    raw_zero.mkdir()
    for idx, grp in enumerate(("Vehicle", "Drug")):
        rng = np.random.default_rng(1200 + idx)
        sig = rng.normal(0.0, 6.0, size=(n, 2)).astype(np.float32)
        sig[:, 0] += (25.0 * np.cos(2.0 * np.pi * 8.0 * t)).astype(np.float32)
        sig[:, 1] += (20.0 * np.sin(2.0 * np.pi * 8.0 * t)).astype(np.float32)
        for st in np.arange(0.5, dur_s - 0.5, 0.25):
            k = int(round(st * sf))
            sig[k : k + len(wf), 0] += wf
            sig[k : k + len(wf), 1] += wf
        np.save(raw_zero / f"Z0{idx + 1}_{grp}.npy", sig)

    proj_zero = tmp_path / "proj_zero_sua"
    runner = CliRunner()
    assert runner.invoke(app, ["init", "--raw-dir", str(raw_zero), "--out", str(proj_zero), "--fs", "10000"]).exit_code == 0
    sh_p = proj_zero / "experiment_sheet.xlsx"
    sh = read_excel_workbook(sh_p)
    recs = sh["Recordings"]
    recs["group"] = ["Vehicle" if "Vehicle" in str(r) else "Drug" for r in recs["recording_id"]]
    recs["animal_id"] = [str(r).split("_")[0] for r in recs["recording_id"]]
    recs["wb_input_reference"] = "hardware_native"
    recs["lfp_input_reference"] = "hardware_native"
    sh["Recordings"] = recs

    hw = sh["Hardware"].set_index("key")
    hw.loc["experimental_design", "value"] = "independent"
    hw.loc["electrode_type", "value"] = "microwire"
    hw.loc["sorting_mode", "value"] = "per_channel"
    hw.loc["sorter_name", "value"] = "mock_threshold"
    hw.loc["spike_reference", "value"] = "none"
    hw.loc["enable_channel_mua", "value"] = "true"
    sh["Hardware"] = hw.reset_index()

    ev_rows, ep_rows = [], []
    for rid in recs["recording_id"].tolist():
        ev_rows.append({"recording_id": rid, "event_id": f"{rid}_e1", "event_name": "stim", "event_time_s": "6"})
        ev_rows.append({"recording_id": rid, "event_id": f"{rid}_e2", "event_name": "stim", "event_time_s": "16"})
        ep_rows.append({"recording_id": rid, "epoch_id": "ep_base", "phase": "baseline", "start_time": "0", "stop_time": "12"})
        ep_rows.append({"recording_id": rid, "epoch_id": "ep_post", "phase": "treatment", "start_time": "12", "stop_time": "END"})
    sh["Events"] = pd.DataFrame(ev_rows)
    sh["Epochs"] = pd.DataFrame(ep_rows)
    write_excel_workbook(sh_p, sh)

    assert runner.invoke(app, ["precheck", str(proj_zero)]).exit_code == 0
    assert runner.invoke(app, ["upstream", str(proj_zero)]).exit_code == 0
    deriv_zero = proj_zero / "derivatives"
    for rid in recs["recording_id"].tolist():
        lay_z = RecordingLayout(deriv_zero, rid, sorting_mode="per_channel", sorter="mock_threshold")
        tpl_z = pd.read_csv(lay_z.review / "curation_overrides_template.csv", dtype=str, keep_default_na=False)
        tpl_z["decision"] = np.where(tpl_z["auto_tier"] == "empty_cohort", "confirm_empty", "excluded")
        tpl_z["reviewer"] = "DrZeroSUA"
        tpl_z.to_csv(lay_z.review / "curation_overrides.csv", index=False)
    assert runner.invoke(app, ["resume", str(proj_zero)]).exit_code == 0

    for cmd in (
        ["analyze", str(proj_zero), "--recipe", "evoked-psth", "--event-name", "stim",
         "--pre-sec", "2", "--post-sec", "2", "--baseline-start-sec", "-2", "--baseline-stop-sec", "0",
         "--response-start-sec", "0", "--response-stop-sec", "2", "--use-mua-fallback"],
        ["analyze", str(proj_zero), "--recipe", "repeated-stim", "--event-name", "stim",
         "--pre-sec", "2", "--post-sec", "2", "--baseline-start-sec", "-2", "--baseline-stop-sec", "0",
         "--response-start-sec", "0", "--response-stop-sec", "2", "--use-mua-fallback"],
        ["analyze", str(proj_zero), "--recipe", "phase-pharmacology", "--use-mua-fallback"],
    ):
        r_name = cmd[cmd.index("--recipe") + 1]
        res = runner.invoke(app, cmd)
        assert res.exit_code == 0, f"MUA fallback recipe {r_name} failed: {res.output}"
        ok_m, iss_m = validate_custom_analysis_dir(deriv_zero / "recipes" / r_name, deriv_zero)
        assert ok_m, f"MUA fallback recipe {r_name} failed validator: {iss_m}"

    # 2. Tampering MUA fallback valid_duration_s MUST be caught by validator
    bnd_zero = load_canonical_bundle(deriv_zero, verify_hashes=True)
    upr = pd.read_parquet(deriv_zero / "recipes" / "phase-pharmacology" / "unit_phase_rates.parquet").copy()
    upr["valid_duration_s"] = upr["valid_duration_s"] - 2.5
    out_mua_bad = tmp_path / "mua_bad_vd"
    with CustomAnalysisWriter(
        bnd_zero,
        out_mua_bad,
        command="analyze:phase-pharmacology",
        config={"use_mua_fallback": True},
        extra={"mua_fallback_recordings": list(bnd_zero.recording_ids)},
    ) as w:
        w.write_table("unit_phase_rates", upr)
    ok_mb, iss_mb = validate_custom_analysis_dir(out_mua_bad, deriv_zero)
    assert not ok_mb and any("DURATION" in i["code"] or "RATE" in i["code"] for i in iss_mb), iss_mb

    # 3. Claiming MUA fallback on a recording that HAS curated SUA MUST fail with UNWARRANTED_MUA_FALLBACK
    out_unw = tmp_path / "unwarranted_mua"
    with CustomAnalysisWriter(
        bnd_sua,
        out_unw,
        command="custom:unwarranted_mua",
        config={"use_mua_fallback": True},
        extra={"mua_fallback_recordings": [bnd_sua.recording_ids[0]]},
    ) as w:
        w.write_table("dummy", pd.DataFrame([{"recording_id": bnd_sua.recording_ids[0], "val": 1.0}]))
    ok_u, iss_u = validate_custom_analysis_dir(out_unw, deriv_sua)
    assert not ok_u and any(i["code"] == "UNWARRANTED_MUA_FALLBACK" for i in iss_u), iss_u

    # 4. Validator MUST catch tampered unbiased animal LFP coupling metrics (wpli_debiased / ppc / orth_aec)
    out_cpl_ok = tmp_path / "pb3_cpl_ok"
    run_region_lfp_coupling(deriv_sua, out_cpl_ok, event_name="stim")
    ok_c0, iss_c0 = validate_custom_analysis_dir(out_cpl_ok, deriv_sua)
    assert ok_c0, iss_c0

    anim_cpl = pd.read_parquet(out_cpl_ok / "animal_lfp_coupling.parquet").copy()
    assert {"wpli_debiased", "ppc", "orth_amplitude_envelope_correlation"} <= set(anim_cpl.columns)
    anim_cpl_tampered = anim_cpl.copy()
    anim_cpl_tampered["wpli_debiased"] = pd.to_numeric(anim_cpl_tampered["wpli_debiased"], errors="coerce") + 0.5
    out_cpl_bad = tmp_path / "animal_cpl_wpli_tampered"
    with CustomAnalysisWriter(bnd_sua, out_cpl_bad, command="custom:tampered_wpli") as w:
        w.write_table("animal_lfp_coupling", anim_cpl_tampered)
    ok_cb, iss_cb = validate_custom_analysis_dir(out_cpl_bad, deriv_sua)
    assert not ok_cb and any(i["code"] == "LFP_COUPLING_MISMATCH" for i in iss_cb), iss_cb


def test_playbook3_low_nyquist_band_power_fallback_passes_validator(tmp_path: Path) -> None:
    """When LFP sampling rate yields Nyquist < 100 Hz (so 1-100 Hz `band_power_fraction` is all-NaN),
    Playbook 3 (`region_coupling_phase_evoked.py`) must automatically fall back to `covered_band_power_fraction`
    for stats, omnibus, and figures, and pass `validate_custom_analysis_dir` cleanly."""
    raw_dir = tmp_path / "raw_low_nyq"
    raw_dir.mkdir()
    proj_dir = tmp_path / "study_low_nyq"

    sf_wbc = 10000.0
    sf_lfp = 120.0  # Nyquist = 60 Hz < 100 Hz -> band_power_fraction is all-NaN, covered_band_power_fraction is finite
    dur_s = 20.0
    n_wbc = int(dur_s * sf_wbc)
    n_lfp = int(dur_s * sf_lfp)
    t_lfp = np.arange(n_lfp) / sf_lfp
    wf_t = np.linspace(-0.4, 0.8, 13)
    wf = (-120.0 * np.exp(-0.5 * (wf_t / 0.14) ** 2) + 38.0 * np.exp(-0.5 * ((wf_t - 0.32) / 0.18) ** 2)).astype(np.float32)

    lfp_paths: dict[str, Path] = {}
    for idx in range(6):
        grp = "Vehicle" if idx < 3 else "Drug"
        rid = f"L0{idx + 1}_{grp}"
        rng = np.random.default_rng(1200 + idx)
        wbc = rng.normal(0.0, 6.0, size=(n_wbc, 2)).astype(np.float32)
        for st in np.arange(0.5, dur_s - 0.5, 0.3):
            k = int(round(st * sf_wbc))
            wbc[k : k + len(wf), 0] += wf
            wbc[k : k + len(wf), 1] += wf
        np.save(raw_dir / f"{rid}.npy", wbc)

        lfp = rng.normal(0.0, 4.0, size=(n_lfp, 2)).astype(np.float32)
        amp_theta = 30.0 if grp == "Drug" else 14.0
        lfp[:, 0] += (amp_theta * np.cos(2.0 * np.pi * 6.0 * t_lfp)).astype(np.float32)
        lfp[:, 1] += (amp_theta * 0.8 * np.sin(2.0 * np.pi * 6.0 * t_lfp)).astype(np.float32)
        lfp_p = raw_dir / f"{rid}_lfp.npy"
        np.save(lfp_p, lfp)
        lfp_paths[rid] = lfp_p

    runner = CliRunner()
    assert runner.invoke(
        app, ["init", "--raw-dir", str(raw_dir), "--file-glob", "*_Vehicle.npy,*_Drug.npy", "--out", str(proj_dir), "--fs", "10000"]
    ).exit_code == 0
    sheet_p = proj_dir / "experiment_sheet.xlsx"
    sh = read_excel_workbook(sheet_p)
    recs = sh["Recordings"]
    recs["group"] = ["Vehicle" if "Vehicle" in str(r) else "Drug" for r in recs["recording_id"]]
    recs["animal_id"] = [str(r).split("_")[0] for r in recs["recording_id"]]
    recs["wb_input_reference"] = "hardware_native"
    recs["lfp_input_reference"] = "hardware_native"
    recs["lfp_file_path"] = [str(lfp_paths[str(r)]) for r in recs["recording_id"]]
    recs["lfp_file_format"] = "npy"
    recs["lfp_sampling_rate_hz"] = sf_lfp
    sh["Recordings"] = recs

    hw = sh["Hardware"].set_index("key")
    hw.loc["experimental_design", "value"] = "independent"
    hw.loc["electrode_type", "value"] = "microwire"
    hw.loc["sorting_mode", "value"] = "per_channel"
    hw.loc["sorter_name", "value"] = "mock_threshold"
    hw.loc["spike_reference", "value"] = "none"
    sh["Hardware"] = hw.reset_index()

    ev_rows, reg_rows = [], []
    for rid in recs["recording_id"].tolist():
        ev_rows.append({"recording_id": rid, "event_id": f"{rid}_e1", "event_name": "stim", "event_time_s": "8"})
        reg_rows.append({"recording_id": rid, "stream_id": "LFP", "channel_id": "LFP01", "region": "CA1"})
        reg_rows.append({"recording_id": rid, "stream_id": "LFP", "channel_id": "LFP02", "region": "PFC"})
        reg_rows.append({"recording_id": rid, "stream_id": "WBC", "channel_id": "WB01", "region": "CA1"})
        reg_rows.append({"recording_id": rid, "stream_id": "WBC", "channel_id": "WB02", "region": "PFC"})
    sh["Events"] = pd.DataFrame(ev_rows)
    sh["Regions"] = pd.DataFrame(reg_rows)
    write_excel_workbook(sheet_p, sh)

    r_pre = runner.invoke(app, ["precheck", str(proj_dir)])
    assert r_pre.exit_code == 0, r_pre.output
    r_up = runner.invoke(app, ["upstream", str(proj_dir)])
    assert r_up.exit_code == 0, r_up.output
    deriv = proj_dir / "derivatives"
    for rid in recs["recording_id"].tolist():
        lay = RecordingLayout(deriv, rid, sorting_mode="per_channel", sorter="mock_threshold")
        tpl = pd.read_csv(lay.review / "curation_overrides_template.csv", dtype=str, keep_default_na=False)
        tpl["decision"] = np.where(tpl["auto_tier"] == "empty_cohort", "confirm_empty", "retain")
        tpl["reviewer"] = "DrLowNyq"
        tpl.to_csv(lay.review / "curation_overrides.csv", index=False)
    r_res = runner.invoke(app, ["resume", str(proj_dir)])
    assert r_res.exit_code == 0, r_res.output

    out_pb3 = tmp_path / "pb3_low_nyq"
    run_region_lfp_coupling(deriv, out_pb3, event_name="stim")

    anim_bp = pd.read_parquet(out_pb3 / "animal_lfp_region_bands.parquet")
    assert anim_bp["band_power_fraction"].isna().all()
    assert anim_bp["covered_band_power_fraction"].notna().any()

    bp_stats = pd.read_parquet(out_pb3 / "lfp_region_band_statistics.parquet")
    omni = pd.read_parquet(out_pb3 / "group_x_band_omnibus.parquet")
    assert set(bp_stats["endpoint"].astype(str)) == {"band_power_fraction"}
    assert bp_stats["p_value"].isna().all()
    assert set(omni["endpoint"].astype(str)) == {"band_power_fraction"}
    assert set(omni["test_status"].astype(str)) == {"not_estimable"}

    abs_p = out_pb3 / "lfp_region_band_abs_statistics.parquet"
    assert abs_p.is_file()
    bp_abs = pd.read_parquet(abs_p)
    assert set(bp_abs["endpoint"].astype(str)) == {"covered_band_power_fraction"}
    assert bp_abs["mean_Vehicle"].notna().any() and bp_abs["mean_Drug"].notna().any()
    assert (out_pb3 / "figures" / "region_lfp_band_power.png").stat().st_size > 1000

    ok_ln, iss_ln = validate_custom_analysis_dir(out_pb3, deriv)
    assert ok_ln, iss_ln
