"""End-to-end tests for EphysFlow-Agent playbooks, exit-contract validator, and skill parity."""

from __future__ import annotations

from pathlib import Path
import re

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from ephysflow.cli import app
from ephysflow.cli_human.excel_sheet import read_excel_workbook, write_excel_workbook
from ephysflow.core.bundle import bundle_lock_path
from ephysflow.paths import RecordingLayout
from playbooks.phase_sliding_dynamics import run_phase_sliding_dynamics
from playbooks.region_coupling_phase_evoked import run_region_lfp_coupling
from playbooks.repeated_stim_adaptation import run_repeated_stim_adaptation
from scripts.validate_custom_analysis import validate_custom_analysis_dir


@pytest.fixture(scope="module")
def locked_ephys_derivatives(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Create a real SHA-256-locked CanonicalEphysBundle (6 animals, 2 groups) once per module."""
    tmp = tmp_path_factory.mktemp("ephys_agent_study")
    raw_dir = tmp / "raw"
    raw_dir.mkdir()
    proj_dir = tmp / "study"

    sf = 10000.0
    dur_s = 30.0
    n = int(dur_s * sf)
    t = np.arange(n) / sf
    wf = (-110.0 * np.exp(-0.5 * ((np.linspace(-0.4, 0.8, 13)) / 0.14) ** 2) + 35.0 * np.exp(-0.5 * ((np.linspace(-0.4, 0.8, 13) - 0.32) / 0.18) ** 2)).astype(np.float32)

    for idx in range(6):
        grp = "Vehicle" if idx < 3 else "Drug"
        rng = np.random.default_rng(200 + idx)
        sig = rng.normal(0, 8.0, size=(n, 2)).astype(np.float32)
        sig[:, 0] += (25.0 * np.sin(2 * np.pi * 6.0 * t)).astype(np.float32)
        sig[:, 1] += (20.0 * np.sin(2 * np.pi * 6.0 * t)).astype(np.float32)
        for st in np.arange(0.4, dur_s - 0.4, 0.35):
            k = int(st * sf)
            sig[k : k + len(wf), 0] += wf
            sig[k : k + len(wf), 1] += wf * 0.9
        np.save(raw_dir / f"M0{idx + 1}_{grp}.npy", sig)

    runner = CliRunner()
    assert runner.invoke(app, ["init", "--raw-dir", str(raw_dir), "--out", str(proj_dir), "--fs", "10000"]).exit_code == 0
    sheet_path = proj_dir / "experiment_sheet.xlsx"
    sheets = read_excel_workbook(sheet_path)
    recs = sheets["Recordings"]
    recs["group"] = ["Vehicle" if "Vehicle" in str(r) else "Drug" for r in recs["recording_id"]]
    recs["animal_id"] = [str(r).split("_")[0] for r in recs["recording_id"]]
    recs["wb_input_reference"] = "hardware_native"
    recs["lfp_input_reference"] = "hardware_native"
    sheets["Recordings"] = recs

    hw = sheets["Hardware"].set_index("key")
    hw.loc["experimental_design", "value"] = "independent"
    hw.loc["electrode_type", "value"] = "microwire"
    hw.loc["sorting_mode", "value"] = "per_channel"
    hw.loc["sorter_name", "value"] = "mock_threshold"
    hw.loc["spike_reference", "value"] = "none"
    sheets["Hardware"] = hw.reset_index()

    ev_rows, ep_rows, reg_rows = [], [], []
    for idx_r, rid in enumerate(recs["recording_id"].tolist()):
        ev_rows.append({"recording_id": rid, "event_id": f"{rid}_e1", "event_name": "stim", "event_time_s": "8"})
        ev_rows.append({"recording_id": rid, "event_id": f"{rid}_e2", "event_name": "stim", "event_time_s": "18"})
        ep_rows.append({"recording_id": rid, "epoch_id": "ep_base", "phase": "baseline", "start_time": "0", "stop_time": "15"})
        ep_rows.append({"recording_id": rid, "epoch_id": "ep_drug", "phase": "treatment", "start_time": "15", "stop_time": "END"})
        # P1-10: Same channel IDs (WB01, WB02) mapped to alternating IL vs LS across recordings!
        r0 = "IL" if idx_r % 2 == 0 else "LS"
        r1 = "LS" if idx_r % 2 == 0 else "IL"
        reg_rows.append({"recording_id": rid, "stream_id": "WBC", "channel_id": "WB01", "region": r0})
        reg_rows.append({"recording_id": rid, "stream_id": "WBC", "channel_id": "WB02", "region": r1})
    sheets["Events"] = pd.DataFrame(ev_rows)
    sheets["Epochs"] = pd.DataFrame(ep_rows)
    sheets["Regions"] = pd.DataFrame(reg_rows)
    write_excel_workbook(sheet_path, sheets)

    assert runner.invoke(app, ["precheck", str(proj_dir)]).exit_code == 0
    assert runner.invoke(app, ["upstream", str(proj_dir)]).exit_code == 0

    deriv = proj_dir / "derivatives"
    for rid in recs["recording_id"].tolist():
        lay = RecordingLayout(deriv, rid, sorting_mode="per_channel", sorter="mock_threshold")
        tpl = pd.read_csv(lay.review / "curation_overrides_template.csv", dtype=str, keep_default_na=False)
        tpl["decision"] = np.where(tpl["auto_tier"] == "empty_cohort", "confirm_empty", "retain")
        tpl["reviewer"] = "DrReviewer"
        tpl.to_csv(lay.review / "curation_overrides.csv", index=False)

    assert runner.invoke(app, ["resume", str(proj_dir)]).exit_code == 0
    return deriv


def test_all_three_playbooks_pass_exit_validator(locked_ephys_derivatives: Path, tmp_path: Path) -> None:
    out1 = tmp_path / "pb1_adaptation"
    run_repeated_stim_adaptation(
        locked_ephys_derivatives,
        out1,
        event_name="stim",
        pre_s=3.0,
        post_s=3.0,
        baseline_start_s=-3.0,
        baseline_stop_s=0.0,
        response_start_s=0.0,
        response_stop_s=3.0,
    )
    ok1, issues1 = validate_custom_analysis_dir(out1, locked_ephys_derivatives)
    assert ok1, f"Playbook 1 failed exit audit: {issues1}"

    out2 = tmp_path / "pb2_sliding"
    run_phase_sliding_dynamics(
        locked_ephys_derivatives,
        out2,
        window_s=5.0,
        step_s=5.0,
        vehicle_arm="Vehicle",
        treatment_arm="Drug",
    )
    ok2, issues2 = validate_custom_analysis_dir(out2, locked_ephys_derivatives)
    assert ok2, f"Playbook 2 failed exit audit: {issues2}"
    # P2-12: Verify sliding dynamics outputs t50_onset_s, steady_state_rate_hz, plateau_iqr_hz
    kin = pd.read_parquet(out2 / "unit_phase_kinetics.parquet")
    assert {"t50_onset_s", "steady_state_rate_hz", "steady_state_delta_hz", "plateau_iqr_hz"} <= set(kin.columns)
    assert kin["steady_state_rate_hz"].notna().all()
    assert kin["plateau_iqr_hz"].notna().all()
    assert (out2 / "animal_phase_kinetics.parquet").is_file()

    out3 = tmp_path / "pb3_region_lfp"
    run_region_lfp_coupling(locked_ephys_derivatives, out3)
    ok3, issues3 = validate_custom_analysis_dir(out3, locked_ephys_derivatives)
    assert ok3, f"Playbook 3 failed exit audit: {issues3}"

    # P1-10: Verify WB01 alternates IL vs LS across recordings (NEVER collapsed to all LS!)
    bp3 = pd.read_parquet(out3 / "lfp_region_band_channels.parquet")
    ch0_regions = (
        bp3.loc[bp3["channel_id"] == "WB01", ["recording_id", "region"]]
        .drop_duplicates()
        .sort_values("recording_id")
    )
    assert set(ch0_regions["region"].astype(str)) == {"IL", "LS"}
    assert int((ch0_regions["region"] == "IL").sum()) == 3
    assert int((ch0_regions["region"] == "LS").sum()) == 3

    # P2-12: Verify region coupling AND pre-onset phase vs evoked response outputs exist
    cpl3 = pd.read_parquet(out3 / "lfp_region_pair_coupling.parquet")
    assert not cpl3.empty and {"coherence", "plv", "region_pair"} <= set(cpl3.columns)
    assert (out3 / "animal_lfp_coupling.parquet").is_file()
    pe3 = pd.read_parquet(out3 / "unit_phase_evoked_summary.parquet")
    assert not pe3.empty and {"evoked_response_probability", "median_first_spike_latency_ms", "phase_modulation_depth_prob"} <= set(pe3.columns)
    assert (out3 / "animal_phase_evoked_summary.parquet").is_file()


def test_exit_validator_catches_all_scientific_violations(locked_ephys_derivatives: Path, tmp_path: Path) -> None:
    base_out = tmp_path / "pb_for_mutations"
    run_phase_sliding_dynamics(locked_ephys_derivatives, base_out, window_s=5.0, step_s=5.0)
    ok0, _ = validate_custom_analysis_dir(base_out, locked_ephys_derivatives)
    assert ok0

    # 1) Sub-animal inferential table (p_value alongside unit_key): retained (valid=True) with explicit PSEUDOREPLICATION_CAUTION warning
    from ephysflow.core.bundle import load_canonical_bundle
    from ephysflow.downstream.writer import CustomAnalysisWriter

    bnd_mut = load_canonical_bundle(locked_ephys_derivatives, verify_hashes=True)
    real_uk = str(pd.read_parquet(base_out / "unit_sliding_window_rates.parquet")["unit_key"].iloc[0])
    sub_out = tmp_path / "pb_sub_animal_caution"
    sub_pseudo = pd.DataFrame(
        {
            "unit_key": [real_uk],
            "p_value": [0.01],
            "fdr_q_value": [0.02],
            "statistical_unit_level": ["unit"],
            "pseudoreplication_caution": [True],
        }
    )
    with CustomAnalysisWriter(bnd_mut, sub_out, command="custom:sub_animal_caution_test") as w_sub:
        w_sub.write_table("sub_pseudo", sub_pseudo)
    ok, issues = validate_custom_analysis_dir(sub_out, locked_ephys_derivatives)
    assert ok, issues
    assert any(
        i["code"] == "PSEUDOREPLICATION_CAUTION" and i.get("severity") == "warning" for i in issues
    ), issues
    assert not any(i["code"] == "PSEUDOREPLICATION_VIOLATION" for i in issues), issues

    # 2) Incomplete animal x label grid (simulating dropped 0% animal row!)
    ap_pq = base_out / "animal_phase_summary.parquet"
    ap_csv = base_out / "animal_phase_summary.csv"
    orig_ap = pd.read_parquet(ap_pq)
    dropped_one = orig_ap.iloc[1:].copy()
    dropped_one.to_parquet(ap_pq, index=False)
    dropped_one.to_csv(ap_csv, index=False)
    ok, issues = validate_custom_analysis_dir(base_out, locked_ephys_derivatives)
    assert not ok and any(i["code"] == "INCOMPLETE_ANIMAL_LABEL_GRID" for i in issues)
    orig_ap.to_parquet(ap_pq, index=False)
    orig_ap.to_csv(ap_csv, index=False)

    # 3) Silent unit dropped from rate grid
    ur_pq = base_out / "unit_sliding_window_rates.parquet"
    ur_csv = base_out / "unit_sliding_window_rates.csv"
    orig_ur = pd.read_parquet(ur_pq)
    first_uk = str(orig_ur["unit_key"].iloc[0])
    dropped_u = orig_ur.loc[orig_ur["unit_key"] != first_uk].copy()
    dropped_u.to_parquet(ur_pq, index=False)
    dropped_u.to_csv(ur_csv, index=False)
    ok, issues = validate_custom_analysis_dir(base_out, locked_ephys_derivatives)
    assert not ok and any(i["code"] == "SILENT_UNITS_DROPPED" for i in issues)

    # 4) Fake 0.0 Hz rate where valid_duration_s <= 0
    fake_zero = orig_ur.copy()
    fake_zero.loc[0, "valid_duration_s"] = 0.0
    fake_zero.loc[0, "firing_rate_hz"] = 0.0
    fake_zero.to_parquet(ur_pq, index=False)
    fake_zero.to_csv(ur_csv, index=False)
    ok, issues = validate_custom_analysis_dir(base_out, locked_ephys_derivatives)
    assert not ok and any(i["code"] == "FAKE_ZERO_RATE_ON_UNOBSERVED_WINDOW" for i in issues)
    orig_ur.to_parquet(ur_pq, index=False)
    orig_ur.to_csv(ur_csv, index=False)

    # 5) Parquet / CSV mismatch (same shape, tampered value: 2.81 -> 99999.0 in CSV only!)
    tampered_csv = orig_ur.copy()
    tampered_csv.loc[0, "firing_rate_hz"] = 99999.0
    tampered_csv.to_csv(ur_csv, index=False)
    ok, issues = validate_custom_analysis_dir(base_out, locked_ephys_derivatives)
    assert not ok and any(i["code"] == "PARQUET_CSV_MISMATCH" for i in issues)
    orig_ur.to_csv(ur_csv, index=False)

    # 6) P1-11: Bogus valid_duration_s=1000.0 synchronized across BOTH CSV and Parquet!
    bogus_dur = orig_ur.copy()
    bogus_dur.loc[0, "valid_duration_s"] = 1000.0
    bogus_dur.to_parquet(ur_pq, index=False)
    bogus_dur.to_csv(ur_csv, index=False)
    ok, issues = validate_custom_analysis_dir(base_out, locked_ephys_derivatives)
    assert not ok and any(i["code"] == "INVALID_VALID_DURATION_MISMATCH" for i in issues)
    orig_ur.to_parquet(ur_pq, index=False)
    orig_ur.to_csv(ur_csv, index=False)

    # 7) P1-10: Wrong region label in region playbook output MUST trigger REGION_MAPPING_MISMATCH!
    reg_out = tmp_path / "pb3_region_tamper"
    run_region_lfp_coupling(locked_ephys_derivatives, reg_out)
    ok_r0, issues_r0 = validate_custom_analysis_dir(reg_out, locked_ephys_derivatives)
    assert ok_r0, issues_r0
    bp_pq = reg_out / "lfp_region_band_channels.parquet"
    bp_csv = reg_out / "lfp_region_band_channels.csv"
    bp_df = pd.read_parquet(bp_pq)
    bp_df["region"] = "LS"  # Corrupt IL rows into LS across the board
    bp_df.to_parquet(bp_pq, index=False)
    bp_df.to_csv(bp_csv, index=False)
    ok_r1, issues_r1 = validate_custom_analysis_dir(reg_out, locked_ephys_derivatives)
    assert not ok_r1 and any(i["code"] == "REGION_MAPPING_MISMATCH" for i in issues_r1)


def test_skill_markdown_and_reference_links_parity() -> None:
    skill_root = Path(__file__).resolve().parents[1]
    skill_md = (skill_root / "SKILL.md").read_text(encoding="utf-8")
    # SKILL.md stays concise (<120 lines) unlike monolithic 789-line v1 manual
    assert len(skill_md.splitlines()) < 120
    assert (skill_root / "agents" / "openai.yaml").is_file()
    # Every local markdown link in SKILL.md must resolve to an existing file
    for match in re.findall(r"\]\(((?:references|playbooks|scripts)/[^)]+)\)", skill_md):
        assert (skill_root / match).is_file(), f"Broken link in SKILL.md: {match}"


# ===========================================================================
# Round-2 External Audit Regressions (Agent & Exit Validator)
# ===========================================================================
def test_r2_p1_validator_catches_tampered_event_duration_and_synced_bogus_rate(
    locked_ephys_derivatives: Path, tmp_path: Path
) -> None:
    """Exit validator must reject (a) event valid_duration_s=1000s and (b) synced firing_rate_hz=99999Hz."""
    # (a) Event trial table: tamper valid_duration_s -> 1000.0 in BOTH parquet and csv!
    ev_out = tmp_path / "pb1_ev_tamper"
    run_repeated_stim_adaptation(
        locked_ephys_derivatives,
        ev_out,
        event_name="stim",
        pre_s=3.0,
        post_s=3.0,
        baseline_start_s=-3.0,
        baseline_stop_s=0.0,
        response_start_s=0.0,
        response_stop_s=3.0,
    )
    ok0, issues0 = validate_custom_analysis_dir(ev_out, locked_ephys_derivatives)
    assert ok0, issues0

    tr_pq = ev_out / "unit_trial_responses.parquet"
    tr_csv = ev_out / "unit_trial_responses.csv"
    tr_df = pd.read_parquet(tr_pq)
    bad_ev = tr_df.copy()
    bad_ev.loc[0, "valid_duration_s"] = 1000.0
    bad_ev.to_parquet(tr_pq, index=False)
    bad_ev.to_csv(tr_csv, index=False)
    ok_ev, issues_ev = validate_custom_analysis_dir(ev_out, locked_ephys_derivatives)
    assert not ok_ev and any(i["code"] == "INVALID_VALID_DURATION_MISMATCH" for i in issues_ev)

    # Also test stripping start/stop columns while leaving event_id & valid_duration_s=1000.0!
    stripped = bad_ev.drop(columns=[c for c in ("baseline_start_s", "baseline_stop_s", "response_start_s", "response_stop_s") if c in bad_ev.columns])
    stripped.to_parquet(tr_pq, index=False)
    stripped.to_csv(tr_csv, index=False)
    ok_st, issues_st = validate_custom_analysis_dir(ev_out, locked_ephys_derivatives)
    assert not ok_st and any(i["code"] == "INVALID_VALID_DURATION_MISMATCH" for i in issues_st)

    # (b) Sliding window table: keep n_spikes & valid_duration_s, tamper ONLY firing_rate_hz=99999 in BOTH formats!
    sl_out = tmp_path / "pb2_rate_tamper"
    run_phase_sliding_dynamics(locked_ephys_derivatives, sl_out, window_s=5.0, step_s=5.0)
    assert validate_custom_analysis_dir(sl_out, locked_ephys_derivatives)[0]
    ur_pq = sl_out / "unit_sliding_window_rates.parquet"
    ur_csv = sl_out / "unit_sliding_window_rates.csv"
    ur_df = pd.read_parquet(ur_pq)
    bad_rate = ur_df.copy()
    bad_rate.loc[0, "firing_rate_hz"] = 99999.0
    bad_rate.to_parquet(ur_pq, index=False)
    bad_rate.to_csv(ur_csv, index=False)
    ok_rt, issues_rt = validate_custom_analysis_dir(sl_out, locked_ephys_derivatives)
    assert not ok_rt and any(i["code"] == "RATE_ARITHMETIC_MISMATCH" for i in issues_rt)


def test_r2_p1_phase_evoked_excludes_unobservable_zero_exposure_trial(tmp_path: Path) -> None:
    """With 2 events where trial 1's response window is masked (0s exposure) and trial 2 has a spike, prob MUST be 1.0 (not 0.5)."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    proj_dir = tmp_path / "study"

    sf = 10000.0
    dur_s = 30.0
    n = int(dur_s * sf)
    t = np.arange(n) / sf
    wf = (-115.0 * np.exp(-0.5 * ((np.linspace(-0.4, 0.8, 13)) / 0.14) ** 2) + 38.0 * np.exp(-0.5 * ((np.linspace(-0.4, 0.8, 13) - 0.32) / 0.18) ** 2)).astype(np.float32)

    rng = np.random.default_rng(909)
    sig = rng.normal(0, 8.0, size=(n, 2)).astype(np.float32)
    sig[:, 0] += (25.0 * np.sin(2 * np.pi * 6.0 * t)).astype(np.float32)
    sig[:, 1] += (25.0 * np.sin(2 * np.pi * 6.0 * t)).astype(np.float32)
    # Regular baseline spikes + guaranteed spike right after t=20.0s (at 20.05s)
    spike_times = list(np.arange(0.4, dur_s - 0.4, 0.35)) + [20.05]
    for st in spike_times:
        k = int(st * sf)
        if 20 <= k < n - 30:
            sig[k : k + len(wf), 0] += wf
            sig[k : k + len(wf), 1] += wf
    # Inject massive WBC artifact strictly AFTER event 1 onset (t = 10.0..10.6 s) so pre-onset [8.5, 10.0]
    # is clean (finite LFP phase!), while post-onset response window [10.0, 10.2] has 0.0 s exposure!
    i0, i1 = int(10.0 * sf), int(10.6 * sf)
    sig[i0:i1, :] += rng.normal(0.0, 400.0, size=(i1 - i0, 2)).astype(np.float32)
    np.save(raw_dir / "R1.npy", sig)

    runner = CliRunner()
    assert runner.invoke(app, ["init", "--raw-dir", str(raw_dir), "--out", str(proj_dir), "--fs", "10000"]).exit_code == 0
    sheet_path = proj_dir / "experiment_sheet.xlsx"
    sheets = read_excel_workbook(sheet_path)
    recs = sheets["Recordings"]
    recs["group"] = ["Ctrl"]
    recs["animal_id"] = ["M01"]
    recs["wb_input_reference"] = "hardware_native"
    recs["lfp_input_reference"] = "hardware_native"
    sheets["Recordings"] = recs
    hw = sheets["Hardware"].set_index("key")
    hw.loc["experimental_design", "value"] = "independent"
    hw.loc["electrode_type", "value"] = "microwire"
    hw.loc["sorting_mode", "value"] = "per_channel"
    hw.loc["sorter_name", "value"] = "mock_threshold"
    hw.loc["spike_reference", "value"] = "none"
    sheets["Hardware"] = hw.reset_index()
    sheets["Events"] = pd.DataFrame(
        [
            {"recording_id": "R1", "event_id": "e_masked_resp", "event_name": "stim", "event_time_s": "10.0"},
            {"recording_id": "R1", "event_id": "e_clean_resp", "event_name": "stim", "event_time_s": "20.0"},
        ]
    )
    write_excel_workbook(sheet_path, sheets)

    assert runner.invoke(app, ["precheck", str(proj_dir)]).exit_code == 0
    assert runner.invoke(app, ["upstream", str(proj_dir)]).exit_code == 0
    deriv = proj_dir / "derivatives"
    lay = RecordingLayout(deriv, "R1", sorting_mode="per_channel", sorter="mock_threshold")
    tpl = pd.read_csv(lay.review / "curation_overrides_template.csv", dtype=str, keep_default_na=False)
    assert (tpl["auto_tier"] != "empty_cohort").any()
    tpl["decision"] = "retain"
    tpl["reviewer"] = "DrObs"
    tpl.to_csv(lay.review / "curation_overrides.csv", index=False)
    assert runner.invoke(app, ["resume", str(proj_dir)]).exit_code == 0

    out_pe = tmp_path / "out_pe"
    run_region_lfp_coupling(deriv, out_pe, evoked_window_ms=(0.0, 200.0))
    pe = pd.read_parquet(out_pe / "unit_phase_evoked_summary.parquet")
    assert not pe.empty
    # Pre-onset LFP at t=10.0 was clean or masked depending on 0.5s padding; if 2 events had phase,
    # e_masked_resp has 0s response exposure -> n_observable_events == 1 and prob == 1.0 (NEVER 0.5)!
    assert (pe["n_observable_events"] == 1).all(), f"Expected 1 observable event, got {pe[['n_events_with_phase', 'n_observable_events']]}"
    assert np.allclose(pe["evoked_response_probability"].to_numpy(float), 1.0)


def test_r2_p1_separate_lfp_never_inherits_wbc_regions_and_multi_epoch_same_phase(tmp_path: Path) -> None:
    """(a) Independent LFP file with same channel IDs as WBC must stay 'unmapped' if only WBC has regions.
    (b) Splitting one phase into two epochs must NOT duplicate window_id or explode row counts."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    proj_dir = tmp_path / "study"

    sf = 10000.0
    dur_s = 30.0
    n = int(dur_s * sf)
    t = np.arange(n) / sf
    wf = (-110.0 * np.exp(-0.5 * ((np.linspace(-0.4, 0.8, 13)) / 0.14) ** 2) + 35.0 * np.exp(-0.5 * ((np.linspace(-0.4, 0.8, 13) - 0.32) / 0.18) ** 2)).astype(np.float32)

    lfp_paths: dict[str, Path] = {}
    for idx in range(2):
        rng = np.random.default_rng(600 + idx)
        sig = rng.normal(0, 8.0, size=(n, 2)).astype(np.float32)
        for st in np.arange(0.4, dur_s - 0.4, 0.35):
            k = int(st * sf)
            sig[k : k + len(wf), 0] += wf
            sig[k : k + len(wf), 1] += wf
        rid = f"S0{idx + 1}"
        np.save(raw_dir / f"{rid}.npy", sig)
        lfp_t = np.arange(int(dur_s * 1000.0)) / 1000.0
        lfp_arr = np.column_stack(
            [
                (25.0 * np.sin(2 * np.pi * 6.0 * lfp_t) + rng.normal(0, 4.0, lfp_t.size)).astype(np.float32),
                (20.0 * np.sin(2 * np.pi * 6.0 * lfp_t) + rng.normal(0, 4.0, lfp_t.size)).astype(np.float32),
            ]
        )
        lp = tmp_path / f"{rid}_lfp.npy"
        np.save(lp, lfp_arr)
        lfp_paths[rid] = lp

    runner = CliRunner()
    assert runner.invoke(app, ["init", "--raw-dir", str(raw_dir), "--out", str(proj_dir), "--fs", "10000"]).exit_code == 0
    sheet_path = proj_dir / "experiment_sheet.xlsx"
    sheets = read_excel_workbook(sheet_path)
    recs = sheets["Recordings"]
    recs["group"] = ["Ctrl", "Drug"]
    recs["animal_id"] = ["M1", "M2"]
    recs["wb_input_reference"] = "hardware_native"
    recs["lfp_input_reference"] = "hardware_native"
    # Give BOTH WBC and independent LFP identical channel IDs (CH01, CH02)!
    recs["wbc_channel_ids"] = "CH01,CH02"
    recs["lfp_file_path"] = [str(lfp_paths[str(r)]) for r in recs["recording_id"]]
    recs["lfp_sampling_rate_hz"] = "1000"
    recs["lfp_channel_ids"] = "CH01,CH02"
    sheets["Recordings"] = recs

    hw = sheets["Hardware"].set_index("key")
    hw.loc["experimental_design", "value"] = "independent"
    hw.loc["electrode_type", "value"] = "microwire"
    hw.loc["sorting_mode", "value"] = "per_channel"
    hw.loc["sorter_name", "value"] = "mock_threshold"
    hw.loc["spike_reference", "value"] = "none"
    sheets["Hardware"] = hw.reset_index()

    # Register regions ONLY for stream_id='WBC' (NOT for independent LFP!)
    reg_rows = []
    ep_rows = []
    for rid in recs["recording_id"].tolist():
        reg_rows.append({"recording_id": rid, "stream_id": "WBC", "channel_id": "CH01", "region": "IL"})
        reg_rows.append({"recording_id": rid, "stream_id": "WBC", "channel_id": "CH02", "region": "LS"})
        # Split 'treatment' phase into TWO separate epochs (ep_t1, ep_t2)!
        ep_rows.append({"recording_id": rid, "epoch_id": "ep_base", "phase": "baseline", "start_time": "0", "stop_time": "10"})
        ep_rows.append({"recording_id": rid, "epoch_id": "ep_t1", "phase": "treatment", "start_time": "10", "stop_time": "20"})
        ep_rows.append({"recording_id": rid, "epoch_id": "ep_t2", "phase": "treatment", "start_time": "20", "stop_time": "30"})
    sheets["Regions"] = pd.DataFrame(reg_rows)
    sheets["Epochs"] = pd.DataFrame(ep_rows)
    write_excel_workbook(sheet_path, sheets)

    assert runner.invoke(app, ["precheck", str(proj_dir)]).exit_code == 0
    assert runner.invoke(app, ["upstream", str(proj_dir)]).exit_code == 0
    deriv = proj_dir / "derivatives"
    for rid in recs["recording_id"].tolist():
        lay = RecordingLayout(deriv, rid, sorting_mode="per_channel", sorter="mock_threshold")
        tpl = pd.read_csv(lay.review / "curation_overrides_template.csv", dtype=str, keep_default_na=False)
        tpl["decision"] = np.where(tpl["auto_tier"] == "empty_cohort", "confirm_empty", "retain")
        tpl["reviewer"] = "DrSep"
        tpl.to_csv(lay.review / "curation_overrides.csv", index=False)
    assert runner.invoke(app, ["resume", str(proj_dir)]).exit_code == 0

    # (a) Separate LFP channels MUST stay 'unmapped' (NEVER inherit IL/LS from WBC!)
    out_reg = tmp_path / "out_sep_lfp"
    run_region_lfp_coupling(deriv, out_reg)
    ok_r, issues_r = validate_custom_analysis_dir(out_reg, deriv)
    assert ok_r, issues_r
    bp = pd.read_parquet(out_reg / "lfp_region_band_channels.parquet")
    assert set(bp["region"].astype(str)) == {"unmapped"}, f"Independent LFP inherited WBC regions: {bp['region'].unique()}"

    # Tampering independent LFP region to 'IL' MUST trigger REGION_MAPPING_MISMATCH!
    bp["region"] = "IL"
    bp.to_parquet(out_reg / "lfp_region_band_channels.parquet", index=False)
    bp.to_csv(out_reg / "lfp_region_band_channels.csv", index=False)
    ok_bad, issues_bad = validate_custom_analysis_dir(out_reg, deriv)
    assert not ok_bad and any(i["code"] == "REGION_MAPPING_MISMATCH" for i in issues_bad)

    # (b) Multi-epoch same-phase sliding dynamics -> 6 unique windows per unit (NOT 8 duplicated rows!)
    out_sl = tmp_path / "out_multi_ep"
    run_phase_sliding_dynamics(deriv, out_sl, window_s=5.0, step_s=5.0)
    ok_sl, issues_sl = validate_custom_analysis_dir(out_sl, deriv)
    assert ok_sl, issues_sl
    ur = pd.read_parquet(out_sl / "unit_sliding_window_rates.parquet")
    for (_, uk), grp in ur.groupby(["recording_id", "unit_key"]):
        assert len(grp) == 6, f"Unit {uk} expected 6 sliding windows across 30s/5s, got {len(grp)}"
        assert not grp["window_id"].duplicated().any()


# ===========================================================================
# Round-3 External Audit Regressions (Agent Output Hygiene, Event Types & Validator)
# ===========================================================================
def test_r3_p1_reusing_output_dir_after_clearing_events_purges_stale_tables_and_validator_blocks_leftovers(
    tmp_path: Path,
) -> None:
    """Re-running region playbook into the same output_dir after clearing events MUST purge old phase_evoked tables."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    proj_dir = tmp_path / "study"

    sf = 10000.0
    dur_s = 25.0
    n = int(dur_s * sf)
    t = np.arange(n) / sf
    wf = (-115.0 * np.exp(-0.5 * ((np.linspace(-0.4, 0.8, 13)) / 0.14) ** 2) + 38.0 * np.exp(-0.5 * ((np.linspace(-0.4, 0.8, 13) - 0.32) / 0.18) ** 2)).astype(np.float32)

    for idx in range(2):
        rng = np.random.default_rng(810 + idx)
        sig = rng.normal(0, 8.0, size=(n, 2)).astype(np.float32)
        sig[:, 0] += (25.0 * np.sin(2 * np.pi * 6.0 * t)).astype(np.float32)
        sig[:, 1] += (20.0 * np.sin(2 * np.pi * 6.0 * t)).astype(np.float32)
        for st in np.arange(0.4, dur_s - 0.4, 0.32):
            k = int(st * sf)
            sig[k : k + len(wf), 0] += wf
            sig[k : k + len(wf), 1] += wf
        np.save(raw_dir / f"M0{idx + 1}.npy", sig)

    runner = CliRunner()
    assert runner.invoke(app, ["init", "--raw-dir", str(raw_dir), "--out", str(proj_dir), "--fs", "10000"]).exit_code == 0
    sheet_path = proj_dir / "experiment_sheet.xlsx"
    sheets = read_excel_workbook(sheet_path)
    recs = sheets["Recordings"]
    recs["group"] = ["Ctrl", "Drug"]
    recs["animal_id"] = ["M01", "M02"]
    recs["wb_input_reference"] = "hardware_native"
    recs["lfp_input_reference"] = "hardware_native"
    sheets["Recordings"] = recs
    hw = sheets["Hardware"].set_index("key")
    hw.loc["experimental_design", "value"] = "independent"
    hw.loc["electrode_type", "value"] = "microwire"
    hw.loc["sorting_mode", "value"] = "per_channel"
    hw.loc["sorter_name", "value"] = "mock_threshold"
    hw.loc["spike_reference", "value"] = "none"
    sheets["Hardware"] = hw.reset_index()
    sheets["Events"] = pd.DataFrame(
        [{"recording_id": r, "event_id": f"{r}_e1", "event_name": "stim", "event_time_s": "10.0"} for r in recs["recording_id"]]
    )
    write_excel_workbook(sheet_path, sheets)

    assert runner.invoke(app, ["precheck", str(proj_dir)]).exit_code == 0
    assert runner.invoke(app, ["upstream", str(proj_dir)]).exit_code == 0
    deriv = proj_dir / "derivatives"
    for rid in recs["recording_id"].tolist():
        lay = RecordingLayout(deriv, rid, sorting_mode="per_channel", sorter="mock_threshold")
        tpl = pd.read_csv(lay.review / "curation_overrides_template.csv", dtype=str, keep_default_na=False)
        tpl["decision"] = "retain"
        tpl["reviewer"] = "DrReuse"
        tpl.to_csv(lay.review / "curation_overrides.csv", index=False)
    assert runner.invoke(app, ["resume", str(proj_dir)]).exit_code == 0

    shared_out = tmp_path / "shared_region_out"
    res1 = run_region_lfp_coupling(deriv, shared_out)
    assert res1["has_phase_evoked"] is True
    assert (shared_out / "unit_phase_evoked_summary.parquet").is_file()
    stale_pe_pq = (shared_out / "unit_phase_evoked_summary.parquet").read_bytes()
    stale_pe_csv = (shared_out / "unit_phase_evoked_summary.csv").read_bytes()
    assert validate_custom_analysis_dir(shared_out, deriv)[0]

    # Now clear Events in Excel, re-run precheck -> resume, and REUSE shared_out!
    sheets["Events"] = pd.DataFrame(columns=["recording_id", "event_id", "event_name", "event_time_s"])
    write_excel_workbook(sheet_path, sheets)
    assert runner.invoke(app, ["precheck", str(proj_dir)]).exit_code == 0
    assert runner.invoke(app, ["resume", str(proj_dir)]).exit_code == 0

    res2 = run_region_lfp_coupling(deriv, shared_out)
    assert res2["has_phase_evoked"] is False
    assert not (shared_out / "unit_phase_evoked_summary.parquet").exists()
    assert not (shared_out / "unit_phase_evoked_summary.csv").exists()
    ok2, issues2 = validate_custom_analysis_dir(shared_out, deriv)
    assert ok2, issues2

    # Adversarial check: plant old phase_evoked tables back into shared_out -> validator MUST reject!
    (shared_out / "unit_phase_evoked_summary.parquet").write_bytes(stale_pe_pq)
    (shared_out / "unit_phase_evoked_summary.csv").write_bytes(stale_pe_csv)
    ok_bad, issues_bad = validate_custom_analysis_dir(shared_out, deriv)
    assert not ok_bad
    codes = {i["code"] for i in issues_bad}
    assert codes & {"UNDECLARED_STALE_OUTPUT_FILE", "MANIFEST_FLAG_FILE_MISMATCH", "STALE_EVENT_OUTPUT_WITH_NO_EVENTS"}


def test_r3_p1_phase_evoked_never_merges_stim_and_non_stim_marker(tmp_path: Path) -> None:
    """Registering 1 'stim' (with evoked spike) and 1 'session_marker' (0 spikes) MUST NOT report 2 trials / prob 0.5!"""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    proj_dir = tmp_path / "study"

    sf = 10000.0
    dur_s = 30.0
    n = int(dur_s * sf)
    t = np.arange(n) / sf
    wf = (-115.0 * np.exp(-0.5 * ((np.linspace(-0.4, 0.8, 13)) / 0.14) ** 2) + 38.0 * np.exp(-0.5 * ((np.linspace(-0.4, 0.8, 13) - 0.32) / 0.18) ** 2)).astype(np.float32)

    rng = np.random.default_rng(915)
    sig = rng.normal(0, 7.0, size=(n, 2)).astype(np.float32)
    sig[:, 0] += (25.0 * np.sin(2 * np.pi * 6.0 * t)).astype(np.float32)
    sig[:, 1] += (25.0 * np.sin(2 * np.pi * 6.0 * t)).astype(np.float32)
    # Spikes before 17.5s and after 18.8s (so [18.0, 18.2]s around session_marker has 0 spikes!),
    # while [8.0, 8.2]s around stim has a guaranteed spike at 8.05s!
    spike_times = [s for s in np.arange(0.4, dur_s - 0.4, 0.35) if not (17.5 <= s <= 18.8)] + [8.05]
    for st in spike_times:
        k = int(st * sf)
        if 20 <= k < n - 30:
            sig[k : k + len(wf), 0] += wf
            sig[k : k + len(wf), 1] += wf
    np.save(raw_dir / "R1.npy", sig)

    runner = CliRunner()
    assert runner.invoke(app, ["init", "--raw-dir", str(raw_dir), "--out", str(proj_dir), "--fs", "10000"]).exit_code == 0
    sheet_path = proj_dir / "experiment_sheet.xlsx"
    sheets = read_excel_workbook(sheet_path)
    recs = sheets["Recordings"]
    recs["group"] = ["Ctrl"]
    recs["animal_id"] = ["M01"]
    recs["wb_input_reference"] = "hardware_native"
    recs["lfp_input_reference"] = "hardware_native"
    sheets["Recordings"] = recs
    hw = sheets["Hardware"].set_index("key")
    hw.loc["experimental_design", "value"] = "independent"
    hw.loc["electrode_type", "value"] = "microwire"
    hw.loc["sorting_mode", "value"] = "per_channel"
    hw.loc["sorter_name", "value"] = "mock_threshold"
    hw.loc["spike_reference", "value"] = "none"
    sheets["Hardware"] = hw.reset_index()
    sheets["Events"] = pd.DataFrame(
        [
            {"recording_id": "R1", "event_id": "ev_stim", "event_name": "stim", "event_time_s": "8.0"},
            {"recording_id": "R1", "event_id": "ev_mark", "event_name": "session_marker", "event_time_s": "18.0"},
        ]
    )
    write_excel_workbook(sheet_path, sheets)

    assert runner.invoke(app, ["precheck", str(proj_dir)]).exit_code == 0
    assert runner.invoke(app, ["upstream", str(proj_dir)]).exit_code == 0
    deriv = proj_dir / "derivatives"
    lay = RecordingLayout(deriv, "R1", sorting_mode="per_channel", sorter="mock_threshold")
    tpl = pd.read_csv(lay.review / "curation_overrides_template.csv", dtype=str, keep_default_na=False)
    tpl["decision"] = "retain"
    tpl["reviewer"] = "DrEvType"
    tpl.to_csv(lay.review / "curation_overrides.csv", index=False)
    assert runner.invoke(app, ["resume", str(proj_dir)]).exit_code == 0

    # 1) Explicit event_name='stim' -> 1 trial per unit, probability == 1.0!
    out_stim = tmp_path / "out_stim_only"
    run_region_lfp_coupling(deriv, out_stim, event_name="stim", evoked_window_ms=(0.0, 200.0))
    assert validate_custom_analysis_dir(out_stim, deriv)[0]
    pe_stim = pd.read_parquet(out_stim / "unit_phase_evoked_summary.parquet")
    assert set(pe_stim["event_name"].astype(str)) == {"stim"}
    assert (pe_stim["n_observable_events"] == 1).all()
    assert np.allclose(pe_stim["evoked_response_probability"].to_numpy(float), 1.0)

    # 2) Omitted event_name -> stratified by event_name (NEVER pooled into 2 trials / 0.5 prob!)
    out_all = tmp_path / "out_stratified"
    run_region_lfp_coupling(deriv, out_all, evoked_window_ms=(0.0, 200.0))
    assert validate_custom_analysis_dir(out_all, deriv)[0]
    pe_all = pd.read_parquet(out_all / "unit_phase_evoked_summary.parquet")
    assert set(pe_all["event_name"].astype(str)) == {"stim", "session_marker"}
    assert (pe_all["n_observable_events"] == 1).all()
    assert np.allclose(pe_all.loc[pe_all["event_name"] == "stim", "evoked_response_probability"].to_numpy(float), 1.0)
    assert np.allclose(pe_all.loc[pe_all["event_name"] == "session_marker", "evoked_response_probability"].to_numpy(float), 0.0)


def test_r3_p1_validator_catches_tampered_delta_rate_hz_and_dropped_second_trial(
    locked_ephys_derivatives: Path, tmp_path: Path
) -> None:
    """Exit validator must reject (a) synced delta_rate_hz=99999Hz and (b) dropping trial 2 across all units."""
    out_ad = tmp_path / "pb1_r3_mutations"
    run_repeated_stim_adaptation(
        locked_ephys_derivatives,
        out_ad,
        event_name="stim",
        pre_s=3.0,
        post_s=3.0,
        baseline_start_s=-3.0,
        baseline_stop_s=0.0,
        response_start_s=0.0,
        response_stop_s=3.0,
    )
    assert validate_custom_analysis_dir(out_ad, locked_ephys_derivatives)[0]

    tr_pq = out_ad / "unit_trial_responses.parquet"
    tr_csv = out_ad / "unit_trial_responses.csv"
    orig_tr = pd.read_parquet(tr_pq)

    # (a) Tamper ONLY delta_rate_hz -> 99999.0 in BOTH parquet and csv (keeping baseline & response rates intact!)
    bad_delta = orig_tr.copy()
    bad_delta["delta_rate_hz"] = 99999.0
    bad_delta.to_parquet(tr_pq, index=False)
    bad_delta.to_csv(tr_csv, index=False)
    ok_d, issues_d = validate_custom_analysis_dir(out_ad, locked_ephys_derivatives)
    assert not ok_d and any(i["code"] == "RATE_ARITHMETIC_MISMATCH" for i in issues_d)

    # (b) Delete trial 2 across ALL units (24 -> 12 rows) in BOTH parquet and csv!
    dropped_t2 = orig_tr.loc[orig_tr["trial_index"] == 0].copy()
    assert 0 < len(dropped_t2) < len(orig_tr)
    dropped_t2.to_parquet(tr_pq, index=False)
    dropped_t2.to_csv(tr_csv, index=False)
    ok_t, issues_t = validate_custom_analysis_dir(out_ad, locked_ephys_derivatives)
    assert not ok_t and any(i["code"] == "MISSING_PROTOCOL_EVENTS" for i in issues_t)


# ===========================================================================
# Round-4 External Audit Regressions (Safe Staging, Fingerprints/Event Swap, Epoch Order & 0-SUA)
# ===========================================================================
def test_r4_p1_failed_playbook_rerun_preserves_user_files_and_existing_results(
    locked_ephys_derivatives: Path, tmp_path: Path
) -> None:
    """A failed playbook re-run MUST NOT delete manual_notes.csv, delete old run_manifest.json, or leak partial tables."""
    out_dir = tmp_path / "safe_region_out"
    run_region_lfp_coupling(locked_ephys_derivatives, out_dir, event_name="stim")
    assert validate_custom_analysis_dir(out_dir, locked_ephys_derivatives)[0]

    notes_p = out_dir / "manual_notes.csv"
    notes_content = "note_id,author,comment\n1,PI,Important experimental note\n"
    notes_p.write_text(notes_content, encoding="utf-8")
    old_manifest_bytes = (out_dir / "run_manifest.json").read_bytes()
    before_files = sorted(p.name for p in out_dir.iterdir() if p.is_file())

    # Re-run with misspelled event_name -> raises ValueError AND leaves out_dir 100% intact!
    with pytest.raises(ValueError, match="not found"):
        run_region_lfp_coupling(locked_ephys_derivatives, out_dir, event_name="stim_typo_nonexistent")

    assert notes_p.is_file() and notes_p.read_text(encoding="utf-8") == notes_content
    assert (out_dir / "run_manifest.json").is_file()
    assert (out_dir / "run_manifest.json").read_bytes() == old_manifest_bytes
    after_files = sorted(p.name for p in out_dir.iterdir() if p.is_file())
    assert after_files == before_files, f"Failed run leaked or deleted files: {before_files} vs {after_files}"

    # Successful re-run ALSO preserves manual_notes.csv!
    run_region_lfp_coupling(locked_ephys_derivatives, out_dir, event_name="stim")
    assert notes_p.is_file() and notes_p.read_text(encoding="utf-8") == notes_content


def test_r4_p1_validator_catches_tampered_stats_pq_and_swapped_event_ids_even_when_rehashed(
    locked_ephys_derivatives: Path, tmp_path: Path
) -> None:
    """Validator must catch (a) tampered p/q=1e-12 in stats table and (b) swapped event_ids even with updated hashes."""
    import json
    from ephysflow.provenance import full_sha256

    out_ad = tmp_path / "pb1_r4_audit"
    run_repeated_stim_adaptation(
        locked_ephys_derivatives,
        out_ad,
        event_name="stim",
        pre_s=3.0,
        post_s=3.0,
        baseline_start_s=-3.0,
        baseline_stop_s=0.0,
        response_start_s=0.0,
        response_stop_s=3.0,
    )
    assert validate_custom_analysis_dir(out_ad, locked_ephys_derivatives)[0]

    # (a) Tamper adaptation_slope_statistics.{parquet,csv} p_value & fdr_q_value -> 1e-12 in BOTH formats!
    st_pq = out_ad / "adaptation_slope_statistics.parquet"
    st_csv = out_ad / "adaptation_slope_statistics.csv"
    orig_st = pd.read_parquet(st_pq)
    bad_st = orig_st.copy()
    bad_st["p_value"] = 1e-12
    bad_st["fdr_q_value"] = 1e-12
    bad_st.to_parquet(st_pq, index=False)
    bad_st.to_csv(st_csv, index=False)
    ok_st, issues_st = validate_custom_analysis_dir(out_ad, locked_ephys_derivatives)
    assert not ok_st and any(i["code"] == "OUTPUT_FINGERPRINT_MISMATCH" for i in issues_st)
    # Restore stats table
    orig_st.to_parquet(st_pq, index=False)
    orig_st.to_csv(st_csv, index=False)
    assert validate_custom_analysis_dir(out_ad, locked_ephys_derivatives)[0]

    # (b) Swap event_id (e1 <-> e2) within each recording on unit_trial_responses AND recompute output_fingerprints!
    tr_pq = out_ad / "unit_trial_responses.parquet"
    tr_csv = out_ad / "unit_trial_responses.csv"
    orig_tr = pd.read_parquet(tr_pq)
    swapped = orig_tr.copy()
    for rid, grp in swapped.groupby("recording_id"):
        uniq_eids = list(dict.fromkeys(grp["event_id"].astype(str).tolist()))
        assert len(uniq_eids) == 2
        swap_map = {uniq_eids[0]: uniq_eids[1], uniq_eids[1]: uniq_eids[0]}
        mask_r = swapped["recording_id"] == rid
        swapped.loc[mask_r, "event_id"] = swapped.loc[mask_r, "event_id"].astype(str).map(swap_map)
    swapped.to_parquet(tr_pq, index=False)
    swapped.to_csv(tr_csv, index=False)

    # Regenerate matching output_fingerprints in run_manifest.json!
    mf_p = out_ad / "run_manifest.json"
    mf = json.loads(mf_p.read_text(encoding="utf-8"))
    mf["extra"]["output_fingerprints"]["unit_trial_responses.parquet"] = full_sha256(tr_pq)
    mf["extra"]["output_fingerprints"]["unit_trial_responses.csv"] = full_sha256(tr_csv)
    mf_p.write_text(json.dumps(mf, indent=2), encoding="utf-8")

    ok_sw, issues_sw = validate_custom_analysis_dir(out_ad, locked_ephys_derivatives)
    assert not ok_sw, "Validator MUST reject swapped event_ids even when output_fingerprints were regenerated!"
    assert any(i["code"] == "EVENT_ATTRIBUTION_MISMATCH" for i in issues_sw), issues_sw


def test_r4_p1_p2_reversed_epochs_order_and_zero_sua_recordings_in_sliding_dynamics(tmp_path: Path) -> None:
    """(a) Reversing Epochs row order MUST NOT swap baseline/treatment t50 or DiD.
    (b) Both mixed (1 empty + 1 active) and all-empty (0 SUA) cohorts MUST succeed cleanly."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    proj_dir = tmp_path / "study"

    sf = 10000.0
    dur_s = 30.0
    n = int(dur_s * sf)
    t = np.arange(n) / sf
    wf = (-115.0 * np.exp(-0.5 * ((np.linspace(-0.4, 0.8, 13)) / 0.14) ** 2) + 38.0 * np.exp(-0.5 * ((np.linspace(-0.4, 0.8, 13) - 0.32) / 0.18) ** 2)).astype(np.float32)

    # Rec 0 (Vehicle): pure low-amplitude noise -> 0 SUA units (confirm_empty)!
    rng0 = np.random.default_rng(701)
    sig_empty = (rng0.normal(0, 6.0, size=(n, 2)) + 15.0 * np.sin(2 * np.pi * 6.0 * t)[:, None]).astype(np.float32)
    np.save(raw_dir / "M01_Vehicle.npy", sig_empty)

    # Rec 1 (Drug): active unit ramping up in treatment (15..30s) so t50_onset_s is well-defined!
    rng1 = np.random.default_rng(702)
    sig_active = (rng1.normal(0, 6.0, size=(n, 2)) + 15.0 * np.sin(2 * np.pi * 6.0 * t)[:, None]).astype(np.float32)
    spike_times = list(np.arange(0.5, 14.8, 0.50)) + list(np.arange(15.2, 22.4, 0.25)) + list(np.arange(22.6, 29.8, 0.12))
    for st in spike_times:
        k = int(st * sf)
        sig_active[k : k + len(wf), 0] += wf
        sig_active[k : k + len(wf), 1] += wf
    np.save(raw_dir / "M02_Drug.npy", sig_active)

    runner = CliRunner()
    assert runner.invoke(app, ["init", "--raw-dir", str(raw_dir), "--out", str(proj_dir), "--fs", "10000"]).exit_code == 0
    sheet_path = proj_dir / "experiment_sheet.xlsx"
    sheets = read_excel_workbook(sheet_path)
    recs = sheets["Recordings"]
    recs["group"] = ["Vehicle" if "Vehicle" in str(r) else "Drug" for r in recs["recording_id"]]
    recs["animal_id"] = ["M01", "M02"]
    recs["wb_input_reference"] = "hardware_native"
    recs["lfp_input_reference"] = "hardware_native"
    sheets["Recordings"] = recs
    hw = sheets["Hardware"].set_index("key")
    hw.loc["experimental_design", "value"] = "independent"
    hw.loc["electrode_type", "value"] = "microwire"
    hw.loc["sorting_mode", "value"] = "per_channel"
    hw.loc["sorter_name", "value"] = "mock_threshold"
    hw.loc["spike_reference", "value"] = "none"
    sheets["Hardware"] = hw.reset_index()

    # Put REVERSED row order in Epochs: treatment (15..30) BEFORE baseline (0..15)!
    ep_rev = []
    for rid in recs["recording_id"].tolist():
        ep_rev.append({"recording_id": rid, "epoch_id": "ep_trt", "phase": "treatment", "start_time": "15", "stop_time": "30"})
        ep_rev.append({"recording_id": rid, "epoch_id": "ep_bas", "phase": "baseline", "start_time": "0", "stop_time": "15"})
    sheets["Epochs"] = pd.DataFrame(ep_rev)
    write_excel_workbook(sheet_path, sheets)

    assert runner.invoke(app, ["precheck", str(proj_dir)]).exit_code == 0
    assert runner.invoke(app, ["upstream", str(proj_dir)]).exit_code == 0
    deriv = proj_dir / "derivatives"
    for rid in recs["recording_id"].tolist():
        lay = RecordingLayout(deriv, rid, sorting_mode="per_channel", sorter="mock_threshold")
        tpl = pd.read_csv(lay.review / "curation_overrides_template.csv", dtype=str, keep_default_na=False)
        tpl["decision"] = np.where(tpl["auto_tier"] == "empty_cohort", "confirm_empty", "retain")
        tpl["reviewer"] = "DrMixed"
        tpl.to_csv(lay.review / "curation_overrides.csv", index=False)
    assert runner.invoke(app, ["resume", str(proj_dir)]).exit_code == 0

    # Mixed cohort (M01_Vehicle has 0 SUA, M02_Drug has 2 SUA) + reversed Epochs row order!
    out_mixed = tmp_path / "out_mixed_rev"
    res_m = run_phase_sliding_dynamics(deriv, out_mixed, window_s=5.0, step_s=5.0)
    assert res_m["phases"] == ["baseline", "treatment"]
    assert res_m["zero_sua_recordings"] == ["M01_Vehicle"]
    ok_m, issues_m = validate_custom_analysis_dir(out_mixed, deriv)
    assert ok_m, f"Mixed 0-SUA cohort failed validator: {issues_m}"
    kin_m = pd.read_parquet(out_mixed / "unit_phase_kinetics.parquet")
    assert kin_m["t50_onset_s"].notna().all() and (kin_m["steady_state_delta_hz"] > 0).all()

    # Explicit inverted phases MUST raise ValueError!
    with pytest.raises(ValueError, match="Chronological phase order violation"):
        run_phase_sliding_dynamics(
            deriv, tmp_path / "out_inv", window_s=5.0, step_s=5.0,
            baseline_phase="treatment", treatment_phase="baseline",
        )

    # All-empty cohort (exclude all units in M02_Drug too -> 0 curated SUA across entire cohort!)
    lay_m2 = RecordingLayout(deriv, "M02_Drug", sorting_mode="per_channel", sorter="mock_threshold")
    tpl_m2 = pd.read_csv(lay_m2.review / "curation_overrides_template.csv", dtype=str, keep_default_na=False)
    tpl_m2["decision"] = np.where(tpl_m2["auto_tier"] == "empty_cohort", "confirm_empty", "excluded")
    tpl_m2["reviewer"] = "DrAllEmpty"
    tpl_m2.to_csv(lay_m2.review / "curation_overrides.csv", index=False)
    assert runner.invoke(app, ["resume", str(proj_dir)]).exit_code == 0

    out_empty = tmp_path / "out_all_empty"
    res_e = run_phase_sliding_dynamics(deriv, out_empty, window_s=5.0, step_s=5.0)
    assert set(res_e["zero_sua_recordings"]) == {"M01_Vehicle", "M02_Drug"}
    ok_e, issues_e = validate_custom_analysis_dir(out_empty, deriv)
    assert ok_e, f"All-empty 0-SUA cohort failed validator: {issues_e}"


# ===========================================================================
# Round-5 External Audit Regressions (Atomic Rollback, Heterogeneous Trials & Manual Notes)
# ===========================================================================
def test_r5_p1_mid_replacement_failure_rolls_back_all_files_and_manual_notes_pass_validator(
    locked_ephys_derivatives: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """(a) manual_notes.csv coexists in output_dir AND passes exit validator.
    (b) Simulated failure on the 7th os.replace rolls back ALL files so output_dir still passes validator!"""
    import os
    from ephysflow.provenance import full_sha256

    out_dir = tmp_path / "atomic_rollback_out"
    run_phase_sliding_dynamics(
        locked_ephys_derivatives,
        out_dir,
        window_s=5.0,
        step_s=5.0,
        vehicle_arm="Vehicle",
        treatment_arm="Drug",
    )
    notes_p = out_dir / "manual_notes.csv"
    notes_p.write_text("recording_id,author_note\nM01_Vehicle,Animal calm throughout baseline\n", encoding="utf-8")

    # (a) manual_notes.csv preserved AND passes exit validator!
    run_phase_sliding_dynamics(
        locked_ephys_derivatives,
        out_dir,
        window_s=5.0,
        step_s=5.0,
        vehicle_arm="Vehicle",
        treatment_arm="Drug",
    )
    assert notes_p.is_file()
    ok_init, issues_init = validate_custom_analysis_dir(out_dir, locked_ephys_derivatives)
    assert ok_init, f"manual_notes.csv caused false-positive validator failure: {issues_init}"

    # Snapshot exact SHA-256 of every file before fault-injected re-run
    snapshot_hashes = {
        str(p.relative_to(out_dir)): full_sha256(p)
        for p in sorted(out_dir.rglob("*"))
        if p.is_file()
    }

    # (b) Simulate os.replace failing after already replacing 6 files in out_dir!
    real_replace = os.replace
    replace_calls_to_out = 0

    def _faulty_replace(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        nonlocal replace_calls_to_out
        if Path(dst).resolve().is_relative_to(out_dir.resolve()):
            replace_calls_to_out += 1
            if replace_calls_to_out == 7:
                raise OSError("Simulated mid-commit replacement failure on 7th artifact")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", _faulty_replace)
    with pytest.raises(OSError, match="Simulated mid-commit"):
        # Use different window_s=7.5 so staged tables have completely different content!
        run_phase_sliding_dynamics(locked_ephys_derivatives, out_dir, window_s=7.5, step_s=7.5)
    monkeypatch.undo()

    after_hashes = {
        str(p.relative_to(out_dir)): full_sha256(p)
        for p in sorted(out_dir.rglob("*"))
        if p.is_file()
    }
    assert after_hashes == snapshot_hashes, "Mid-replacement crash left half-new/half-old files instead of rolling back!"
    ok_after, issues_after = validate_custom_analysis_dir(out_dir, locked_ephys_derivatives)
    assert ok_after, f"Directory failed exit validation after rollback: {issues_after}"


def test_r5_heterogeneous_trials_per_animal_passes_validator_and_catches_real_drop(tmp_path: Path) -> None:
    """When 1 of 6 animals only has 1 registered stimulus trial while 5 have 2, validator MUST pass (11 rows),
    yet dropping an actually registered trial MUST still fail INCOMPLETE_ANIMAL_LABEL_GRID."""
    import json
    from ephysflow.provenance import full_sha256

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    proj_dir = tmp_path / "study"

    sf = 10000.0
    dur_s = 30.0
    n = int(dur_s * sf)
    t = np.arange(n) / sf
    wf = (-110.0 * np.exp(-0.5 * ((np.linspace(-0.4, 0.8, 13)) / 0.14) ** 2) + 35.0 * np.exp(-0.5 * ((np.linspace(-0.4, 0.8, 13) - 0.32) / 0.18) ** 2)).astype(np.float32)

    for idx in range(6):
        grp = "Ctrl" if idx < 3 else "Trt"
        rng = np.random.default_rng(950 + idx)
        sig = (rng.normal(0, 8.0, size=(n, 2)) + 20.0 * np.sin(2 * np.pi * 6.0 * t)[:, None]).astype(np.float32)
        for st in np.arange(0.4, dur_s - 0.4, 0.35):
            k = int(st * sf)
            sig[k : k + len(wf), 0] += wf
            sig[k : k + len(wf), 1] += wf
        np.save(raw_dir / f"M0{idx + 1}_{grp}.npy", sig)

    runner = CliRunner()
    assert runner.invoke(app, ["init", "--raw-dir", str(raw_dir), "--out", str(proj_dir), "--fs", "10000"]).exit_code == 0
    sheet_path = proj_dir / "experiment_sheet.xlsx"
    sheets = read_excel_workbook(sheet_path)
    recs = sheets["Recordings"]
    recs["group"] = ["Ctrl" if "Ctrl" in str(r) else "Trt" for r in recs["recording_id"]]
    recs["animal_id"] = [str(r).split("_")[0] for r in recs["recording_id"]]
    recs["wb_input_reference"] = "hardware_native"
    recs["lfp_input_reference"] = "hardware_native"
    sheets["Recordings"] = recs

    hw = sheets["Hardware"].set_index("key")
    hw.loc["experimental_design", "value"] = "independent"
    hw.loc["electrode_type", "value"] = "microwire"
    hw.loc["sorting_mode", "value"] = "per_channel"
    hw.loc["sorter_name", "value"] = "mock_threshold"
    hw.loc["spike_reference", "value"] = "none"
    sheets["Hardware"] = hw.reset_index()

    # Animal M01 gets ONLY 1 stimulus trial; M02..M06 each get 2 stimulus trials!
    ev_rows = []
    for idx_r, rid in enumerate(sorted(recs["recording_id"].tolist())):
        ev_rows.append({"recording_id": rid, "event_id": f"{rid}_e1", "event_name": "stim", "event_time_s": "8.0"})
        if idx_r > 0:
            ev_rows.append({"recording_id": rid, "event_id": f"{rid}_e2", "event_name": "stim", "event_time_s": "18.0"})
    sheets["Events"] = pd.DataFrame(ev_rows)
    write_excel_workbook(sheet_path, sheets)

    assert runner.invoke(app, ["precheck", str(proj_dir)]).exit_code == 0
    assert runner.invoke(app, ["upstream", str(proj_dir)]).exit_code == 0
    deriv = proj_dir / "derivatives"
    for rid in recs["recording_id"].tolist():
        lay = RecordingLayout(deriv, rid, sorting_mode="per_channel", sorter="mock_threshold")
        tpl = pd.read_csv(lay.review / "curation_overrides_template.csv", dtype=str, keep_default_na=False)
        tpl["decision"] = "retain"
        tpl["reviewer"] = "DrHetero"
        tpl.to_csv(lay.review / "curation_overrides.csv", index=False)
    assert runner.invoke(app, ["resume", str(proj_dir)]).exit_code == 0

    out_het = tmp_path / "out_hetero_trials"
    run_repeated_stim_adaptation(
        deriv,
        out_het,
        event_name="stim",
        pre_s=3.0,
        post_s=3.0,
        baseline_start_s=-3.0,
        baseline_stop_s=0.0,
        response_start_s=0.0,
        response_stop_s=3.0,
    )
    traj = pd.read_parquet(out_het / "animal_trial_trajectory.parquet")
    assert len(traj) == 11  # 1 + 5*2
    ok_h, issues_h = validate_custom_analysis_dir(out_het, deriv)
    assert ok_h, f"Heterogeneous per-animal trial counts falsely failed validator: {issues_h}"

    # Dropping an ACTUALLY registered trial (e.g. M02's trial_02) MUST still fail INCOMPLETE_ANIMAL_LABEL_GRID!
    dropped = traj.loc[~((traj["inference_unit_id"] == "M02") & (traj["analysis_label"] == "trial_02"))].copy()
    t_pq = out_het / "animal_trial_trajectory.parquet"
    t_csv = out_het / "animal_trial_trajectory.csv"
    dropped.to_parquet(t_pq, index=False)
    dropped.to_csv(t_csv, index=False)
    mf_p = out_het / "run_manifest.json"
    mf = json.loads(mf_p.read_text(encoding="utf-8"))
    mf["extra"]["output_fingerprints"]["animal_trial_trajectory.parquet"] = full_sha256(t_pq)
    mf["extra"]["output_fingerprints"]["animal_trial_trajectory.csv"] = full_sha256(t_csv)
    mf_p.write_text(json.dumps(mf, indent=2), encoding="utf-8")

    ok_drop, issues_drop = validate_custom_analysis_dir(out_het, deriv)
    assert not ok_drop and any(i["code"] == "INCOMPLETE_ANIMAL_LABEL_GRID" for i in issues_drop)


# ===========================================================================
# Round-6 External Audit Regressions (Agent Playbooks & Exit Validator)
# ===========================================================================
def test_r6_p1_100_trials_selects_trial_100_0hz_not_trial_99_12p5hz_and_validator_blocks_trial_99(
    tmp_path: Path,
) -> None:
    """6 animals x 100 stimulus trials where trial_99 has +12.5 Hz and trial_01 / trial_100 have 0.0 Hz:
    Playbook MUST contrast trial_100_vs_trial_01 (0.0 Hz, NOT +12.5 Hz), order trajectory numerically,
    and validator MUST reject trial_99_vs_trial_01 (even if rehashed)."""
    import json
    from ephysflow.provenance import full_sha256

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    proj_dir = tmp_path / "study_100trials"

    sf = 10000.0
    dur_s = 104.0
    n = int(dur_s * sf)
    t_wf = np.linspace(-0.4, 0.8, 13)
    wf = (-150.0 * np.exp(-0.5 * (t_wf / 0.13) ** 2) + 45.0 * np.exp(-0.5 * ((t_wf - 0.32) / 0.17) ** 2)).astype(np.float32)

    stim_times = [2.0 + k * 1.0 for k in range(100)]  # t = 2.0 .. 101.0 s (100 trials)
    for idx in range(6):
        grp = "Vehicle" if idx < 3 else "Drug"
        rng = np.random.default_rng(1600 + idx)
        sig = rng.normal(0.0, 3.0, size=(n, 1)).astype(np.float32)
        spike_ts: list[float] = []
        for k, t0 in enumerate(stim_times):
            # 1 spike in [-0.4, 0.0]s baseline -> 2.5 Hz
            spike_ts.append(t0 - 0.20)
            if k == 98:  # 1-based trial_99: 6 spikes in [0.0, 0.4]s -> 15.0 Hz -> delta = +12.5 Hz!
                for m in range(6):
                    spike_ts.append(t0 + 0.05 + m * 0.055)
            else:  # trial_01 .. trial_98 AND trial_100: 1 spike in [0.0, 0.4]s -> 2.5 Hz -> delta = 0.0 Hz!
                spike_ts.append(t0 + 0.20)
        for st in spike_ts:
            i0 = int(round(st * sf))
            if 20 <= i0 < n - 30:
                sig[i0 : i0 + len(wf), 0] += wf
        np.save(raw_dir / f"A0{idx + 1}_{grp}.npy", sig)

    runner = CliRunner()
    assert runner.invoke(app, ["init", "--raw-dir", str(raw_dir), "--out", str(proj_dir), "--fs", "10000"]).exit_code == 0
    sheet_path = proj_dir / "experiment_sheet.xlsx"
    sheets = read_excel_workbook(sheet_path)
    recs = sheets["Recordings"]
    recs["group"] = ["Vehicle" if "Vehicle" in str(r) else "Drug" for r in recs["recording_id"]]
    recs["animal_id"] = [str(r).split("_")[0] for r in recs["recording_id"]]
    recs["wb_input_reference"] = "hardware_native"
    recs["lfp_input_reference"] = "hardware_native"
    sheets["Recordings"] = recs

    hw = sheets["Hardware"].set_index("key")
    hw.loc["experimental_design", "value"] = "independent"
    hw.loc["electrode_type", "value"] = "single"
    hw.loc["sorting_mode", "value"] = "per_channel"
    hw.loc["sorter_name", "value"] = "mock_threshold"
    hw.loc["spike_reference", "value"] = "none"
    sheets["Hardware"] = hw.reset_index()

    ev_rows = [
        {"recording_id": rid, "event_id": f"{rid}_ev{k + 1:03d}", "event_name": "stim", "event_time_s": f"{t0:.1f}"}
        for rid in recs["recording_id"].tolist()
        for k, t0 in enumerate(stim_times)
    ]
    sheets["Events"] = pd.DataFrame(ev_rows)
    write_excel_workbook(sheet_path, sheets)

    assert runner.invoke(app, ["precheck", str(proj_dir)]).exit_code == 0
    assert runner.invoke(app, ["upstream", str(proj_dir)]).exit_code == 0
    deriv = proj_dir / "derivatives"
    for rid in recs["recording_id"].tolist():
        lay = RecordingLayout(deriv, rid, sorting_mode="per_channel", sorter="mock_threshold")
        tpl = pd.read_csv(lay.review / "curation_overrides_template.csv", dtype=str, keep_default_na=False)
        tpl["decision"] = "retain"
        tpl["reviewer"] = "DrHundredTrials"
        tpl.to_csv(lay.review / "curation_overrides.csv", index=False)
    assert runner.invoke(app, ["resume", str(proj_dir)]).exit_code == 0

    out_dir = tmp_path / "pb1_100trials"
    run_repeated_stim_adaptation(
        deriv,
        out_dir,
        event_name="stim",
        pre_s=0.4,
        post_s=0.4,
        baseline_start_s=-0.4,
        baseline_stop_s=0.0,
        response_start_s=0.0,
        response_stop_s=0.4,
    )
    ok, issues = validate_custom_analysis_dir(out_dir, deriv)
    assert ok, f"100-trial adaptation output failed exit validator: {issues}"

    traj = pd.read_parquet(out_dir / "animal_trial_trajectory.parquet")
    ordered_labels = list(dict.fromkeys(traj["analysis_label"].astype(str).tolist()))
    assert len(ordered_labels) == 100
    assert ordered_labels[0] == "trial_01"
    assert ordered_labels[1] == "trial_02"
    assert ordered_labels[98] == "trial_99"
    assert ordered_labels[99] == "trial_100"

    # Verify trial_99 really had +12.5 Hz while trial_100 had 0.0 Hz!
    t99_mean = float(traj.loc[traj["analysis_label"] == "trial_99", "delta_rate_hz"].mean())
    t100_mean = float(traj.loc[traj["analysis_label"] == "trial_100", "delta_rate_hz"].mean())
    assert np.isclose(t99_mean, 12.5, atol=1e-3)
    assert np.isclose(t100_mean, 0.0, atol=1e-3)

    fl = pd.read_parquet(out_dir / "first_vs_last_trial_paired.parquet")
    assert set(fl["contrast"].astype(str)) == {"trial_100_vs_trial_01"}
    assert np.allclose(fl["mean_paired_delta"].to_numpy(float), 0.0, atol=1e-4)

    # Also verify core `repeated-stim` recipe orders trial_100 last (never second)!
    assert runner.invoke(
        app,
        [
            "analyze", str(proj_dir), "--recipe", "repeated-stim",
            "--event-name", "stim", "--pre-sec", "0.4", "--post-sec", "0.4",
            "--baseline-start-sec", "-0.4", "--baseline-stop-sec", "0.0",
            "--response-start-sec", "0.0", "--response-stop-sec", "0.4",
        ],
    ).exit_code == 0
    rec_stats = pd.read_parquet(deriv / "recipes" / "repeated-stim" / "group_by_trial_statistics.parquet")
    assert rec_stats["analysis_label"].iloc[0] == "trial_01"
    assert rec_stats["analysis_label"].iloc[1] == "trial_02"
    assert rec_stats["analysis_label"].iloc[-1] == "trial_100"

    # Adversarial check A: tamper first_vs_last_trial_paired to trial_99_vs_trial_01 (+12.5 Hz) & rehash -> MUST FAIL!
    fl_pq = out_dir / "first_vs_last_trial_paired.parquet"
    fl_csv = out_dir / "first_vs_last_trial_paired.csv"
    mf_p = out_dir / "run_manifest.json"
    bad_fl = fl.copy()
    bad_fl["contrast"] = "trial_99_vs_trial_01"
    bad_fl["mean_paired_delta"] = 12.5
    bad_fl.to_parquet(fl_pq, index=False)
    bad_fl.to_csv(fl_csv, index=False)
    mf = json.loads(mf_p.read_text(encoding="utf-8"))
    mf["extra"]["output_fingerprints"]["first_vs_last_trial_paired.parquet"] = full_sha256(fl_pq)
    mf["extra"]["output_fingerprints"]["first_vs_last_trial_paired.csv"] = full_sha256(fl_csv)
    mf_p.write_text(json.dumps(mf, indent=2), encoding="utf-8")

    ok_bad1, issues_bad1 = validate_custom_analysis_dir(out_dir, deriv)
    assert not ok_bad1 and any(i["code"] == "FIRST_LAST_TRIAL_ENDPOINT_MISMATCH" for i in issues_bad1)

    # Adversarial check B: spoof contrast name as trial_100_vs_trial_01 while keeping +12.5 Hz -> MUST STILL FAIL!
    bad_fl2 = bad_fl.copy()
    bad_fl2["contrast"] = "trial_100_vs_trial_01"
    bad_fl2.to_parquet(fl_pq, index=False)
    bad_fl2.to_csv(fl_csv, index=False)
    mf["extra"]["output_fingerprints"]["first_vs_last_trial_paired.parquet"] = full_sha256(fl_pq)
    mf["extra"]["output_fingerprints"]["first_vs_last_trial_paired.csv"] = full_sha256(fl_csv)
    mf_p.write_text(json.dumps(mf, indent=2), encoding="utf-8")

    ok_bad2, issues_bad2 = validate_custom_analysis_dir(out_dir, deriv)
    assert not ok_bad2 and any(i["code"] == "FIRST_LAST_TRIAL_ENDPOINT_MISMATCH" for i in issues_bad2)


def test_r6_p1_paired_design_dropping_drug_group_fails_validator_even_when_rehashed(tmp_path: Path) -> None:
    """In a 3-animal paired experiment (Vehicle + Drug, 2 trials each = 12 rows in animal_trial_trajectory),
    removing all 6 Drug rows and regenerating output_fingerprints MUST fail exit validation."""
    import json
    from ephysflow.provenance import full_sha256

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    proj_dir = tmp_path / "study_paired"

    sf = 10000.0
    dur_s = 25.0
    n = int(dur_s * sf)
    t_wf = np.linspace(-0.4, 0.8, 13)
    wf = (-130.0 * np.exp(-0.5 * (t_wf / 0.13) ** 2) + 40.0 * np.exp(-0.5 * ((t_wf - 0.32) / 0.17) ** 2)).astype(np.float32)

    for a_idx in range(3):
        for grp in ("Vehicle", "Drug"):
            rng = np.random.default_rng(1700 + a_idx * 10 + (0 if grp == "Vehicle" else 1))
            sig = rng.normal(0.0, 5.0, size=(n, 1)).astype(np.float32)
            for st in np.arange(0.4, dur_s - 0.4, 0.35):
                k = int(st * sf)
                sig[k : k + len(wf), 0] += wf
            np.save(raw_dir / f"P0{a_idx + 1}_{grp}.npy", sig)

    runner = CliRunner()
    assert runner.invoke(app, ["init", "--raw-dir", str(raw_dir), "--out", str(proj_dir), "--fs", "10000"]).exit_code == 0
    sheet_path = proj_dir / "experiment_sheet.xlsx"
    sheets = read_excel_workbook(sheet_path)
    recs = sheets["Recordings"]
    recs["group"] = ["Vehicle" if "Vehicle" in str(r) else "Drug" for r in recs["recording_id"]]
    recs["animal_id"] = [str(r).split("_")[0] for r in recs["recording_id"]]
    recs["wb_input_reference"] = "hardware_native"
    recs["lfp_input_reference"] = "hardware_native"
    sheets["Recordings"] = recs

    hw = sheets["Hardware"].set_index("key")
    hw.loc["experimental_design", "value"] = "paired"
    hw.loc["electrode_type", "value"] = "single"
    hw.loc["sorting_mode", "value"] = "per_channel"
    hw.loc["sorter_name", "value"] = "mock_threshold"
    hw.loc["spike_reference", "value"] = "none"
    sheets["Hardware"] = hw.reset_index()

    sheets["Events"] = pd.DataFrame(
        [
            {"recording_id": rid, "event_id": f"{rid}_e{ti}", "event_name": "stim", "event_time_s": t_s}
            for rid in recs["recording_id"].tolist()
            for ti, t_s in ((1, "8.0"), (2, "18.0"))
        ]
    )
    write_excel_workbook(sheet_path, sheets)

    assert runner.invoke(app, ["precheck", str(proj_dir)]).exit_code == 0
    assert runner.invoke(app, ["upstream", str(proj_dir)]).exit_code == 0
    deriv = proj_dir / "derivatives"
    for rid in recs["recording_id"].tolist():
        lay = RecordingLayout(deriv, rid, sorting_mode="per_channel", sorter="mock_threshold")
        tpl = pd.read_csv(lay.review / "curation_overrides_template.csv", dtype=str, keep_default_na=False)
        tpl["decision"] = "retain"
        tpl["reviewer"] = "DrPairedAudit"
        tpl.to_csv(lay.review / "curation_overrides.csv", index=False)
    assert runner.invoke(app, ["resume", str(proj_dir)]).exit_code == 0

    out_dir = tmp_path / "pb1_paired"
    run_repeated_stim_adaptation(
        deriv,
        out_dir,
        event_name="stim",
        pre_s=3.0,
        post_s=3.0,
        baseline_start_s=-3.0,
        baseline_stop_s=0.0,
        response_start_s=0.0,
        response_stop_s=3.0,
    )
    ok0, issues0 = validate_custom_analysis_dir(out_dir, deriv)
    assert ok0, issues0

    t_pq = out_dir / "animal_trial_trajectory.parquet"
    t_csv = out_dir / "animal_trial_trajectory.csv"
    traj = pd.read_parquet(t_pq)
    assert len(traj) == 12

    # Drop all 6 Drug rows (leaving 6 Vehicle rows covering all 3 animals x 2 trials) and rehash!
    veh_only = traj.loc[traj["group"] != "Drug"].copy()
    assert len(veh_only) == 6
    veh_only.to_parquet(t_pq, index=False)
    veh_only.to_csv(t_csv, index=False)

    mf_p = out_dir / "run_manifest.json"
    mf = json.loads(mf_p.read_text(encoding="utf-8"))
    mf["extra"]["output_fingerprints"]["animal_trial_trajectory.parquet"] = full_sha256(t_pq)
    mf["extra"]["output_fingerprints"]["animal_trial_trajectory.csv"] = full_sha256(t_csv)
    mf_p.write_text(json.dumps(mf, indent=2), encoding="utf-8")

    ok_dropped, issues_dropped = validate_custom_analysis_dir(out_dir, deriv)
    codes = {i["code"] for i in issues_dropped}
    assert not ok_dropped
    assert "MISSING_PROTOCOL_ANIMAL_GROUPS" in codes
    assert "INCOMPLETE_ANIMAL_LABEL_GRID" in codes


def test_r6_p1_concurrent_commits_to_same_output_dir_serialize_without_interleaving(
    locked_ephys_derivatives: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two concurrent repeated-stim tasks (1 s vs 2 s response window) writing to the same output_dir
    MUST serialize commits under one per-directory lock, leaving 0 hash mismatches and coherent tables + manifest."""
    import json
    import os
    import subprocess
    import sys
    import threading
    import time

    out_dir = tmp_path / "concurrent_shared_out"
    # Pre-seed directory so both tasks hit the full backup/replace/manifest commit path!
    run_repeated_stim_adaptation(
        locked_ephys_derivatives,
        out_dir,
        event_name="stim",
        pre_s=3.0,
        post_s=3.0,
        baseline_start_s=-3.0,
        baseline_stop_s=0.0,
        response_start_s=0.0,
        response_stop_s=3.0,
    )

    # (a) Multi-threaded adversarial timing: pause the 1st committer right before publishing run_manifest.json
    # while the 2nd thread tries to commit! Without _dir_commit_lock this deterministically interleaved 1s manifest + 2s tables!
    real_replace = os.replace
    first_manifest_paused = False
    pause_lock = threading.Lock()

    def _adversarial_replace(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        nonlocal first_manifest_paused
        dst_p = Path(dst)
        if dst_p.resolve() == (out_dir / "run_manifest.json").resolve():
            do_sleep = False
            with pause_lock:
                if not first_manifest_paused:
                    first_manifest_paused = True
                    do_sleep = True
            if do_sleep:
                time.sleep(0.08)
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", _adversarial_replace)
    barrier = threading.Barrier(2)
    errors: list[BaseException] = []

    def _worker(resp_stop: float) -> None:
        try:
            barrier.wait(timeout=10.0)
            run_repeated_stim_adaptation(
                locked_ephys_derivatives,
                out_dir,
                event_name="stim",
                pre_s=3.0,
                post_s=3.0,
                baseline_start_s=-3.0,
                baseline_stop_s=0.0,
                response_start_s=0.0,
                response_stop_s=resp_stop,
            )
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    t1 = threading.Thread(target=_worker, args=(1.0,))
    t2 = threading.Thread(target=_worker, args=(2.0,))
    t1.start()
    t2.start()
    t1.join(timeout=30.0)
    t2.join(timeout=30.0)
    monkeypatch.undo()

    assert not errors, f"Concurrent thread commit raised: {errors}"
    ok_thr, issues_thr = validate_custom_analysis_dir(out_dir, locked_ephys_derivatives)
    assert ok_thr, f"Interleaved concurrent thread commit corrupted output_dir: {issues_thr}"

    mf_thr = json.loads((out_dir / "run_manifest.json").read_text(encoding="utf-8"))
    committed_resp_s = float(mf_thr["config"]["response_stop_s"])
    tr_thr = pd.read_parquet(out_dir / "unit_trial_responses.parquet")
    obs_win_s = float((tr_thr["response_stop_s"] - tr_thr["response_start_s"]).iloc[0])
    assert np.isclose(obs_win_s, committed_resp_s, atol=1e-6)

    # (b) Cross-process concurrency: two separate OS processes committing 1.0 s vs 2.5 s simultaneously!
    pb_script = Path(__file__).resolve().parents[1] / "playbooks" / "repeated_stim_adaptation.py"
    p1 = subprocess.Popen(
        [
            sys.executable, str(pb_script),
            "--derivatives", str(locked_ephys_derivatives),
            "--output-dir", str(out_dir),
            "--event-name", "stim",
            "--pre-sec", "3", "--post-sec", "3",
            "--baseline-start-sec", "-3", "--baseline-stop-sec", "0",
            "--response-start-sec", "0", "--response-stop-sec", "1.0",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    p2 = subprocess.Popen(
        [
            sys.executable, str(pb_script),
            "--derivatives", str(locked_ephys_derivatives),
            "--output-dir", str(out_dir),
            "--event-name", "stim",
            "--pre-sec", "3", "--post-sec", "3",
            "--baseline-start-sec", "-3", "--baseline-stop-sec", "0",
            "--response-start-sec", "0", "--response-stop-sec", "2.5",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    _, err1 = p1.communicate(timeout=300.0)
    _, err2 = p2.communicate(timeout=300.0)
    assert p1.returncode == 0, err1
    assert p2.returncode == 0, err2

    ok_proc, issues_proc = validate_custom_analysis_dir(out_dir, locked_ephys_derivatives)
    assert ok_proc, f"Cross-process concurrent commit corrupted output_dir: {issues_proc}"
    mf_proc = json.loads((out_dir / "run_manifest.json").read_text(encoding="utf-8"))
    tr_proc = pd.read_parquet(out_dir / "unit_trial_responses.parquet")
    assert np.isclose(
        float((tr_proc["response_stop_s"] - tr_proc["response_start_s"]).iloc[0]),
        float(mf_proc["config"]["response_stop_s"]),
        atol=1e-6,
    )


# ===========================================================================
# Round-7 External Audit Regressions (Agent Playbooks & Exit Validator)
# ===========================================================================
def test_r7_p1_emptied_first_last_trajectory_or_unit_trial_tables_fail_validator_even_when_rehashed(
    locked_ephys_derivatives: Path, tmp_path: Path
) -> None:
    """In the 6-animal x 2-stimulus cohort (1 row in first_vs_last_trial_paired, 12 in animal_trial_trajectory,
    24 in unit_trial_responses), emptying ANY of those tables (keeping columns & updating SHA-256 hashes) MUST fail!"""
    import json
    import shutil
    from ephysflow.provenance import full_sha256

    base_out = tmp_path / "pb1_base"
    run_repeated_stim_adaptation(
        locked_ephys_derivatives,
        base_out,
        event_name="stim",
        pre_s=3.0,
        post_s=3.0,
        baseline_start_s=-3.0,
        baseline_stop_s=0.0,
        response_start_s=0.0,
        response_stop_s=3.0,
    )
    fl_base = pd.read_parquet(base_out / "first_vs_last_trial_paired.parquet")
    assert len(fl_base) == 2 and set(fl_base["group"].astype(str)) == {"Drug", "Vehicle"}
    assert len(pd.read_parquet(base_out / "animal_trial_trajectory.parquet")) == 12
    assert len(pd.read_parquet(base_out / "unit_trial_responses.parquet")) == 24
    assert validate_custom_analysis_dir(base_out, locked_ephys_derivatives)[0]

    for stem, expected_code in (
        ("first_vs_last_trial_paired", "FIRST_LAST_TRIAL_ENDPOINT_MISMATCH"),
        ("animal_trial_trajectory", "INCOMPLETE_ANIMAL_LABEL_GRID"),
        ("unit_trial_responses", "MISSING_PROTOCOL_RECORDINGS"),
    ):
        work_out = tmp_path / f"empty_{stem}"
        shutil.copytree(base_out, work_out)
        pq_p = work_out / f"{stem}.parquet"
        csv_p = work_out / f"{stem}.csv"
        empty_df = pd.read_parquet(pq_p).iloc[0:0].copy()
        assert len(empty_df) == 0
        empty_df.to_parquet(pq_p, index=False)
        empty_df.to_csv(csv_p, index=False)

        mf_p = work_out / "run_manifest.json"
        mf = json.loads(mf_p.read_text(encoding="utf-8"))
        mf["extra"]["output_fingerprints"][f"{stem}.parquet"] = full_sha256(pq_p)
        mf["extra"]["output_fingerprints"][f"{stem}.csv"] = full_sha256(csv_p)
        mf_p.write_text(json.dumps(mf, indent=2), encoding="utf-8")

        ok_e, issues_e = validate_custom_analysis_dir(work_out, locked_ephys_derivatives)
        codes_e = {i["code"] for i in issues_e}
        assert not ok_e, f"Emptied {stem} passed exit validator!"
        assert "EMPTY_REQUIRED_OUTPUT_TABLE" in codes_e, f"Expected EMPTY_REQUIRED_OUTPUT_TABLE for {stem}, got {codes_e}"
        assert expected_code in codes_e, f"Expected {expected_code} for {stem}, got {codes_e}"


def test_r7_p1_cross_process_different_tmpdir_commits_serialize_cleanly(
    locked_ephys_derivatives: Path, tmp_path: Path
) -> None:
    """Two Linux processes with completely separate TMPDIR paths committing 1 s vs 2 s windows to the same
    output_dir (with an adversarial pause before run_manifest.json replacement) MUST serialize via the
    output-adjacent `.{name}.commit.lock` file without interleaving tables and manifest."""
    import json
    import os
    import subprocess
    import sys

    out_dir = tmp_path / "shared_diff_tmpdir_out"
    run_repeated_stim_adaptation(
        locked_ephys_derivatives,
        out_dir,
        event_name="stim",
        pre_s=3.0,
        post_s=3.0,
        baseline_start_s=-3.0,
        baseline_stop_s=0.0,
        response_start_s=0.0,
        response_stop_s=3.0,
    )

    tmp_1 = tmp_path / "isolated_tmp_1"
    tmp_2 = tmp_path / "isolated_tmp_2"
    tmp_1.mkdir()
    tmp_2.mkdir()

    agent_root = str(Path(__file__).resolve().parents[1])
    worker_code = (
        "import os, sys, time\n"
        "from pathlib import Path\n"
        f"sys.path.insert(0, {agent_root!r})\n"
        "from playbooks.repeated_stim_adaptation import run_repeated_stim_adaptation\n"
        "out_p = Path(sys.argv[2]).resolve()\n"
        "resp_s = float(sys.argv[3])\n"
        "delay_mf = float(sys.argv[4])\n"
        "real_rep = os.replace\n"
        "def _hook(src, dst):\n"
        "    if delay_mf > 0 and Path(dst).resolve() == (out_p / 'run_manifest.json').resolve():\n"
        "        time.sleep(delay_mf)\n"
        "    return real_rep(src, dst)\n"
        "os.replace = _hook\n"
        "run_repeated_stim_adaptation(\n"
        "    sys.argv[1], out_p, event_name='stim', pre_s=3.0, post_s=3.0,\n"
        "    baseline_start_s=-3.0, baseline_stop_s=0.0, response_start_s=0.0, response_stop_s=resp_s,\n"
        ")\n"
    )

    env1 = {**os.environ, "TMPDIR": str(tmp_1), "TEMP": str(tmp_1), "TMP": str(tmp_1)}
    env2 = {**os.environ, "TMPDIR": str(tmp_2), "TEMP": str(tmp_2), "TMP": str(tmp_2)}

    p1 = subprocess.Popen(
        [sys.executable, "-c", worker_code, str(locked_ephys_derivatives), str(out_dir), "1.0", "0.15"],
        env=env1,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    p2 = subprocess.Popen(
        [sys.executable, "-c", worker_code, str(locked_ephys_derivatives), str(out_dir), "2.0", "0.0"],
        env=env2,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    _, err1 = p1.communicate(timeout=300.0)
    _, err2 = p2.communicate(timeout=300.0)
    assert p1.returncode == 0, err1
    assert p2.returncode == 0, err2

    # Shared lock file MUST reside beside out_dir (NOT inside private TMPDIRs!)
    assert (out_dir.parent / f".{out_dir.name}.commit.lock").is_file()

    ok, issues = validate_custom_analysis_dir(out_dir, locked_ephys_derivatives)
    assert ok, f"Different-TMPDIR concurrent writers interleaved files/manifest: {issues}"
    mf = json.loads((out_dir / "run_manifest.json").read_text(encoding="utf-8"))
    tr = pd.read_parquet(out_dir / "unit_trial_responses.parquet")
    assert np.isclose(
        float((tr["response_stop_s"] - tr["response_start_s"]).iloc[0]),
        float(mf["config"]["response_stop_s"]),
        atol=1e-6,
    )


@pytest.fixture(scope="module")
def partial_stim_derivatives(tmp_path_factory):
    """One animal lacks both targets. Four have an overlapping first event pair."""
    tmp_path = tmp_path_factory.mktemp("partial_stim")
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    proj_dir = tmp_path / "study_partial_stim"

    sf = 10000.0
    dur_s = 30.0
    n = int(dur_s * sf)
    t = np.arange(n) / sf
    wf = (-115.0 * np.exp(-0.5 * ((np.linspace(-0.4, 0.8, 13)) / 0.14) ** 2) + 38.0 * np.exp(-0.5 * ((np.linspace(-0.4, 0.8, 13) - 0.32) / 0.18) ** 2)).astype(np.float32)

    for idx in range(6):
        grp = "Ctrl" if idx < 3 else "Trt"
        rng = np.random.default_rng(1850 + idx)
        sig = (rng.normal(0, 7.0, size=(n, 2)) + 18.0 * np.sin(2 * np.pi * 6.0 * t)[:, None]).astype(np.float32)
        for st in np.arange(0.4, dur_s - 0.4, 0.35):
            k = int(st * sf)
            sig[k : k + len(wf), 0] += wf
            sig[k : k + len(wf), 1] += wf
        np.save(raw_dir / f"M0{idx + 1}_{grp}.npy", sig)

    runner = CliRunner()
    assert runner.invoke(app, ["init", "--raw-dir", str(raw_dir), "--out", str(proj_dir), "--fs", "10000"]).exit_code == 0
    sheet_path = proj_dir / "experiment_sheet.xlsx"
    sheets = read_excel_workbook(sheet_path)
    recs = sheets["Recordings"]
    recs["group"] = ["Ctrl" if "Ctrl" in str(r) else "Trt" for r in recs["recording_id"]]
    recs["animal_id"] = [str(r).split("_")[0] for r in recs["recording_id"]]
    recs["wb_input_reference"] = "hardware_native"
    recs["lfp_input_reference"] = "hardware_native"
    sheets["Recordings"] = recs

    hw = sheets["Hardware"].set_index("key")
    hw.loc["experimental_design", "value"] = "independent"
    hw.loc["electrode_type", "value"] = "microwire"
    hw.loc["sorting_mode", "value"] = "per_channel"
    hw.loc["sorter_name", "value"] = "mock_threshold"
    hw.loc["spike_reference", "value"] = "none"
    sheets["Hardware"] = hw.reset_index()

    ev_rows = []
    for idx_r, rid in enumerate(sorted(recs["recording_id"].tolist())):
        if idx_r == 0:
            # First animal only has session_marker, NO stim events!
            ev_rows.append({"recording_id": rid, "event_id": f"{rid}_m1", "event_name": "session_marker", "event_time_s": "10.0"})
        else:
            ev_rows.append({"recording_id": rid, "event_id": f"{rid}_s1", "event_name": "stim", "event_time_s": "8.0"})
            ev_rows.append({"recording_id": rid, "event_id": f"{rid}_s2", "event_name": "stim", "event_time_s": "18.0"})
            if idx_r > 1:
                # First A/B pair overlaps, leaving ordinal 1 (zero based) in both conditions.
                for number, onset in enumerate([8.1, 14.0]):
                    ev_rows.append(dict(recording_id=rid, event_id=f"{rid}_p{number}", event_name="probe", event_time_s=str(onset)))
    sheets["Events"] = pd.DataFrame(ev_rows)
    write_excel_workbook(sheet_path, sheets)

    assert runner.invoke(app, ["precheck", str(proj_dir)]).exit_code == 0
    assert runner.invoke(app, ["upstream", str(proj_dir)]).exit_code == 0
    deriv = proj_dir / "derivatives"
    for rid in recs["recording_id"].tolist():
        lay = RecordingLayout(deriv, rid, sorting_mode="per_channel", sorter="mock_threshold")
        tpl = pd.read_csv(lay.review / "curation_overrides_template.csv", dtype=str, keep_default_na=False)
        tpl["decision"] = "retain"
        tpl["reviewer"] = "DrPartialStim"
        tpl.to_csv(lay.review / "curation_overrides.csv", index=False)
    assert runner.invoke(app, ["resume", str(proj_dir)]).exit_code == 0

    return deriv


def test_r7_p2_animal_with_only_session_marker_not_falsely_flagged_missing_in_stim_adaptation(
    tmp_path: Path, partial_stim_derivatives: Path,
) -> None:
    """In a 6-animal cohort where Animal 1 only registers `session_marker` while Animals 2..6 each register
    two `stim` trials (20 unit-trial rows across 5 animals x 2 units x 2 trials), validator MUST pass without
    demanding `stim` trials or adaptation slopes for Animal 1."""
    import json
    from ephysflow.provenance import full_sha256

    deriv = partial_stim_derivatives
    out_dir = tmp_path / "pb1_partial_stim"
    run_repeated_stim_adaptation(
        deriv,
        out_dir,
        event_name="stim",
        pre_s=3.0,
        post_s=3.0,
        baseline_start_s=-3.0,
        baseline_stop_s=0.0,
        response_start_s=0.0,
        response_stop_s=3.0,
    )
    assert len(pd.read_parquet(out_dir / "unit_trial_responses.parquet")) == 20
    assert len(pd.read_parquet(out_dir / "animal_trial_trajectory.parquet")) == 10
    assert len(pd.read_parquet(out_dir / "animal_adaptation_slopes.parquet")) == 5

    ok, issues = validate_custom_analysis_dir(out_dir, deriv)
    assert ok, f"Animal without target stim falsely flagged missing: {issues}"

    # Dropping M02 (an animal that DID receive stim!) from animal_adaptation_slopes MUST still fail!
    sl_pq = out_dir / "animal_adaptation_slopes.parquet"
    sl_csv = out_dir / "animal_adaptation_slopes.csv"
    sl_df = pd.read_parquet(sl_pq)
    sl_drop = sl_df.loc[sl_df["inference_unit_id"] != "M02"].copy()
    sl_drop.to_parquet(sl_pq, index=False)
    sl_drop.to_csv(sl_csv, index=False)
    mf_p = out_dir / "run_manifest.json"
    mf = json.loads(mf_p.read_text(encoding="utf-8"))
    mf["extra"]["output_fingerprints"]["animal_adaptation_slopes.parquet"] = full_sha256(sl_pq)
    mf["extra"]["output_fingerprints"]["animal_adaptation_slopes.csv"] = full_sha256(sl_csv)
    mf_p.write_text(json.dumps(mf, indent=2), encoding="utf-8")

    ok_bad, issues_bad = validate_custom_analysis_dir(out_dir, deriv)
    assert not ok_bad and any(i["code"] == "MISSING_PROTOCOL_ANIMAL_GROUPS" for i in issues_bad)


# ===========================================================================
# Round-8 External Audit Regressions (Agent Playbooks & Exit Validator)
# ===========================================================================
def test_r8_p2_whitespace_padded_event_name_matches_cleanly_and_empty_expected_labels_never_raises_index_error(
    locked_ephys_derivatives: Path, tmp_path: Path
) -> None:
    """Running `run_repeated_stim_adaptation` with `' stim '` after `'stim'` MUST normalize the event name
    and preserve all 24 trial rows; and if `expected_analysis_labels` is tampered to `[]`, validator MUST
    return an explicit diagnostic (`MISSING_ANALYSIS_LABELS`) instead of raising `IndexError`."""
    import json

    out_dir = tmp_path / "pb1_whitespace_ev"
    run_repeated_stim_adaptation(
        locked_ephys_derivatives,
        out_dir,
        event_name="stim",
        pre_s=3.0,
        post_s=3.0,
        baseline_start_s=-3.0,
        baseline_stop_s=0.0,
        response_start_s=0.0,
        response_stop_s=3.0,
    )
    assert len(pd.read_parquet(out_dir / "unit_trial_responses.parquet")) == 24

    # Re-run on the SAME directory with leading/trailing spaces `" stim "` -> MUST still produce 24 rows!
    run_repeated_stim_adaptation(
        locked_ephys_derivatives,
        out_dir,
        event_name=" stim ",
        pre_s=3.0,
        post_s=3.0,
        baseline_start_s=-3.0,
        baseline_stop_s=0.0,
        response_start_s=0.0,
        response_stop_s=3.0,
    )
    assert len(pd.read_parquet(out_dir / "unit_trial_responses.parquet")) == 24
    mf_p = out_dir / "run_manifest.json"
    mf = json.loads(mf_p.read_text(encoding="utf-8"))
    assert mf["config"]["event_name"] == "stim"
    ok, issues = validate_custom_analysis_dir(out_dir, locked_ephys_derivatives)
    assert ok, issues

    # Tamper expected_analysis_labels to empty list `[]` -> validator MUST return MISSING_ANALYSIS_LABELS (NO IndexError!)
    mf["extra"]["expected_analysis_labels"] = []
    mf_p.write_text(json.dumps(mf, indent=2), encoding="utf-8")
    ok_empty_lbl, issues_empty_lbl = validate_custom_analysis_dir(out_dir, locked_ephys_derivatives)
    assert not ok_empty_lbl
    assert any(i["code"] == "MISSING_ANALYSIS_LABELS" for i in issues_empty_lbl)


def test_r8_p2_sliding_window_short_tail_remnant_unifies_estimability_and_validator_blocks_finite_short_window_rates(
    locked_ephys_derivatives: Path, tmp_path: Path
) -> None:
    """On 15 s phases with 12 s windows and 75% min_valid_fraction (requiring >= 9.0 s valid duration),
    the trailing 3 s remnant windows (`estimable=False`) MUST emit NaN firing/burst rates (not divide by 3 s!),
    and exit validator MUST reject tampered finite rates on those 24 short unit-windows."""
    import json
    from ephysflow.provenance import full_sha256

    out_dir = tmp_path / "pb2_12s_75pct"
    run_phase_sliding_dynamics(
        locked_ephys_derivatives,
        out_dir,
        window_s=12.0,
        step_s=12.0,
        min_valid_fraction=0.75,
    )
    ok0, issues0 = validate_custom_analysis_dir(out_dir, locked_ephys_derivatives)
    assert ok0, f"Unified short-window sliding dynamics failed validator: {issues0}"

    ur_pq = out_dir / "unit_sliding_window_rates.parquet"
    ur_csv = out_dir / "unit_sliding_window_rates.csv"
    ur = pd.read_parquet(ur_pq)
    short_rows = ur.loc[np.isclose(ur["declared_duration_s"], 3.0)]
    full_rows = ur.loc[np.isclose(ur["declared_duration_s"], 12.0)]
    assert len(short_rows) == 24
    assert len(full_rows) == 24
    assert short_rows["firing_rate_hz"].isna().all(), "3 s tail windows (< 75% of 12 s) emitted finite firing_rate_hz!"
    assert short_rows["burst_rate_per_min"].isna().all()
    assert full_rows["firing_rate_hz"].notna().all()

    # Tamper the 24 short 3 s unit-windows to finite `n_spikes / valid_duration_s` and update hashes -> MUST FAIL validator!
    bad_ur = ur.copy()
    short_mask = np.isclose(bad_ur["declared_duration_s"], 3.0)
    bad_ur.loc[short_mask, "firing_rate_hz"] = bad_ur.loc[short_mask, "n_spikes"] / bad_ur.loc[short_mask, "valid_duration_s"]
    bad_ur.to_parquet(ur_pq, index=False)
    bad_ur.to_csv(ur_csv, index=False)
    mf_p = out_dir / "run_manifest.json"
    mf = json.loads(mf_p.read_text(encoding="utf-8"))
    mf["extra"]["output_fingerprints"]["unit_sliding_window_rates.parquet"] = full_sha256(ur_pq)
    mf["extra"]["output_fingerprints"]["unit_sliding_window_rates.csv"] = full_sha256(ur_csv)
    mf_p.write_text(json.dumps(mf, indent=2), encoding="utf-8")

    ok_bad, issues_bad = validate_custom_analysis_dir(out_dir, locked_ephys_derivatives)
    assert not ok_bad and any(i["code"] == "UNDEREXPOSED_SLIDING_WINDOW_FINITE_RATE" for i in issues_bad)


# ===========================================================================
# Round-9 External Audit Regressions (Agent Playbooks & Exit Validator)
# ===========================================================================
def test_r9_p1_phase_evoked_rejects_negative_and_inverted_windows_without_overwriting_and_validator_blocks_tampering(
    locked_ephys_derivatives: Path, tmp_path: Path
) -> None:
    """`run_region_lfp_coupling` MUST reject acausal `(-500, 0)` ms and inverted `(200, 0)` ms response windows
    before touching `output_dir`, preserving existing valid outputs; and `validate_custom_analysis_dir` MUST
    reject negative latencies, invalid `evoked_window_ms`, or zeroed observability even if rehashed."""
    import json
    import shutil
    from ephysflow.provenance import full_sha256

    out_dir = tmp_path / "pb3_causal_win"
    run_region_lfp_coupling(locked_ephys_derivatives, out_dir, evoked_window_ms=(0.0, 200.0))
    ok0, issues0 = validate_custom_analysis_dir(out_dir, locked_ephys_derivatives)
    assert ok0, issues0

    pe_pq = out_dir / "unit_phase_evoked_summary.parquet"
    mf_p = out_dir / "run_manifest.json"
    orig_pe_sha = full_sha256(pe_pq)
    orig_mf_sha = full_sha256(mf_p)

    for bad_win in ((-500.0, 0.0), (-50.0, 100.0), (200.0, 0.0), (50.0, 50.0), (float("nan"), 200.0)):
        with pytest.raises(ValueError, match="evoked_window_ms|0.0 <= start_ms < stop_ms"):
            run_region_lfp_coupling(locked_ephys_derivatives, out_dir, evoked_window_ms=bad_win)

    # Previous valid results and manifest MUST remain bit-for-bit untouched!
    assert full_sha256(pe_pq) == orig_pe_sha
    assert full_sha256(mf_p) == orig_mf_sha
    assert validate_custom_analysis_dir(out_dir, locked_ephys_derivatives)[0]

    # Adversarial validator test A: tamper manifest window to [-500, 0] and latency to -349.7 ms (rehashed)
    bad_a = tmp_path / "pb3_tamper_neg_lat"
    shutil.copytree(out_dir, bad_a)
    pe_a_pq = bad_a / "unit_phase_evoked_summary.parquet"
    pe_a_csv = bad_a / "unit_phase_evoked_summary.csv"
    df_a = pd.read_parquet(pe_a_pq)
    df_a["median_first_spike_latency_ms"] = -349.7
    df_a.to_parquet(pe_a_pq, index=False)
    df_a.to_csv(pe_a_csv, index=False)
    mf_a_p = bad_a / "run_manifest.json"
    mf_a = json.loads(mf_a_p.read_text(encoding="utf-8"))
    mf_a["config"]["evoked_window_ms"] = [-500.0, 0.0]
    mf_a["extra"]["output_fingerprints"]["unit_phase_evoked_summary.parquet"] = full_sha256(pe_a_pq)
    mf_a["extra"]["output_fingerprints"]["unit_phase_evoked_summary.csv"] = full_sha256(pe_a_csv)
    mf_a_p.write_text(json.dumps(mf_a, indent=2), encoding="utf-8")

    ok_a, issues_a = validate_custom_analysis_dir(bad_a, locked_ephys_derivatives)
    assert not ok_a and any(i["code"] == "INVALID_CAUSAL_EVOKED_WINDOW" for i in issues_a)

    # Adversarial validator test B: tamper all 12 units to n_observable_events=0 & NaN probability (rehashed)
    bad_b = tmp_path / "pb3_tamper_all_nan"
    shutil.copytree(out_dir, bad_b)
    pe_b_pq = bad_b / "unit_phase_evoked_summary.parquet"
    pe_b_csv = bad_b / "unit_phase_evoked_summary.csv"
    df_b = pd.read_parquet(pe_b_pq)
    df_b["n_observable_events"] = 0
    df_b["evoked_response_probability"] = np.nan
    df_b.to_parquet(pe_b_pq, index=False)
    df_b.to_csv(pe_b_csv, index=False)
    mf_b_p = bad_b / "run_manifest.json"
    mf_b = json.loads(mf_b_p.read_text(encoding="utf-8"))
    mf_b["extra"]["output_fingerprints"]["unit_phase_evoked_summary.parquet"] = full_sha256(pe_b_pq)
    mf_b["extra"]["output_fingerprints"]["unit_phase_evoked_summary.csv"] = full_sha256(pe_b_csv)
    mf_b_p.write_text(json.dumps(mf_b, indent=2), encoding="utf-8")

    ok_b, issues_b = validate_custom_analysis_dir(bad_b, locked_ephys_derivatives)
    assert not ok_b and any(i["code"] == "PHASE_EVOKED_OBSERVABILITY_MISMATCH" for i in issues_b)


def test_r9_p2_paired_design_with_stim_only_in_drug_arm_preserves_drug_group_name_and_passes_validator(
    tmp_path: Path,
) -> None:
    """In a 3-animal paired experiment (Vehicle + Drug) where ONLY Drug recordings have `stim` events,
    `animal_trial_trajectory` outputs 6 Drug rows and `first_vs_last_trial_paired` MUST preserve `group='Drug'`
    (NOT `'all'`), passing exit validation cleanly."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    proj_dir = tmp_path / "study_paired_one_arm_stim"

    sf = 10000.0
    dur_s = 25.0
    n = int(dur_s * sf)
    t_wf = np.linspace(-0.4, 0.8, 13)
    wf = (-135.0 * np.exp(-0.5 * (t_wf / 0.13) ** 2) + 42.0 * np.exp(-0.5 * ((t_wf - 0.32) / 0.17) ** 2)).astype(np.float32)

    for a_idx in range(3):
        for grp in ("Vehicle", "Drug"):
            rng = np.random.default_rng(1950 + a_idx * 10 + (0 if grp == "Vehicle" else 1))
            sig = rng.normal(0.0, 5.0, size=(n, 1)).astype(np.float32)
            for st in np.arange(0.4, dur_s - 0.4, 0.35):
                k = int(st * sf)
                sig[k : k + len(wf), 0] += wf
            np.save(raw_dir / f"P0{a_idx + 1}_{grp}.npy", sig)

    runner = CliRunner()
    assert runner.invoke(app, ["init", "--raw-dir", str(raw_dir), "--out", str(proj_dir), "--fs", "10000"]).exit_code == 0
    sheet_path = proj_dir / "experiment_sheet.xlsx"
    sheets = read_excel_workbook(sheet_path)
    recs = sheets["Recordings"]
    recs["group"] = ["Vehicle" if "Vehicle" in str(r) else "Drug" for r in recs["recording_id"]]
    recs["animal_id"] = [str(r).split("_")[0] for r in recs["recording_id"]]
    recs["wb_input_reference"] = "hardware_native"
    recs["lfp_input_reference"] = "hardware_native"
    sheets["Recordings"] = recs

    hw = sheets["Hardware"].set_index("key")
    hw.loc["experimental_design", "value"] = "paired"
    hw.loc["electrode_type", "value"] = "single"
    hw.loc["sorting_mode", "value"] = "per_channel"
    hw.loc["sorter_name", "value"] = "mock_threshold"
    hw.loc["spike_reference", "value"] = "none"
    sheets["Hardware"] = hw.reset_index()

    # Register two `stim` events ONLY for Drug recordings; Vehicle recordings receive NO `stim`!
    drug_rids = [rid for rid in recs["recording_id"].tolist() if "Drug" in str(rid)]
    sheets["Events"] = pd.DataFrame(
        [
            {"recording_id": rid, "event_id": f"{rid}_e{ti}", "event_name": "stim", "event_time_s": t_s}
            for rid in drug_rids
            for ti, t_s in ((1, "8.0"), (2, "18.0"))
        ]
    )
    write_excel_workbook(sheet_path, sheets)

    assert runner.invoke(app, ["precheck", str(proj_dir)]).exit_code == 0
    assert runner.invoke(app, ["upstream", str(proj_dir)]).exit_code == 0
    deriv = proj_dir / "derivatives"
    for rid in recs["recording_id"].tolist():
        lay = RecordingLayout(deriv, rid, sorting_mode="per_channel", sorter="mock_threshold")
        tpl = pd.read_csv(lay.review / "curation_overrides_template.csv", dtype=str, keep_default_na=False)
        tpl["decision"] = "retain"
        tpl["reviewer"] = "DrPairedDrugOnly"
        tpl.to_csv(lay.review / "curation_overrides.csv", index=False)
    assert runner.invoke(app, ["resume", str(proj_dir)]).exit_code == 0

    out_dir = tmp_path / "pb1_paired_drug_only"
    run_repeated_stim_adaptation(
        deriv,
        out_dir,
        event_name="stim",
        pre_s=3.0,
        post_s=3.0,
        baseline_start_s=-3.0,
        baseline_stop_s=0.0,
        response_start_s=0.0,
        response_stop_s=3.0,
    )
    traj = pd.read_parquet(out_dir / "animal_trial_trajectory.parquet")
    fl = pd.read_parquet(out_dir / "first_vs_last_trial_paired.parquet")
    assert len(traj) == 6
    assert set(traj["group"].astype(str)) == {"Drug"}
    assert list(fl["group"].astype(str)) == ["Drug"]
    assert int(fl.loc[0, "n_pairs"]) == 3

    ok, issues = validate_custom_analysis_dir(out_dir, deriv)
    assert ok, f"Paired single-arm stimulus output failed exit validation: {issues}"


# ===========================================================================
# Round-10 External Audit Regressions (Agent Playbooks & Exit Validator)
# ===========================================================================
def test_r10_p2_exact_50pct_60ms_of_120ms_exposure_boundary_agrees_between_playbook_and_validator(
    tmp_path: Path,
) -> None:
    """When a 120 ms causal response window [20.0, 20.12) s is clipped at recording end 20.06 s (exact 60 ms valid
    exposure), IEEE-754 float64 evaluates `(20.06 - 20.0) / 0.12 == 0.49999999999998934 < 0.5`.
    Both `run_region_lfp_coupling` and `validate_custom_analysis_dir` MUST share `has_sufficient_valid_duration`
    so all 12 units retain the exact-50% trial (`n_observable_events == 2`) and pass exit validation cleanly!"""
    from ephysflow.downstream import ExposureClock, has_sufficient_valid_duration, load_canonical_bundle

    # Confirm exact 17-digit IEEE-754 float64 reproduction cited by auditor (`0.49999999999998934`)
    exact_60ms = 20.06 - 20.0
    assert np.isclose(exact_60ms / 0.12, 0.49999999999998934, rtol=0.0, atol=1e-17)
    assert (exact_60ms / 0.12) < 0.5
    assert has_sufficient_valid_duration(exact_60ms, 0.12, 0.5) is True
    assert has_sufficient_valid_duration(0.059, 0.12, 0.5) is False

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    proj_dir = tmp_path / "study_60ms_of_120ms"

    sf = 10000.0
    dur_s = 20.08  # Subtracting the 20 ms sorting boundary seam guard leaves clean_interval_map stop = 20.06 s!
    n = int(round(dur_s * sf))  # Exact 200,800 frames -> clean analysis stop = 20.06 s (60 ms after t0 = 20.00 s)
    t = np.arange(n) / sf
    wf = (-125.0 * np.exp(-0.5 * ((np.linspace(-0.4, 0.8, 13)) / 0.14) ** 2) + 40.0 * np.exp(-0.5 * ((np.linspace(-0.4, 0.8, 13) - 0.32) / 0.18) ** 2)).astype(np.float32)

    for idx in range(6):
        grp = "Vehicle" if idx < 3 else "Drug"
        rng = np.random.default_rng(2100 + idx)
        sig = rng.normal(0.0, 6.0, size=(n, 2)).astype(np.float32)
        sig[:, 0] += (22.0 * np.sin(2.0 * np.pi * 6.0 * t)).astype(np.float32)
        sig[:, 1] += (18.0 * np.sin(2.0 * np.pi * 6.0 * t)).astype(np.float32)
        for st in [*np.arange(0.4, 19.7, 0.35), 20.02]:
            k = int(round(float(st) * sf))
            sig[k : k + len(wf), 0] += wf
            sig[k : k + len(wf), 1] += wf * 0.92
        np.save(raw_dir / f"M0{idx + 1}_{grp}.npy", sig)

    runner = CliRunner()
    assert runner.invoke(app, ["init", "--raw-dir", str(raw_dir), "--out", str(proj_dir), "--fs", "10000"]).exit_code == 0
    sheet_path = proj_dir / "experiment_sheet.xlsx"
    sheets = read_excel_workbook(sheet_path)
    recs = sheets["Recordings"]
    recs["group"] = ["Vehicle" if "Vehicle" in str(r) else "Drug" for r in recs["recording_id"]]
    recs["animal_id"] = [str(r).split("_")[0] for r in recs["recording_id"]]
    recs["wb_input_reference"] = "hardware_native"
    recs["lfp_input_reference"] = "hardware_native"
    sheets["Recordings"] = recs

    hw = sheets["Hardware"].set_index("key")
    hw.loc["experimental_design", "value"] = "independent"
    hw.loc["electrode_type", "value"] = "microwire"
    hw.loc["sorting_mode", "value"] = "per_channel"
    hw.loc["sorter_name", "value"] = "mock_threshold"
    hw.loc["spike_reference", "value"] = "none"
    sheets["Hardware"] = hw.reset_index()

    sheets["Events"] = pd.DataFrame(
        [
            {"recording_id": rid, "event_id": f"{rid}_e{ti}", "event_name": "stim", "event_time_s": ts}
            for rid in recs["recording_id"]
            for ti, ts in ((1, "8.0"), (2, "20.0"))
        ]
    )
    write_excel_workbook(sheet_path, sheets)

    assert runner.invoke(app, ["precheck", str(proj_dir)]).exit_code == 0
    assert runner.invoke(app, ["upstream", str(proj_dir)]).exit_code == 0
    deriv = proj_dir / "derivatives"
    for rid in recs["recording_id"].tolist():
        lay = RecordingLayout(deriv, rid, sorting_mode="per_channel", sorter="mock_threshold")
        tpl = pd.read_csv(lay.review / "curation_overrides_template.csv", dtype=str, keep_default_na=False)
        tpl["decision"] = "retain"
        tpl["reviewer"] = "DrBoundary50Pct"
        tpl.to_csv(lay.review / "curation_overrides.csv", index=False)
    assert runner.invoke(app, ["resume", str(proj_dir)]).exit_code == 0

    # Confirm actual locked ExposureClock valid_duration on [20.0, 20.12] gives ratio 0.49999999999998934 (< 0.5)
    bnd = load_canonical_bundle(deriv, verify_hashes=True)
    rid0 = bnd.recording_ids[0]
    uk0 = next(iter(bnd.unit_spike_trains(rid0).keys()))
    mk0 = str(bnd.curated_units(rid0).set_index("unit_key").loc[uk0, "mask_key"])
    vd0 = ExposureClock.from_bundle(bnd, rid0, domain="WBC").valid_duration(20.0, 20.12, mask_key=mk0)
    assert np.isclose(vd0 / 0.12, 0.49999999999998934, rtol=0.0, atol=1e-16)
    assert (vd0 / 0.12) < 0.5

    out_dir = tmp_path / "pb3_exact_50pct"
    run_region_lfp_coupling(deriv, out_dir, event_name="stim", evoked_window_ms=(0.0, 120.0))
    pe_df = pd.read_parquet(out_dir / "unit_phase_evoked_summary.parquet")
    assert len(pe_df) == 12
    assert (pe_df["n_observable_events"] == 2).all()

    ok, issues = validate_custom_analysis_dir(out_dir, deriv)
    assert ok, f"Exact 50% valid-duration boundary caused playbook/validator mismatch: {issues}"


def test_r10_p2_validator_rejects_incompatible_1_third_and_tampered_response_probabilities_from_locked_spikes(
    locked_ephys_derivatives: Path, tmp_path: Path
) -> None:
    """With 2 observable stimuli per unit (`n_observable_events == 2`), unit response probability can only be
    0.0, 0.5, or 1.0 — and MUST match the true response count recomputed from locked spike trains & response window!
    Tampering `evoked_response_probability` to `1/3` (or flipping it to an untrue 0.0/0.5/1.0, or tampering
    `animal_phase_evoked_summary`) and updating Parquet/CSV + run_manifest SHA-256 MUST fail exit validation."""
    import json
    import shutil
    from ephysflow.provenance import full_sha256

    base_out = tmp_path / "pb3_prob_base"
    run_region_lfp_coupling(locked_ephys_derivatives, base_out, event_name="stim", evoked_window_ms=(0.0, 200.0))
    ok0, issues0 = validate_custom_analysis_dir(base_out, locked_ephys_derivatives)
    assert ok0, issues0
    pe_orig = pd.read_parquet(base_out / "unit_phase_evoked_summary.parquet")
    assert (pe_orig["n_observable_events"] == 2).all()

    # Case A (exact auditor reproduction): set unit evoked_response_probability to 1/3 and rehash
    bad_third = tmp_path / "pb3_prob_one_third"
    shutil.copytree(base_out, bad_third)
    u_pq = bad_third / "unit_phase_evoked_summary.parquet"
    u_csv = bad_third / "unit_phase_evoked_summary.csv"
    u_df = pd.read_parquet(u_pq)
    u_df["evoked_response_probability"] = 1.0 / 3.0
    u_df.to_parquet(u_pq, index=False)
    u_df.to_csv(u_csv, index=False)
    mf_p = bad_third / "run_manifest.json"
    mf = json.loads(mf_p.read_text(encoding="utf-8"))
    mf["extra"]["output_fingerprints"]["unit_phase_evoked_summary.parquet"] = full_sha256(u_pq)
    mf["extra"]["output_fingerprints"]["unit_phase_evoked_summary.csv"] = full_sha256(u_csv)
    mf_p.write_text(json.dumps(mf, indent=2), encoding="utf-8")

    ok_a, issues_a = validate_custom_analysis_dir(bad_third, locked_ephys_derivatives)
    assert not ok_a and any(i["code"] == "PHASE_EVOKED_RESPONSE_MISMATCH" for i in issues_a)

    # Case B (integer-compatible but counterfactual probability vs locked spikes): flip p -> 0.5 if p != 0.5 else 1.0
    bad_flip = tmp_path / "pb3_prob_counterfactual_half"
    shutil.copytree(base_out, bad_flip)
    uf_pq = bad_flip / "unit_phase_evoked_summary.parquet"
    uf_csv = bad_flip / "unit_phase_evoked_summary.csv"
    uf_df = pd.read_parquet(uf_pq)
    uf_df["evoked_response_probability"] = [
        0.5 if not np.isclose(float(p), 0.5) else 1.0 for p in uf_df["evoked_response_probability"]
    ]
    uf_df.to_parquet(uf_pq, index=False)
    uf_df.to_csv(uf_csv, index=False)
    mff_p = bad_flip / "run_manifest.json"
    mff = json.loads(mff_p.read_text(encoding="utf-8"))
    mff["extra"]["output_fingerprints"]["unit_phase_evoked_summary.parquet"] = full_sha256(uf_pq)
    mff["extra"]["output_fingerprints"]["unit_phase_evoked_summary.csv"] = full_sha256(uf_csv)
    mff_p.write_text(json.dumps(mff, indent=2), encoding="utf-8")

    ok_b, issues_b = validate_custom_analysis_dir(bad_flip, locked_ephys_derivatives)
    assert not ok_b and any(i["code"] == "PHASE_EVOKED_RESPONSE_MISMATCH" for i in issues_b)

    # Case C: tamper animal_phase_evoked_summary evoked_response_probability to 1/3 and rehash
    bad_anim = tmp_path / "pb3_anim_prob_one_third"
    shutil.copytree(base_out, bad_anim)
    a_pq = bad_anim / "animal_phase_evoked_summary.parquet"
    a_csv = bad_anim / "animal_phase_evoked_summary.csv"
    a_df = pd.read_parquet(a_pq)
    a_df["evoked_response_probability"] = 1.0 / 3.0
    a_df.to_parquet(a_pq, index=False)
    a_df.to_csv(a_csv, index=False)
    mfa_p = bad_anim / "run_manifest.json"
    mfa = json.loads(mfa_p.read_text(encoding="utf-8"))
    mfa["extra"]["output_fingerprints"]["animal_phase_evoked_summary.parquet"] = full_sha256(a_pq)
    mfa["extra"]["output_fingerprints"]["animal_phase_evoked_summary.csv"] = full_sha256(a_csv)
    mfa_p.write_text(json.dumps(mfa, indent=2), encoding="utf-8")

    ok_c, issues_c = validate_custom_analysis_dir(bad_anim, locked_ephys_derivatives)
    assert not ok_c and any(i["code"] == "PHASE_EVOKED_RESPONSE_MISMATCH" for i in issues_c)


# ===========================================================================
# Round-11 External Audit Regressions (Agent Playbooks & Exit Validator)
# ===========================================================================
def test_r11_p1_heterogeneous_2unit_modulation_index_8to2_and_0to2_passes_validator_and_catches_tampering(
    tmp_path: Path,
) -> None:
    """Within each recording, Unit 0 fires 8 -> 2 Hz (modulation_index = -0.6) and Unit 1 fires 0 -> 2 Hz
    (modulation_index = +1.0). `SubjectInferenceEngine.aggregate_to_inference_units` averages the two unit indices
    to +0.2 (whereas post-averaging rates 4 -> 2 Hz would yield -1/3).
    Untouched `run_repeated_stim_adaptation` output MUST pass `validate_custom_analysis_dir`, and tampering
    animal `modulation_index` to `-1/3` MUST fail with `RATE_ARITHMETIC_MISMATCH`!"""
    import json
    import shutil
    from ephysflow.provenance import full_sha256

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    proj_dir = tmp_path / "study_hetero_mi"

    sf = 10000.0
    dur_s = 25.0
    n = int(dur_s * sf)
    t_wf = np.linspace(-0.4, 0.8, 13)
    wf = (-155.0 * np.exp(-0.5 * (t_wf / 0.13) ** 2) + 46.0 * np.exp(-0.5 * ((t_wf - 0.32) / 0.17) ** 2)).astype(np.float32)

    bg_spikes = [
        float(t)
        for t in np.arange(0.5, 24.5, 0.28)
        if not (6.5 <= float(t) <= 9.5 or 16.5 <= float(t) <= 19.5)
    ]
    ch0_ev_offsets = [-0.90, -0.80, -0.70, -0.60, -0.50, -0.40, -0.30, -0.20, 0.25, 0.65]  # 8 -> 2 Hz in [-1,0)/[0,1)
    ch1_ev_offsets = [0.25, 0.65]  # 0 -> 2 Hz in [-1,0)/[0,1)

    for idx in range(6):
        grp = "Vehicle" if idx < 3 else "Drug"
        rng = np.random.default_rng(2200 + idx)
        sig = rng.normal(0.0, 3.0, size=(n, 2)).astype(np.float32)
        for st in bg_spikes:
            k = int(round(st * sf))
            sig[k : k + len(wf), 0] += wf
            sig[k : k + len(wf), 1] += wf
        for t0 in (8.0, 18.0):
            for off0 in ch0_ev_offsets:
                k0 = int(round((t0 + off0) * sf))
                sig[k0 : k0 + len(wf), 0] += wf
            for off1 in ch1_ev_offsets:
                k1 = int(round((t0 + off1) * sf))
                sig[k1 : k1 + len(wf), 1] += wf
        np.save(raw_dir / f"M0{idx + 1}_{grp}.npy", sig)

    runner = CliRunner()
    assert runner.invoke(app, ["init", "--raw-dir", str(raw_dir), "--out", str(proj_dir), "--fs", "10000"]).exit_code == 0
    sheet_path = proj_dir / "experiment_sheet.xlsx"
    sheets = read_excel_workbook(sheet_path)
    recs = sheets["Recordings"]
    recs["group"] = ["Vehicle" if "Vehicle" in str(r) else "Drug" for r in recs["recording_id"]]
    recs["animal_id"] = [str(r).split("_")[0] for r in recs["recording_id"]]
    recs["wb_input_reference"] = "hardware_native"
    recs["lfp_input_reference"] = "hardware_native"
    sheets["Recordings"] = recs

    hw = sheets["Hardware"].set_index("key")
    hw.loc["experimental_design", "value"] = "independent"
    hw.loc["electrode_type", "value"] = "microwire"
    hw.loc["sorting_mode", "value"] = "per_channel"
    hw.loc["sorter_name", "value"] = "mock_threshold"
    hw.loc["spike_reference", "value"] = "none"
    sheets["Hardware"] = hw.reset_index()

    sheets["Events"] = pd.DataFrame(
        [
            {"recording_id": rid, "event_id": f"{rid}_e{ti}", "event_name": "stim", "event_time_s": ts}
            for rid in recs["recording_id"]
            for ti, ts in ((1, "8.0"), (2, "18.0"))
        ]
    )
    write_excel_workbook(sheet_path, sheets)

    assert runner.invoke(app, ["precheck", str(proj_dir)]).exit_code == 0
    assert runner.invoke(app, ["upstream", str(proj_dir)]).exit_code == 0
    deriv = proj_dir / "derivatives"
    for rid in recs["recording_id"].tolist():
        lay = RecordingLayout(deriv, rid, sorting_mode="per_channel", sorter="mock_threshold")
        tpl = pd.read_csv(lay.review / "curation_overrides_template.csv", dtype=str, keep_default_na=False)
        tpl["decision"] = "retain"
        tpl["reviewer"] = "DrHeteroMI"
        tpl.to_csv(lay.review / "curation_overrides.csv", index=False)
    assert runner.invoke(app, ["resume", str(proj_dir)]).exit_code == 0

    out_dir = tmp_path / "pb1_hetero_mi"
    run_repeated_stim_adaptation(
        deriv,
        out_dir,
        event_name="stim",
        pre_s=1.0,
        post_s=1.0,
        baseline_start_s=-1.0,
        baseline_stop_s=0.0,
        response_start_s=0.0,
        response_stop_s=1.0,
    )
    anim_tr = pd.read_parquet(out_dir / "animal_trial_trajectory.parquet")
    assert np.allclose(anim_tr["baseline_rate_hz"].to_numpy(float), 4.0, atol=1e-2)
    assert np.allclose(anim_tr["response_rate_hz"].to_numpy(float), 2.0, atol=1e-2)
    assert np.allclose(anim_tr["delta_rate_hz"].to_numpy(float), -2.0, atol=1e-2)
    assert np.allclose(anim_tr["modulation_index"].to_numpy(float), 0.2, atol=1e-2)

    ok, issues = validate_custom_analysis_dir(out_dir, deriv)
    assert ok, f"Official validator falsely rejected untouched 8->2 / 0->2 Hz animal modulation_index=0.2: {issues}"

    # Tampering animal modulation_index to -1/3 (post-mean ratio) and rehashing MUST fail validator!
    bad_mi_dir = tmp_path / "pb1_tamper_minus_third"
    shutil.copytree(out_dir, bad_mi_dir)
    at_pq = bad_mi_dir / "animal_trial_trajectory.parquet"
    at_csv = bad_mi_dir / "animal_trial_trajectory.csv"
    at_df = pd.read_parquet(at_pq)
    at_df["modulation_index"] = -1.0 / 3.0
    at_df.to_parquet(at_pq, index=False)
    at_df.to_csv(at_csv, index=False)
    mf_p = bad_mi_dir / "run_manifest.json"
    mf = json.loads(mf_p.read_text(encoding="utf-8"))
    mf["extra"]["output_fingerprints"]["animal_trial_trajectory.parquet"] = full_sha256(at_pq)
    mf["extra"]["output_fingerprints"]["animal_trial_trajectory.csv"] = full_sha256(at_csv)
    mf_p.write_text(json.dumps(mf, indent=2), encoding="utf-8")

    ok_bad, issues_bad = validate_custom_analysis_dir(bad_mi_dir, deriv)
    assert not ok_bad and any(i["code"] == "RATE_ARITHMETIC_MISMATCH" for i in issues_bad)


def test_r11_p1_phase_evoked_validator_rejects_bogus_event_name_half_dropped_units_and_tested_nan_pvalue(
    locked_ephys_derivatives: Path, tmp_path: Path
) -> None:
    """Exit validator MUST reject:
    (a) changing all 12 unit rows' `event_name` to nonexistent `'session_marker'` (even when rehashed);
    (b) keeping only half the curated units per recording (6 of 12 rows, even when rehashed);
    (c) marking a zero-variance `p_value=NaN` row in `phase_evoked_statistics` as `test_status='tested'`!"""
    import json
    import shutil
    from ephysflow.provenance import full_sha256

    base_out = tmp_path / "pb3_grid_base"
    run_region_lfp_coupling(locked_ephys_derivatives, base_out)
    ok0, issues0 = validate_custom_analysis_dir(base_out, locked_ephys_derivatives)
    assert ok0, issues0

    # Verify P2-5 on actual exported phase_evoked_statistics (all 6 animals have constant response probability -> zero variance!)
    pe_stats = pd.read_parquet(base_out / "phase_evoked_statistics.parquet")
    if pe_stats["p_value"].isna().any():
        assert (pe_stats.loc[pe_stats["p_value"].isna(), "test_status"] == "not_estimable_zero_variance").all()

    # (a) Replace event_name on all 12 unit rows with nonexistent 'session_marker' and rehash -> MUST FAIL!
    bad_ev = tmp_path / "pb3_bogus_session_marker"
    shutil.copytree(base_out, bad_ev)
    u_pq = bad_ev / "unit_phase_evoked_summary.parquet"
    u_csv = bad_ev / "unit_phase_evoked_summary.csv"
    u_df = pd.read_parquet(u_pq)
    assert len(u_df) == 12
    u_df["event_name"] = "session_marker"
    u_df.to_parquet(u_pq, index=False)
    u_df.to_csv(u_csv, index=False)
    mf_p = bad_ev / "run_manifest.json"
    mf = json.loads(mf_p.read_text(encoding="utf-8"))
    mf["extra"]["output_fingerprints"]["unit_phase_evoked_summary.parquet"] = full_sha256(u_pq)
    mf["extra"]["output_fingerprints"]["unit_phase_evoked_summary.csv"] = full_sha256(u_csv)
    mf_p.write_text(json.dumps(mf, indent=2), encoding="utf-8")

    ok_ev, issues_ev = validate_custom_analysis_dir(bad_ev, locked_ephys_derivatives)
    codes_ev = {i["code"] for i in issues_ev}
    assert not ok_ev, "Validator accepted nonexistent event_name='session_marker' on all 12 units!"
    assert "EVENT_ATTRIBUTION_MISMATCH" in codes_ev and "SILENT_UNITS_DROPPED" in codes_ev

    # (b) Keep only half the units in every recording (1 of 2 units -> 6 rows) and rehash -> MUST FAIL!
    bad_half = tmp_path / "pb3_half_units"
    shutil.copytree(base_out, bad_half)
    h_pq = bad_half / "unit_phase_evoked_summary.parquet"
    h_csv = bad_half / "unit_phase_evoked_summary.csv"
    h_df = pd.read_parquet(h_pq).groupby("recording_id", as_index=False, sort=False).head(1).copy()
    assert len(h_df) == 6
    h_df.to_parquet(h_pq, index=False)
    h_df.to_csv(h_csv, index=False)
    mfh_p = bad_half / "run_manifest.json"
    mfh = json.loads(mfh_p.read_text(encoding="utf-8"))
    mfh["extra"]["output_fingerprints"]["unit_phase_evoked_summary.parquet"] = full_sha256(h_pq)
    mfh["extra"]["output_fingerprints"]["unit_phase_evoked_summary.csv"] = full_sha256(h_csv)
    mfh_p.write_text(json.dumps(mfh, indent=2), encoding="utf-8")

    ok_h, issues_h = validate_custom_analysis_dir(bad_half, locked_ephys_derivatives)
    assert not ok_h and any(i["code"] == "SILENT_UNITS_DROPPED" for i in issues_h)

    # (c) Tamper phase_evoked_statistics to test_status='tested' with p_value=NaN and rehash -> MUST FAIL!
    bad_st = tmp_path / "pb3_tested_nan_p"
    shutil.copytree(base_out, bad_st)
    s_pq = bad_st / "phase_evoked_statistics.parquet"
    s_csv = bad_st / "phase_evoked_statistics.csv"
    s_df = pd.read_parquet(s_pq)
    s_df["p_value"] = np.nan
    s_df["fdr_q_value"] = np.nan
    s_df["test_status"] = "tested"
    s_df.to_parquet(s_pq, index=False)
    s_df.to_csv(s_csv, index=False)
    mfs_p = bad_st / "run_manifest.json"
    mfs = json.loads(mfs_p.read_text(encoding="utf-8"))
    mfs["extra"]["output_fingerprints"]["phase_evoked_statistics.parquet"] = full_sha256(s_pq)
    mfs["extra"]["output_fingerprints"]["phase_evoked_statistics.csv"] = full_sha256(s_csv)
    mfs_p.write_text(json.dumps(mfs, indent=2), encoding="utf-8")

    ok_st, issues_st = validate_custom_analysis_dir(bad_st, locked_ephys_derivatives)
    assert not ok_st and any(i["code"] == "TESTED_ROW_MISSING_P_VALUE" for i in issues_st)


def test_r11_p2_invalid_min_valid_fraction_50_rejected_without_overwriting_and_blocked_by_validator(
    locked_ephys_derivatives: Path, tmp_path: Path
) -> None:
    """Passing `--min-valid-fraction 50` (or negative / >1 / NaN / inf) MUST raise ValueError before opening
    the output transaction, preserving previous valid 2-event outputs bit-for-bit; and tampering `run_manifest.json`
    `min_valid_fraction` to 50 MUST fail `validate_custom_analysis_dir` with `INVALID_MIN_VALID_FRACTION`."""
    import json
    import shutil
    from ephysflow.provenance import full_sha256
    from playbooks.region_coupling_phase_evoked import main as pb3_main

    out_dir = tmp_path / "pb3_mvf_guard"
    run_region_lfp_coupling(locked_ephys_derivatives, out_dir, event_name="stim", min_valid_fraction=0.5)
    pe_pq = out_dir / "unit_phase_evoked_summary.parquet"
    mf_p = out_dir / "run_manifest.json"
    orig_pe_sha = full_sha256(pe_pq)
    orig_mf_sha = full_sha256(mf_p)
    assert (pd.read_parquet(pe_pq)["n_observable_events"] == 2).all()
    assert validate_custom_analysis_dir(out_dir, locked_ephys_derivatives)[0]

    for bad_mvf in (50, 50.0, 1.01, -0.01, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="min_valid_fraction"):
            run_region_lfp_coupling(locked_ephys_derivatives, out_dir, event_name="stim", min_valid_fraction=bad_mvf)
        with pytest.raises(ValueError, match="min_valid_fraction"):
            run_phase_sliding_dynamics(locked_ephys_derivatives, tmp_path / "pb2_never", min_valid_fraction=bad_mvf)

    with pytest.raises(ValueError, match="min_valid_fraction"):
        pb3_main(
            [
                "--derivatives", str(locked_ephys_derivatives),
                "--output-dir", str(out_dir),
                "--event-name", "stim",
                "--min-valid-fraction", "50",
            ]
        )

    # Previous valid results (12 units x 2 observable events) MUST remain bit-for-bit untouched!
    assert full_sha256(pe_pq) == orig_pe_sha
    assert full_sha256(mf_p) == orig_mf_sha
    assert (pd.read_parquet(pe_pq)["n_observable_events"] == 2).all()
    assert validate_custom_analysis_dir(out_dir, locked_ephys_derivatives)[0]

    # Tampering run_manifest.json min_valid_fraction=50 MUST fail validator gracefully without crashing
    tampered = tmp_path / "pb3_tampered_mvf50"
    shutil.copytree(out_dir, tampered)
    tmf_p = tampered / "run_manifest.json"
    tmf = json.loads(tmf_p.read_text(encoding="utf-8"))
    tmf["config"]["min_valid_fraction"] = 50
    tmf_p.write_text(json.dumps(tmf, indent=2), encoding="utf-8")

    ok_t, issues_t = validate_custom_analysis_dir(tampered, locked_ephys_derivatives)
    assert not ok_t and any(i["code"] == "INVALID_MIN_VALID_FRACTION" for i in issues_t)


# ===========================================================================
# Round-12 External Audit Regressions (Agent Playbooks & Exit Validator)
# ===========================================================================
def test_r12_p1_p2_validator_blocks_forged_significant_phase_evoked_stats_and_tampered_animal_mod_depth(
    locked_ephys_derivatives: Path, tmp_path: Path
) -> None:
    """(a) P1: When 2 groups of 3 animals have constant response probabilities (`not_estimable_zero_variance`),
    forging `phase_evoked_statistics` to `test_status='tested', p_value=0.0001, fdr_q_value=0.0001` (syncing
    Parquet/CSV and `run_manifest.json` SHA-256) MUST fail exit validation with `INFERENTIAL_STATISTICS_MISMATCH`!
    (b) P2: Changing unestimable (NaN) `phase_modulation_depth_prob` on `animal_phase_evoked_summary` to `123`
    (syncing Parquet/CSV and `run_manifest.json` SHA-256) MUST fail exit validation with `PHASE_EVOKED_RESPONSE_MISMATCH`!"""
    import json
    import shutil
    from ephysflow.provenance import full_sha256

    base_out = tmp_path / "pb3_r12_base"
    run_region_lfp_coupling(locked_ephys_derivatives, base_out, event_name="stim")
    ok0, issues0 = validate_custom_analysis_dir(base_out, locked_ephys_derivatives)
    assert ok0, issues0

    st_orig = pd.read_parquet(base_out / "phase_evoked_statistics.parquet")
    assert (st_orig["test_status"] == "not_estimable_zero_variance").all()

    # (a) Forge not_estimable_zero_variance -> tested, p=q=0.0001 and update hashes -> MUST FAIL!
    forged_st = tmp_path / "pb3_forged_p0001"
    shutil.copytree(base_out, forged_st)
    s_pq = forged_st / "phase_evoked_statistics.parquet"
    s_csv = forged_st / "phase_evoked_statistics.csv"
    s_df = pd.read_parquet(s_pq)
    s_df["test_status"] = "tested"
    s_df["p_value"] = 0.0001
    s_df["fdr_q_value"] = 0.0001
    s_df.to_parquet(s_pq, index=False)
    s_df.to_csv(s_csv, index=False)
    mfs_p = forged_st / "run_manifest.json"
    mfs = json.loads(mfs_p.read_text(encoding="utf-8"))
    mfs["extra"]["output_fingerprints"]["phase_evoked_statistics.parquet"] = full_sha256(s_pq)
    mfs["extra"]["output_fingerprints"]["phase_evoked_statistics.csv"] = full_sha256(s_csv)
    mfs_p.write_text(json.dumps(mfs, indent=2), encoding="utf-8")

    ok_a, issues_a = validate_custom_analysis_dir(forged_st, locked_ephys_derivatives)
    assert not ok_a and any(i["code"] == "INFERENTIAL_STATISTICS_MISMATCH" for i in issues_a)

    # (b) Tamper animal_phase_evoked_summary phase_modulation_depth_prob -> 123 and update hashes -> MUST FAIL!
    forged_md = tmp_path / "pb3_forged_anim_md123"
    shutil.copytree(base_out, forged_md)
    a_pq = forged_md / "animal_phase_evoked_summary.parquet"
    a_csv = forged_md / "animal_phase_evoked_summary.csv"
    a_df = pd.read_parquet(a_pq)
    a_df["phase_modulation_depth_prob"] = 123.0
    a_df.to_parquet(a_pq, index=False)
    a_df.to_csv(a_csv, index=False)
    mfa_p = forged_md / "run_manifest.json"
    mfa = json.loads(mfa_p.read_text(encoding="utf-8"))
    mfa["extra"]["output_fingerprints"]["animal_phase_evoked_summary.parquet"] = full_sha256(a_pq)
    mfa["extra"]["output_fingerprints"]["animal_phase_evoked_summary.csv"] = full_sha256(a_csv)
    mfa_p.write_text(json.dumps(mfa, indent=2), encoding="utf-8")

    ok_b, issues_b = validate_custom_analysis_dir(forged_md, locked_ephys_derivatives)
    assert not ok_b and any(i["code"] == "PHASE_EVOKED_RESPONSE_MISMATCH" for i in issues_b)


def test_r12_p1_p2_sliding_dynamics_min_valid_fraction_zero_retains_120_rates_and_rejects_nonfinite_step(
    locked_ephys_derivatives: Path, tmp_path: Path
) -> None:
    """(a) P1: `run_phase_sliding_dynamics` with `window_s=3.0, step_s=3.0, min_valid_fraction=0.0` MUST retain all
    120 finite `firing_rate_hz` values (2.98..3.00 s valid exposure, 1,008 spikes) and pass validation; wiping
    observable `firing_rate_hz` values to NaN MUST fail validation with `OBSERVABLE_WINDOW_NAN_RATE`!
    (b) P2: Passing `step_s=NaN` or `step_s=inf` MUST raise ValueError before touching existing valid outputs!"""
    import json
    import shutil
    from ephysflow.provenance import full_sha256

    out_dir = tmp_path / "pb2_mvf_zero_120"
    run_phase_sliding_dynamics(
        locked_ephys_derivatives,
        out_dir,
        window_s=3.0,
        step_s=3.0,
        min_valid_fraction=0.0,
    )
    ur_pq = out_dir / "unit_sliding_window_rates.parquet"
    mf_p = out_dir / "run_manifest.json"
    ur = pd.read_parquet(ur_pq)
    assert len(ur) == 120
    assert int(ur["n_spikes"].sum()) == 1008
    assert ur["firing_rate_hz"].notna().all(), "min_valid_fraction=0.0 wiped observable sliding-window rates to NaN!"
    ok0, issues0 = validate_custom_analysis_dir(out_dir, locked_ephys_derivatives)
    assert ok0, issues0

    orig_ur_sha = full_sha256(ur_pq)
    orig_mf_sha = full_sha256(mf_p)

    # Non-finite step_s / window_s MUST fail before staged_output_transaction, preserving all 120 valid rows!
    for bad_step in (float("nan"), float("inf"), -float("inf")):
        with pytest.raises(ValueError, match="step_s"):
            run_phase_sliding_dynamics(locked_ephys_derivatives, out_dir, window_s=3.0, step_s=bad_step)
    for bad_win in (float("nan"), float("inf")):
        with pytest.raises(ValueError, match="window_s"):
            run_phase_sliding_dynamics(locked_ephys_derivatives, out_dir, window_s=bad_win, step_s=3.0)

    assert full_sha256(ur_pq) == orig_ur_sha
    assert full_sha256(mf_p) == orig_mf_sha

    # Wiping observable firing_rate_hz to NaN and rehashing MUST fail validator with OBSERVABLE_WINDOW_NAN_RATE!
    wiped_dir = tmp_path / "pb2_wiped_nan_rates"
    shutil.copytree(out_dir, wiped_dir)
    w_pq = wiped_dir / "unit_sliding_window_rates.parquet"
    w_csv = wiped_dir / "unit_sliding_window_rates.csv"
    w_df = pd.read_parquet(w_pq)
    w_df["firing_rate_hz"] = np.nan
    w_df.to_parquet(w_pq, index=False)
    w_df.to_csv(w_csv, index=False)
    wm_p = wiped_dir / "run_manifest.json"
    wm = json.loads(wm_p.read_text(encoding="utf-8"))
    wm["extra"]["output_fingerprints"]["unit_sliding_window_rates.parquet"] = full_sha256(w_pq)
    wm["extra"]["output_fingerprints"]["unit_sliding_window_rates.csv"] = full_sha256(w_csv)
    wm_p.write_text(json.dumps(wm, indent=2), encoding="utf-8")

    ok_w, issues_w = validate_custom_analysis_dir(wiped_dir, locked_ephys_derivatives)
    assert not ok_w and any(i["code"] == "OBSERVABLE_WINDOW_NAN_RATE" for i in issues_w)


# ===========================================================================
# Round-13 External Audit Regressions (Agent Playbooks & Exit Validator)
# ===========================================================================
def test_r13_p1_p2_flat_unit_responses_zero_slopes_leading_zero_ids_validate_and_forged_animal_slopes_fail(
    tmp_path: Path,
) -> None:
    """Raw recordings -> locked bundle -> repeated-stim export where every unit's two stimulus responses are
    identical, with animal IDs "001".."006":
    (1) all animal adaptation slopes are EXACTLY 0.0, the slope group test is `not_estimable_zero_variance`
        (never p = q = 0.00206, g = -14.37), and the untouched export passes the validator despite the
        leading-zero IDs (CSV twins read back as strings);
    (2) forging the animal slopes (-0.667 vs +1.333 Hz/trial) plus matching statistics and SHA-256 while keeping
        every unit trial row MUST fail with `ADAPTATION_SLOPE_MISMATCH` and `INFERENTIAL_STATISTICS_MISMATCH`."""
    import json
    import shutil

    from ephysflow.contracts import read_table
    from ephysflow.downstream import SubjectInferenceEngine, load_canonical_bundle
    from ephysflow.provenance import full_sha256

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    proj_dir = tmp_path / "study_flat_slopes"

    sf = 10000.0
    dur_s = 30.0
    n = int(dur_s * sf)
    t_wf = np.linspace(-0.4, 0.8, 13)
    wf = (-150.0 * np.exp(-0.5 * (t_wf / 0.13) ** 2) + 45.0 * np.exp(-0.5 * ((t_wf - 0.32) / 0.17) ** 2)).astype(np.float32)
    # 10 s-periodic spike pattern: windows [t0-3, t0+3) around t0 = 8 s and 18 s contain identical spikes,
    # so every unit's per-trial baseline/response/delta is identical across both stimuli (flat trajectory).
    base_pattern = np.arange(0.45, 10.0, 0.3)
    drug_extra = np.array([8.52, 9.13, 9.74])  # extra response-window spikes -> different group mean deltas
    for idx in range(6):
        grp = "Vehicle" if idx < 3 else "Drug"
        rng = np.random.default_rng(1300 + idx)
        sig = rng.normal(0.0, 4.0, size=(n, 2)).astype(np.float32)
        pat = np.sort(np.concatenate([base_pattern, drug_extra])) if grp == "Drug" else base_pattern
        for j in range(3):
            for p_s in pat:
                st = float(p_s) + 10.0 * j
                if st >= dur_s - 0.01:
                    continue
                k = int(round(st * sf))
                sig[k : k + len(wf), 0] += wf
                sig[k : k + len(wf), 1] += wf * 0.9
        np.save(raw_dir / f"{idx + 1:03d}_{grp}.npy", sig)

    runner = CliRunner()
    assert runner.invoke(app, ["init", "--raw-dir", str(raw_dir), "--out", str(proj_dir), "--fs", "10000"]).exit_code == 0
    sheet_path = proj_dir / "experiment_sheet.xlsx"
    sheets = read_excel_workbook(sheet_path)
    recs = sheets["Recordings"]
    recs["group"] = ["Vehicle" if "Vehicle" in str(r) else "Drug" for r in recs["recording_id"]]
    recs["animal_id"] = [str(r).split("_")[0] for r in recs["recording_id"]]
    recs["wb_input_reference"] = "hardware_native"
    recs["lfp_input_reference"] = "hardware_native"
    sheets["Recordings"] = recs
    hw = sheets["Hardware"].set_index("key")
    hw.loc["experimental_design", "value"] = "independent"
    hw.loc["electrode_type", "value"] = "microwire"
    hw.loc["sorting_mode", "value"] = "per_channel"
    hw.loc["sorter_name", "value"] = "mock_threshold"
    hw.loc["spike_reference", "value"] = "none"
    sheets["Hardware"] = hw.reset_index()
    sheets["Events"] = pd.DataFrame(
        [
            {"recording_id": rid, "event_id": f"{rid}_e{ti}", "event_name": "stim", "event_time_s": ts}
            for rid in recs["recording_id"]
            for ti, ts in ((1, "8.0"), (2, "18.0"))
        ]
    )
    write_excel_workbook(sheet_path, sheets)

    assert runner.invoke(app, ["precheck", str(proj_dir)]).exit_code == 0
    assert runner.invoke(app, ["upstream", str(proj_dir)]).exit_code == 0
    deriv = proj_dir / "derivatives"
    for rid in recs["recording_id"].tolist():
        lay = RecordingLayout(deriv, rid, sorting_mode="per_channel", sorter="mock_threshold")
        tpl = pd.read_csv(lay.review / "curation_overrides_template.csv", dtype=str, keep_default_na=False)
        tpl["decision"] = "retain"
        tpl["reviewer"] = "DrFlat"
        tpl.to_csv(lay.review / "curation_overrides.csv", index=False)
    assert runner.invoke(app, ["resume", str(proj_dir)]).exit_code == 0
    bnd = load_canonical_bundle(deriv, verify_hashes=True)
    assert set(bnd.recordings["animal_id"].astype(str)) == {f"{i:03d}" for i in range(1, 7)}

    out_dir = tmp_path / "pb1_flat"
    run_repeated_stim_adaptation(
        deriv, out_dir, event_name="stim",
        pre_s=3.0, post_s=3.0, baseline_start_s=-3.0, baseline_stop_s=0.0, response_start_s=0.0, response_stop_s=3.0,
    )
    trials = pd.read_parquet(out_dir / "unit_trial_responses.parquet")
    assert len(trials) == 24
    assert (trials.groupby(["recording_id", "unit_key"])["delta_rate_hz"].nunique() == 1).all()
    anim_sl = pd.read_parquet(out_dir / "animal_adaptation_slopes.parquet")
    assert len(anim_sl) == 6
    assert (anim_sl["adaptation_slope_hz_per_trial"] == 0.0).all(), anim_sl["adaptation_slope_hz_per_trial"].tolist()
    sl_stats = pd.read_parquet(out_dir / "adaptation_slope_statistics.parquet")
    assert (sl_stats["test_status"] == "not_estimable_zero_variance").all()
    assert sl_stats["p_value"].isna().all() and sl_stats["fdr_q_value"].isna().all()
    assert (sl_stats["effect_size"] == 0.0).all()
    traj_csv = read_table(out_dir / "animal_trial_trajectory.csv")
    assert set(traj_csv["inference_unit_id"]) == {f"{i:03d}" for i in range(1, 7)}

    ok0, issues0 = validate_custom_analysis_dir(out_dir, deriv)
    assert ok0, f"Untouched flat-slope export with leading-zero animal IDs failed validation: {issues0}"

    # Forge animal slopes (Vehicle -0.667, Drug +1.333 Hz/trial) + matching stats + hashes; keep unit trial rows.
    forged = tmp_path / "pb1_forged_slopes"
    shutil.copytree(out_dir, forged)
    a_pq, a_csv = forged / "animal_adaptation_slopes.parquet", forged / "animal_adaptation_slopes.csv"
    a_df = pd.read_parquet(a_pq)
    a_df["adaptation_slope_hz_per_trial"] = np.where(a_df["group"].astype(str) == "Vehicle", -0.667, 1.333)
    a_df.to_parquet(a_pq, index=False)
    a_df.to_csv(a_csv, index=False)
    s_pq, s_csv = forged / "adaptation_slope_statistics.parquet", forged / "adaptation_slope_statistics.csv"
    forged_stats = SubjectInferenceEngine(bnd.recordings, experimental_design="independent", minimum_n_for_test=6).compare_groups(
        a_df, value_column="adaptation_slope_hz_per_trial"
    )
    forged_stats.to_parquet(s_pq, index=False)
    forged_stats.to_csv(s_csv, index=False)
    mf_p = forged / "run_manifest.json"
    mf = json.loads(mf_p.read_text(encoding="utf-8"))
    for p_f in (a_pq, a_csv, s_pq, s_csv):
        mf["extra"]["output_fingerprints"][p_f.name] = full_sha256(p_f)
    mf_p.write_text(json.dumps(mf, indent=2), encoding="utf-8")

    ok_f, issues_f = validate_custom_analysis_dir(forged, deriv)
    codes_f = {i["code"] for i in issues_f}
    assert not ok_f, "Validator accepted animal slopes contradicting the unit trial rows!"
    assert "ADAPTATION_SLOPE_MISMATCH" in codes_f and "INFERENTIAL_STATISTICS_MISMATCH" in codes_f, codes_f


def test_r13_p2_validator_recomputes_custom_group_comparison_with_declared_group_order(
    locked_ephys_derivatives: Path, tmp_path: Path
) -> None:
    """A custom `compare_groups` table computed via the public API as Vehicle - Drug
    (`group_order=['Drug', 'Vehicle']`) and declared in `run_manifest.json` MUST pass; the same table under a
    manifest declaring the opposite order MUST fail with `INFERENTIAL_STATISTICS_MISMATCH`."""
    import json
    import shutil

    from ephysflow.contracts import write_table_pair
    from ephysflow.downstream import SubjectInferenceEngine, load_canonical_bundle
    from ephysflow.provenance import full_sha256

    base_out = tmp_path / "pb1_custom_order"
    run_repeated_stim_adaptation(
        locked_ephys_derivatives, base_out, event_name="stim",
        pre_s=3.0, post_s=3.0, baseline_start_s=-3.0, baseline_stop_s=0.0, response_start_s=0.0, response_stop_s=3.0,
    )
    assert validate_custom_analysis_dir(base_out, locked_ephys_derivatives)[0]

    bnd = load_canonical_bundle(locked_ephys_derivatives, verify_hashes=True)
    traj = pd.read_parquet(base_out / "animal_trial_trajectory.parquet")
    rev_stats = SubjectInferenceEngine(bnd.recordings, experimental_design=bnd.experimental_design, minimum_n_for_test=6).compare_groups(
        traj, value_column="delta_rate_hz", group_order=["Drug", "Vehicle"]
    )
    assert rev_stats["effect_size_name"].astype(str).str.contains("Vehicle_vs_Drug").all()

    def _make_variant(name: str, declared_order: list[str]) -> Path:
        out_v = tmp_path / name
        shutil.copytree(base_out, out_v)
        pq_v, csv_v = write_table_pair(out_v, "custom_reverse_group_statistics", rev_stats)
        mf_p = out_v / "run_manifest.json"
        mf = json.loads(mf_p.read_text(encoding="utf-8"))
        mf["config"]["group_order"] = declared_order
        for p_v in (pq_v, csv_v):
            mf["extra"]["produced_files"].append(p_v.name)
            mf["extra"]["output_fingerprints"][p_v.name] = full_sha256(p_v)
        mf_p.write_text(json.dumps(mf, indent=2), encoding="utf-8")
        return out_v

    ok_rev, issues_rev = validate_custom_analysis_dir(_make_variant("declared_drug_vehicle", ["Drug", "Vehicle"]), locked_ephys_derivatives)
    assert ok_rev, f"Correct Vehicle - Drug comparison with declared group_order was rejected: {issues_rev}"

    ok_bad, issues_bad = validate_custom_analysis_dir(_make_variant("declared_vehicle_drug", ["Vehicle", "Drug"]), locked_ephys_derivatives)
    assert not ok_bad and any(i["code"] == "INFERENTIAL_STATISTICS_MISMATCH" for i in issues_bad)


# ===========================================================================
# Round-14 External Audit Regressions (Agent Exit Validator)
# ===========================================================================
def test_r14_p1_validator_rejects_duplicate_group_order_and_fabricated_three_group_anova(
    locked_ephys_derivatives: Path, tmp_path: Path
) -> None:
    """Duplicating a group name (`['Vehicle', 'Drug', 'Drug']`) to turn a 2-group cohort into a fake
    3-group ANOVA (`n_groups=3`, `primary_test='one_way_anova'`) MUST be rejected by the exit validator
    BOTH when `group_order` is declared in `run_manifest.json` AND when omitted from the manifest."""
    import json
    import shutil
    from scipy import stats as _stats

    from ephysflow.contracts import write_table_pair
    from ephysflow.downstream import SubjectInferenceEngine, bh_fdr, load_canonical_bundle
    from ephysflow.provenance import full_sha256

    base_out = tmp_path / "pb1_dup_go_base"
    run_repeated_stim_adaptation(
        locked_ephys_derivatives, base_out, event_name="stim",
        pre_s=3.0, post_s=3.0, baseline_start_s=-3.0, baseline_stop_s=0.0, response_start_s=0.0, response_stop_s=3.0,
    )
    assert validate_custom_analysis_dir(base_out, locked_ephys_derivatives)[0]

    bnd = load_canonical_bundle(locked_ephys_derivatives, verify_hashes=True)
    traj = pd.read_parquet(base_out / "animal_trial_trajectory.parquet")

    # Fabricate a 3-group ANOVA table by counting Drug twice (reproducing the pre-fix bug output)
    eng = SubjectInferenceEngine(bnd.recordings, experimental_design=bnd.experimental_design, minimum_n_for_test=6)
    real_stats = eng.compare_groups(traj, value_column="delta_rate_hz", group_order=["Vehicle", "Drug"])
    forged_rows = []
    for _, r in real_stats.iterrows():
        sub = traj.loc[traj["analysis_label"].astype(str) == str(r["analysis_label"])]
        v_arr = pd.to_numeric(sub.loc[sub["group"] == "Vehicle", "delta_rate_hz"], errors="coerce").dropna().to_numpy(float)
        d_arr = pd.to_numeric(sub.loc[sub["group"] == "Drug", "delta_rate_hz"], errors="coerce").dropna().to_numpy(float)
        p_fake = float(_stats.f_oneway(v_arr, d_arr, d_arr).pvalue) if (v_arr.size >= 2 and d_arr.size >= 2) else np.nan
        rec = r.to_dict()
        rec["n_groups"] = 3
        rec["primary_test"] = "one_way_anova"
        rec["test_status"] = "tested" if np.isfinite(p_fake) else "not_estimable_zero_variance"
        rec["p_value"] = p_fake
        rec["effect_size_name"] = "not_estimable"
        rec["effect_size"] = np.nan
        forged_rows.append(rec)
    forged_df = pd.DataFrame(forged_rows)
    forged_df["fdr_q_value"] = bh_fdr(forged_df["p_value"].to_numpy(float))

    for tag, declare_dup_order in (("with_manifest_dup_order", True), ("without_manifest_group_order", False)):
        out_bad = tmp_path / f"pb1_forged_3grp_{tag}"
        shutil.copytree(base_out, out_bad)
        pq_f, csv_f = write_table_pair(out_bad, "custom_dup_group_statistics", forged_df)
        mf_p = out_bad / "run_manifest.json"
        mf = json.loads(mf_p.read_text(encoding="utf-8"))
        if declare_dup_order:
            mf["config"]["group_order"] = ["Vehicle", "Drug", "Drug"]
        for p_f in (pq_f, csv_f):
            mf["extra"]["produced_files"].append(p_f.name)
            mf["extra"]["output_fingerprints"][p_f.name] = full_sha256(p_f)
        mf_p.write_text(json.dumps(mf, indent=2), encoding="utf-8")

        ok_f, issues_f = validate_custom_analysis_dir(out_bad, locked_ephys_derivatives)
        codes_f = {i["code"] for i in issues_f}
        assert not ok_f, f"Validator accepted forged 3-group ANOVA ({tag})!"
        assert "INVALID_GROUP_COUNT" in codes_f, codes_f
        assert "INFERENTIAL_STATISTICS_MISMATCH" in codes_f, codes_f
        if declare_dup_order:
            assert "INVALID_GROUP_ORDER" in codes_f, codes_f


# ===========================================================================
# Round-15 External Audit Regressions (Agent Playbooks & Exit Validator)
# ===========================================================================
def test_r15_p1_p2_validator_rejects_single_phase_self_contrast_and_misspelled_group_order(
    locked_ephys_derivatives: Path, tmp_path: Path
) -> None:
    """(a) P1: On a single-phase (`infusion`-only) project, `run_phase_sliding_dynamics(..., treatment_phase='infusion')`
    MUST raise `ValueError`; omitting `treatment_phase` keeps single-phase descriptive outputs and passes;
    forging `infusion_vs_infusion` / kinetics on the 1-phase bundle MUST fail with `INVALID_SELF_CONTRAST`.
    (b) P2: Misspelled `group_order` (`['Vehcile', 'Durg']`, yielding 0-animal underpowered stats) MUST fail
    `validate_custom_analysis_dir` with `INVALID_GROUP_ORDER` whether or not `group_order` is in the manifest."""
    import json
    import shutil

    from ephysflow.contracts import write_table_pair
    from ephysflow.provenance import full_sha256

    # --- (a) Single-phase (infusion-only) project ---
    raw_dir = tmp_path / "raw_single_phase"
    raw_dir.mkdir()
    proj_dir = tmp_path / "proj_single_phase"
    sf = 10000.0
    dur_s = 24.0
    n = int(dur_s * sf)
    t_wf = np.linspace(-0.4, 0.8, 13)
    wf = (-130.0 * np.exp(-0.5 * (t_wf / 0.13) ** 2) + 40.0 * np.exp(-0.5 * ((t_wf - 0.32) / 0.17) ** 2)).astype(np.float32)
    for idx in range(6):
        grp = "Vehicle" if idx < 3 else "Drug"
        rng = np.random.default_rng(2500 + idx)
        sig = rng.normal(0.0, 5.0, size=(n, 1)).astype(np.float32)
        for st in np.arange(0.4, dur_s - 0.4, 0.35):
            k = int(st * sf)
            sig[k : k + len(wf), 0] += wf
        np.save(raw_dir / f"S0{idx + 1}_{grp}.npy", sig)

    runner = CliRunner()
    assert runner.invoke(app, ["init", "--raw-dir", str(raw_dir), "--out", str(proj_dir), "--fs", "10000"]).exit_code == 0
    sheet_p = proj_dir / "experiment_sheet.xlsx"
    sheets = read_excel_workbook(sheet_p)
    recs = sheets["Recordings"]
    recs["group"] = ["Vehicle" if "Vehicle" in str(r) else "Drug" for r in recs["recording_id"]]
    recs["animal_id"] = [str(r).split("_")[0] for r in recs["recording_id"]]
    recs["wb_input_reference"] = "hardware_native"
    recs["lfp_input_reference"] = "hardware_native"
    sheets["Recordings"] = recs
    hw = sheets["Hardware"].set_index("key")
    hw.loc["experimental_design", "value"] = "independent"
    hw.loc["electrode_type", "value"] = "single"
    hw.loc["sorting_mode", "value"] = "per_channel"
    hw.loc["sorter_name", "value"] = "mock_threshold"
    hw.loc["spike_reference", "value"] = "none"
    sheets["Hardware"] = hw.reset_index()
    sheets["Epochs"] = pd.DataFrame(
        [
            {"recording_id": rid, "epoch_id": "ep_inf", "phase": "infusion", "start_time": "0.0", "stop_time": "24.0"}
            for rid in recs["recording_id"].tolist()
        ]
    )
    write_excel_workbook(sheet_p, sheets)

    assert runner.invoke(app, ["precheck", str(proj_dir)]).exit_code == 0
    assert runner.invoke(app, ["upstream", str(proj_dir)]).exit_code == 0
    deriv_sp = proj_dir / "derivatives"
    for rid in recs["recording_id"].tolist():
        lay = RecordingLayout(deriv_sp, rid, sorting_mode="per_channel", sorter="mock_threshold")
        tpl = pd.read_csv(lay.review / "curation_overrides_template.csv", dtype=str, keep_default_na=False)
        tpl["decision"] = "retain"
        tpl["reviewer"] = "DrSinglePhase"
        tpl.to_csv(lay.review / "curation_overrides.csv", index=False)
    assert runner.invoke(app, ["resume", str(proj_dir)]).exit_code == 0

    out_sp = tmp_path / "pb2_single_phase_ok"
    # Passing treatment_phase='infusion' on a 1-phase protocol MUST fail closed!
    with pytest.raises(ValueError, match="single phase|distinct"):
        run_phase_sliding_dynamics(deriv_sp, out_sp, window_s=6.0, step_s=6.0, treatment_phase="infusion")

    # Without treatment_phase, single-phase descriptive analysis succeeds cleanly (0 paired contrasts, no kinetics)
    run_phase_sliding_dynamics(deriv_sp, out_sp, window_s=6.0, step_s=6.0)
    assert pd.read_parquet(out_sp / "phase_paired_statistics.parquet").empty
    assert not (out_sp / "unit_phase_kinetics.parquet").exists()
    ok_sp, issues_sp = validate_custom_analysis_dir(out_sp, deriv_sp)
    assert ok_sp, issues_sp

    # Forging an `infusion_vs_infusion` paired contrast table on the 1-phase bundle MUST fail validator!
    forged_sp = tmp_path / "pb2_single_phase_self_contrast"
    shutil.copytree(out_sp, forged_sp)
    bad_pair = pd.DataFrame(
        [
            {
                "group": "all",
                "contrast": "infusion_vs_infusion",
                "endpoint": "firing_rate_hz",
                "minimum_n_for_test": 6,
                "n_pairs": 6,
                "mean_paired_delta": 0.0,
                "median_paired_delta": 0.0,
                "p_value": np.nan,
                "fdr_q_value": np.nan,
                "test_status": "not_estimable_zero_variance",
            }
        ]
    )
    pq_sc, csv_sc = write_table_pair(forged_sp, "phase_paired_statistics", bad_pair)
    mf_sc_p = forged_sp / "run_manifest.json"
    mf_sc = json.loads(mf_sc_p.read_text(encoding="utf-8"))
    for pf in (pq_sc, csv_sc):
        if pf.name not in mf_sc["extra"]["produced_files"]:
            mf_sc["extra"]["produced_files"].append(pf.name)
        mf_sc["extra"]["output_fingerprints"][pf.name] = full_sha256(pf)
    mf_sc_p.write_text(json.dumps(mf_sc, indent=2), encoding="utf-8")
    ok_sc, issues_sc = validate_custom_analysis_dir(forged_sp, deriv_sp)
    assert not ok_sc and any(i["code"] == "INVALID_SELF_CONTRAST" for i in issues_sc), issues_sc

    # --- (b) Misspelled group names in group_order ---
    base_out = tmp_path / "pb1_typo_base"
    run_repeated_stim_adaptation(
        locked_ephys_derivatives, base_out, event_name="stim",
        pre_s=3.0, post_s=3.0, baseline_start_s=-3.0, baseline_stop_s=0.0, response_start_s=0.0, response_stop_s=3.0,
    )
    typo_df = pd.DataFrame(
        [
            {
                "analysis_label": lab,
                "endpoint": "delta_rate_hz",
                "experimental_design": "independent",
                "inference_unit_type": "animal",
                "minimum_n_for_test": 6,
                "n_groups": 2,
                "n_Vehcile": 0,
                "mean_Vehcile": np.nan,
                "median_Vehcile": np.nan,
                "n_Durg": 0,
                "mean_Durg": np.nan,
                "median_Durg": np.nan,
                "primary_test": "welch_t",
                "test_status": "descriptive_underpowered_per_group<3",
                "p_value": np.nan,
                "fdr_q_value": np.nan,
                "effect_size_name": "hedges_g_Durg_vs_Vehcile",
                "effect_size": np.nan,
            }
            for lab in ("trial_01", "trial_02")
        ]
    )
    for tag, include_manifest_go in (("with_manifest", True), ("without_manifest", False)):
        out_ty = tmp_path / f"pb1_typo_groups_{tag}"
        shutil.copytree(base_out, out_ty)
        pq_t, csv_t = write_table_pair(out_ty, "custom_typo_group_statistics", typo_df)
        mf_t_p = out_ty / "run_manifest.json"
        mf_t = json.loads(mf_t_p.read_text(encoding="utf-8"))
        if include_manifest_go:
            mf_t["config"]["group_order"] = ["Vehcile", "Durg"]
        for pf in (pq_t, csv_t):
            mf_t["extra"]["produced_files"].append(pf.name)
            mf_t["extra"]["output_fingerprints"][pf.name] = full_sha256(pf)
        mf_t_p.write_text(json.dumps(mf_t, indent=2), encoding="utf-8")
        ok_ty, issues_ty = validate_custom_analysis_dir(out_ty, locked_ephys_derivatives)
        codes_ty = {i["code"] for i in issues_ty}
        assert not ok_ty, f"Validator accepted misspelled group_order ({tag})!"
        assert "INVALID_GROUP_ORDER" in codes_ty, codes_ty


# ===========================================================================
# Round-16 External Audit Regressions (Agent Playbooks & Exit Validator)
# ===========================================================================
def test_r16_p1_p2_mixed_64hz_128hz_validator_accepts_zero_group_not_estimable_and_rejects_cross_range_aperiodic_merge(
    tmp_path: Path,
) -> None:
    """In a 6-animal mixed-rate LFP cohort (3 Vehicle at 64 Hz -> 1-32 Hz; 3 Drug at 128 Hz -> 1-45 Hz):
    (a) P2: Neither rate covers 1-100 Hz, so `group_x_band_omnibus` validly emits `n_groups=0`,
        `test_status='not_estimable'`, `p_value=NaN`. The untouched genuine output MUST PASS validation!
    (b) P1: Merging all 6 animals under `aperiodic_1_45Hz` (yielding a fake significant group p-value)
        and updating hashes MUST FAIL validation with BOTH `APERIODIC_FIT_RANGE_MISMATCH` and
        `INFERENTIAL_STATISTICS_MISMATCH`."""
    import json
    import shutil

    from ephysflow.contracts import write_table_pair
    from ephysflow.downstream import SubjectInferenceEngine, load_canonical_bundle
    from ephysflow.provenance import full_sha256

    raw_dir = tmp_path / "raw_mixed_lfp"
    raw_dir.mkdir()
    proj_dir = tmp_path / "proj_mixed_lfp"
    sf_wbc = 10000.0
    dur_s = 12.0
    n_wbc = int(dur_s * sf_wbc)
    t_wf = np.linspace(-0.4, 0.8, 13)
    wf = (-130.0 * np.exp(-0.5 * (t_wf / 0.13) ** 2) + 40.0 * np.exp(-0.5 * ((t_wf - 0.32) / 0.17) ** 2)).astype(np.float32)

    lfp_meta: dict[str, tuple[str, float]] = {}
    for idx in range(6):
        grp = "Vehicle" if idx < 3 else "Drug"
        rid = f"M0{idx + 1}_{grp}"
        rng = np.random.default_rng(2600 + idx)
        wbc = rng.normal(0.0, 5.0, size=(n_wbc, 1)).astype(np.float32)
        for st in np.arange(0.4, dur_s - 0.4, 0.35):
            k = int(st * sf_wbc)
            wbc[k : k + len(wf), 0] += wf
        np.save(raw_dir / f"{rid}.npy", wbc)

        sf_lfp = 64.0 if grp == "Vehicle" else 128.0
        n_lfp = int(dur_s * sf_lfp)
        # Generate clean 1/f spectra with distinct exponents for Vehicle (1/f^1) vs Drug (1/f^2)
        white = rng.normal(0.0, 1.0, size=n_lfp)
        if grp == "Vehicle":
            f_fft = np.fft.rfftfreq(n_lfp, d=1.0 / sf_lfp)
            spec = np.fft.rfft(white) / np.maximum(f_fft, 0.5) ** 0.5
            lfp = np.fft.irfft(spec, n=n_lfp).astype(np.float32)[:, None]
        else:
            lfp = np.cumsum(white).astype(np.float32)[:, None]
        lfp_p = raw_dir / f"{rid}_lfp.npy"
        np.save(lfp_p, lfp)
        lfp_meta[rid] = (str(lfp_p), sf_lfp)

    runner = CliRunner()
    wbc_only_dir = tmp_path / "wbc_only"
    wbc_only_dir.mkdir()
    for rid in lfp_meta:
        shutil.copy(raw_dir / f"{rid}.npy", wbc_only_dir / f"{rid}.npy")
    assert runner.invoke(app, ["init", "--raw-dir", str(wbc_only_dir), "--out", str(proj_dir), "--fs", "10000"]).exit_code == 0

    sheet_p = proj_dir / "experiment_sheet.xlsx"
    sheets = read_excel_workbook(sheet_p)
    recs = sheets["Recordings"]
    recs["group"] = ["Vehicle" if "Vehicle" in str(r) else "Drug" for r in recs["recording_id"]]
    recs["animal_id"] = [str(r).split("_")[0] for r in recs["recording_id"]]
    recs["wb_input_reference"] = "hardware_native"
    recs["lfp_input_reference"] = "hardware_native"
    recs["lfp_file_path"] = [lfp_meta[str(r)][0] for r in recs["recording_id"]]
    recs["lfp_file_format"] = "npy"
    recs["lfp_sampling_rate_hz"] = [lfp_meta[str(r)][1] for r in recs["recording_id"]]
    sheets["Recordings"] = recs

    hw = sheets["Hardware"].set_index("key")
    hw.loc["experimental_design", "value"] = "independent"
    hw.loc["electrode_type", "value"] = "single"
    hw.loc["sorting_mode", "value"] = "per_channel"
    hw.loc["sorter_name", "value"] = "mock_threshold"
    hw.loc["spike_reference", "value"] = "none"
    sheets["Hardware"] = hw.reset_index()
    write_excel_workbook(sheet_p, sheets)

    assert runner.invoke(app, ["precheck", str(proj_dir)]).exit_code == 0
    assert runner.invoke(app, ["upstream", str(proj_dir)]).exit_code == 0
    deriv = proj_dir / "derivatives"
    for rid in recs["recording_id"].tolist():
        lay = RecordingLayout(deriv, rid, sorting_mode="per_channel", sorter="mock_threshold")
        tpl = pd.read_csv(lay.review / "curation_overrides_template.csv", dtype=str, keep_default_na=False)
        is_sentinel = tpl["auto_tier"].astype(str) == "empty_cohort" if "auto_tier" in tpl.columns else False
        tpl["decision"] = np.where(is_sentinel, "confirm_empty", "retain")
        tpl["reviewer"] = "DrMixedLFP"
        tpl.to_csv(lay.review / "curation_overrides.csv", index=False)
    assert runner.invoke(app, ["resume", str(proj_dir)]).exit_code == 0

    out_ok = tmp_path / "pb3_mixed_64_128_ok"
    run_region_lfp_coupling(deriv, out_ok)

    # (a) P2: Untouched output has n_groups=0 / not_estimable on omnibus AND MUST PASS validator!
    omni = pd.read_parquet(out_ok / "group_x_band_omnibus.parquet")
    assert int(omni.loc[0, "n_groups"]) == 0
    assert omni.loc[0, "test_status"] == "not_estimable"
    assert pd.isna(omni.loc[0, "p_value"])
    anim_ap_ok = pd.read_parquet(out_ok / "animal_lfp_aperiodic.parquet")
    assert set(anim_ap_ok["analysis_label"].astype(str)) == {"aperiodic_1_32Hz", "aperiodic_1_45Hz"}
    ok0, issues0 = validate_custom_analysis_dir(out_ok, deriv)
    assert ok0, f"Genuine mixed 64/128 Hz output with n_groups=0 not_estimable was rejected: {issues0}"

    # (b) P1: Forge cross-range merge of all 6 animals into `aperiodic_1_45Hz` + update stats & hashes -> MUST FAIL!
    out_forged = tmp_path / "pb3_mixed_forged_merge"
    shutil.copytree(out_ok, out_forged)
    forged_ap = anim_ap_ok.copy()
    forged_ap["analysis_label"] = "aperiodic_1_45Hz"
    bnd = load_canonical_bundle(deriv, verify_hashes=True)
    forged_ap_stats = SubjectInferenceEngine(bnd.recordings, experimental_design="independent", minimum_n_for_test=6).compare_groups(
        forged_ap, value_column="aperiodic_exponent"
    )
    assert forged_ap_stats.loc[0, "test_status"] == "tested"
    pq_ap, csv_ap = write_table_pair(out_forged, "animal_lfp_aperiodic", forged_ap)
    pq_st, csv_st = write_table_pair(out_forged, "lfp_aperiodic_statistics", forged_ap_stats)
    mf_p = out_forged / "run_manifest.json"
    mf = json.loads(mf_p.read_text(encoding="utf-8"))
    for pf in (pq_ap, csv_ap, pq_st, csv_st):
        mf["extra"]["output_fingerprints"][pf.name] = full_sha256(pf)
    mf_p.write_text(json.dumps(mf, indent=2), encoding="utf-8")

    ok_f, issues_f = validate_custom_analysis_dir(out_forged, deriv)
    codes_f = {i["code"] for i in issues_f}
    assert not ok_f, "Validator accepted cross-range merged aperiodic table & fabricated group p-value!"
    assert "APERIODIC_FIT_RANGE_MISMATCH" in codes_f, codes_f
    assert "INFERENTIAL_STATISTICS_MISMATCH" in codes_f, codes_f


# ===========================================================================
# Round-17 External Audit Regressions (Agent Exit Validator)
# ===========================================================================
def test_r17_p1_p2_validator_blocks_tested_unknown_aperiodic_range_and_accepts_declared_single_channel_custom_1f(
    locked_ephys_derivatives: Path, tmp_path: Path
) -> None:
    """(a) P2: A custom 1/f analysis selecting a single declared channel (`channel_id='0'` or
    `channel_ids=['0']` in `run_manifest.json`) across all 6 animals MUST PASS exit validation (recomputed
    strictly on that declared channel rather than all-channel mean); declaring a nonexistent channel or
    tampering the channel's exponent MUST still fail.
    (b) P1: An inferential table running a group test (`test_status='tested'`, finite p-value) on
    `aperiodic_range_unknown` MUST FAIL with `UNVERIFIED_FIT_RANGE_TESTED`."""
    import json

    from ephysflow.contracts import write_table_pair
    from ephysflow.downstream import SubjectInferenceEngine, bundle_lock_path, load_canonical_bundle
    from ephysflow.lfp import resolve_aperiodic_fit_labels
    from ephysflow.provenance import full_sha256, write_run_manifest

    bnd = load_canonical_bundle(locked_ephys_derivatives, verify_hashes=True)
    ap_all = pd.concat([bnd.lfp_aperiodic(rid) for rid in bnd.recording_ids], ignore_index=True)
    ap_all["aperiodic_fit_range"] = resolve_aperiodic_fit_labels(ap_all, bundle=bnd)
    ch0_id = str(sorted(ap_all["channel_id"].astype(str).unique())[0])
    ap_ch0 = ap_all.loc[ap_all["channel_id"].astype(str) == ch0_id].copy()
    assert len(ap_ch0) == 6

    eng = SubjectInferenceEngine(bnd.recordings, experimental_design=bnd.experimental_design, minimum_n_for_test=6)
    anim_ch0 = eng.aggregate_to_inference_units(ap_ch0, label_column="aperiodic_fit_range")
    stats_ch0 = eng.compare_groups(anim_ch0, value_column="aperiodic_exponent")

    # (a) Valid declared single-channel custom 1/f analysis MUST PASS!
    for cfg_key, cfg_val in (("channel_id", ch0_id), ("channel_ids", [ch0_id])):
        out_ch = tmp_path / f"custom_single_ch_{cfg_key}"
        out_ch.mkdir()
        p1, c1 = write_table_pair(out_ch, "animal_lfp_aperiodic", anim_ch0)
        p2, c2 = write_table_pair(out_ch, "lfp_aperiodic_statistics", stats_ch0)
        prod = [p.name for p in (p1, c1, p2, c2)]
        fps = {p.name: full_sha256(p) for p in (p1, c1, p2, c2)}
        write_run_manifest(
            out_ch / "run_manifest.json",
            command="custom:single_channel_aperiodic",
            inputs=[bundle_lock_path(locked_ephys_derivatives)],
            config={cfg_key: cfg_val, "minimum_n_for_test": 6},
            extra={"produced_files": prod, "output_fingerprints": fps},
            pinned_input_fingerprints=bnd.pinned_input_fingerprints,
        )
        ok_ch, issues_ch = validate_custom_analysis_dir(out_ch, locked_ephys_derivatives)
        assert ok_ch, f"Valid declared single-channel 1/f ({cfg_key}={cfg_val!r}) was rejected: {issues_ch}"

    # Declaring an unknown channel MUST fail with INVALID_CHANNEL_FILTER
    out_unk = tmp_path / "custom_unknown_ch"
    out_unk.mkdir()
    p1, c1 = write_table_pair(out_unk, "animal_lfp_aperiodic", anim_ch0)
    p2, c2 = write_table_pair(out_unk, "lfp_aperiodic_statistics", stats_ch0)
    write_run_manifest(
        out_unk / "run_manifest.json",
        command="custom:single_channel_aperiodic",
        inputs=[bundle_lock_path(locked_ephys_derivatives)],
        config={"channel_id": "NO_SUCH_CH", "minimum_n_for_test": 6},
        extra={
            "produced_files": [p.name for p in (p1, c1, p2, c2)],
            "output_fingerprints": {p.name: full_sha256(p) for p in (p1, c1, p2, c2)},
        },
        pinned_input_fingerprints=bnd.pinned_input_fingerprints,
    )
    ok_u, issues_u = validate_custom_analysis_dir(out_unk, locked_ephys_derivatives)
    assert not ok_u and any(i["code"] == "INVALID_CHANNEL_FILTER" for i in issues_u), issues_u

    # (b) Forging `test_status='tested'` & finite p-value on `aperiodic_range_unknown` MUST fail!
    out_unk_rng = tmp_path / "forged_unknown_range_tested"
    out_unk_rng.mkdir()
    bad_anim = anim_ch0.copy()
    bad_anim["analysis_label"] = "aperiodic_range_unknown"
    bad_stat = stats_ch0.copy()
    bad_stat["analysis_label"] = "aperiodic_range_unknown"
    bad_stat["test_status"] = "tested"
    bad_stat["p_value"] = 1.77e-5
    bad_stat["fdr_q_value"] = 1.77e-5
    p1, c1 = write_table_pair(out_unk_rng, "animal_lfp_aperiodic", bad_anim)
    p2, c2 = write_table_pair(out_unk_rng, "lfp_aperiodic_statistics", bad_stat)
    write_run_manifest(
        out_unk_rng / "run_manifest.json",
        command="custom:forged_unknown_range",
        inputs=[bundle_lock_path(locked_ephys_derivatives)],
        config={"channel_id": ch0_id, "minimum_n_for_test": 6},
        extra={
            "produced_files": [p.name for p in (p1, c1, p2, c2)],
            "output_fingerprints": {p.name: full_sha256(p) for p in (p1, c1, p2, c2)},
        },
        pinned_input_fingerprints=bnd.pinned_input_fingerprints,
    )
    ok_ur, issues_ur = validate_custom_analysis_dir(out_unk_rng, locked_ephys_derivatives)
    codes_ur = {i["code"] for i in issues_ur}
    assert not ok_ur and "UNVERIFIED_FIT_RANGE_TESTED" in codes_ur, codes_ur


# ===========================================================================
# Round-18 External Audit Regressions (Agent Playbooks & Exit Validator)
# ===========================================================================
def test_r18_a2_a4_b1_b7_c13_validator_and_antiphase_regressions(
    locked_ephys_derivatives: Path, tmp_path: Path
) -> None:
    """Verify 5 Agent-side Round-18 fixes:
    - A2: Standalone `aperiodic_offset` cross-range merge (without `aperiodic_exponent`) is rejected;
    - A4: WBC analysis declaring `stream_domain='WBC'` + `channel_id='WB01'` is NOT checked against LFP;
    - C13: Per-recording invalid LFP channel filter (`L99`) is rejected with `INVALID_CHANNEL_FILTER`;
    - B1: Independent-design table duplicating animals across both groups is rejected;
    - B7: Anti-phase LFP channels (resultant length ~1e-16) yield 0 valid-phase events (no noise phase)."""
    from types import SimpleNamespace

    from ephysflow.contracts import write_table_pair
    from ephysflow.downstream import SubjectInferenceEngine, bundle_lock_path, load_canonical_bundle
    from ephysflow.lfp import resolve_aperiodic_fit_labels
    from ephysflow.provenance import full_sha256, write_run_manifest
    from playbooks.region_coupling_phase_evoked import _compute_phase_evoked_from_bundle

    bnd = load_canonical_bundle(locked_ephys_derivatives, verify_hashes=True)
    ap_all = pd.concat([bnd.lfp_aperiodic(rid) for rid in bnd.recording_ids], ignore_index=True)
    ap_all["aperiodic_fit_range"] = resolve_aperiodic_fit_labels(ap_all, bundle=bnd)
    eng = SubjectInferenceEngine(bnd.recordings, experimental_design=bnd.experimental_design, minimum_n_for_test=6)
    anim_ap = eng.aggregate_to_inference_units(ap_all, label_column="aperiodic_fit_range")

    # A2: Standalone `aperiodic_offset` table with forged label (no `aperiodic_exponent` column!) MUST FAIL!
    out_off = tmp_path / "forged_standalone_offset"
    out_off.mkdir()
    forged_off = anim_ap[["inference_unit_id", "inference_unit_type", "group", "analysis_label", "aperiodic_offset"]].copy()
    forged_off["analysis_label"] = "aperiodic_1_32Hz"  # disagrees with locked aperiodic_1_45Hz!
    forged_off_stats = eng.compare_groups(forged_off, value_column="aperiodic_offset")
    p1, c1 = write_table_pair(out_off, "animal_lfp_aperiodic", forged_off)
    p2, c2 = write_table_pair(out_off, "custom_offset_stats", forged_off_stats)
    write_run_manifest(
        out_off / "run_manifest.json",
        command="custom:standalone_offset",
        inputs=[bundle_lock_path(locked_ephys_derivatives)],
        config={"minimum_n_for_test": 6},
        extra={
            "produced_files": [p.name for p in (p1, c1, p2, c2)],
            "output_fingerprints": {p.name: full_sha256(p) for p in (p1, c1, p2, c2)},
        },
        pinned_input_fingerprints=bnd.pinned_input_fingerprints,
    )
    ok_off, issues_off = validate_custom_analysis_dir(out_off, locked_ephys_derivatives)
    codes_off = {i["code"] for i in issues_off}
    assert not ok_off and "APERIODIC_FIT_RANGE_MISMATCH" in codes_off, codes_off

    # A4: WBC analysis declaring stream_domain='WBC' and channel_id='WB01' MUST NOT fail LFP channel check!
    out_wbc = tmp_path / "custom_wbc_snr"
    out_wbc.mkdir()
    wbc_anim = pd.DataFrame(
        [
            {"inference_unit_id": f"M0{i + 1}", "inference_unit_type": "animal", "group": "Vehicle" if i < 3 else "Drug", "analysis_label": "wbc_snr", "snr": 4.0 + 0.5 * i}
            for i in range(6)
        ]
    )
    wbc_stats = eng.compare_groups(wbc_anim, value_column="snr")
    p1, c1 = write_table_pair(out_wbc, "animal_wbc_snr", wbc_anim)
    p2, c2 = write_table_pair(out_wbc, "wbc_snr_statistics", wbc_stats)
    write_run_manifest(
        out_wbc / "run_manifest.json",
        command="custom:wbc_snr",
        inputs=[bundle_lock_path(locked_ephys_derivatives)],
        config={"stream_domain": "WBC", "channel_id": "WB01", "minimum_n_for_test": 6},
        extra={
            "produced_files": [p.name for p in (p1, c1, p2, c2)],
            "output_fingerprints": {p.name: full_sha256(p) for p in (p1, c1, p2, c2)},
        },
        pinned_input_fingerprints=bnd.pinned_input_fingerprints,
    )
    ok_wbc, issues_wbc = validate_custom_analysis_dir(out_wbc, locked_ephys_derivatives)
    assert ok_wbc, f"WBC custom analysis with stream_domain='WBC' & channel_id='WB01' falsely failed: {issues_wbc}"

    # C13: Per-recording invalid LFP channel filter (`L99`) MUST FAIL with INVALID_CHANNEL_FILTER!
    out_pr = tmp_path / "custom_per_rec_bad_lfp_ch"
    out_pr.mkdir()
    ch0 = str(sorted(ap_all["channel_id"].astype(str).unique())[0])
    rid0 = bnd.recording_ids[0]
    per_rec_map = {rid: ([ch0, "L99"] if rid == rid0 else [ch0]) for rid in bnd.recording_ids}
    ap_ch0 = ap_all.loc[ap_all["channel_id"].astype(str) == ch0].copy()
    anim_ch0 = eng.aggregate_to_inference_units(ap_ch0, label_column="aperiodic_fit_range")
    stats_ch0 = eng.compare_groups(anim_ch0, value_column="aperiodic_exponent")
    p1, c1 = write_table_pair(out_pr, "animal_lfp_aperiodic", anim_ch0)
    p2, c2 = write_table_pair(out_pr, "lfp_aperiodic_statistics", stats_ch0)
    write_run_manifest(
        out_pr / "run_manifest.json",
        command="custom:per_rec_lfp_1f",
        inputs=[bundle_lock_path(locked_ephys_derivatives)],
        config={"lfp_channel_ids": per_rec_map, "minimum_n_for_test": 6},
        extra={
            "produced_files": [p.name for p in (p1, c1, p2, c2)],
            "output_fingerprints": {p.name: full_sha256(p) for p in (p1, c1, p2, c2)},
        },
        pinned_input_fingerprints=bnd.pinned_input_fingerprints,
    )
    ok_pr, issues_pr = validate_custom_analysis_dir(out_pr, locked_ephys_derivatives)
    assert not ok_pr and any(i["code"] == "INVALID_CHANNEL_FILTER" for i in issues_pr), issues_pr

    # B1: Independent-design table placing same animals into BOTH groups MUST FAIL validator!
    out_ov = tmp_path / "forged_independent_overlap"
    out_ov.mkdir()
    duped_wbc = pd.concat(
        [
            wbc_anim,
            wbc_anim.assign(group=np.where(wbc_anim["group"] == "Vehicle", "Drug", "Vehicle")),
        ],
        ignore_index=True,
    )
    p1, c1 = write_table_pair(out_ov, "animal_wbc_snr", duped_wbc)
    write_run_manifest(
        out_ov / "run_manifest.json",
        command="custom:duped_animals",
        inputs=[bundle_lock_path(locked_ephys_derivatives)],
        config={"stream_domain": "WBC", "minimum_n_for_test": 6},
        extra={
            "produced_files": [p.name for p in (p1, c1)],
            "output_fingerprints": {p.name: full_sha256(p) for p in (p1, c1)},
        },
        pinned_input_fingerprints=bnd.pinned_input_fingerprints,
    )
    ok_ov, issues_ov = validate_custom_analysis_dir(out_ov, locked_ephys_derivatives)
    codes_ov = {i["code"] for i in issues_ov}
    assert not ok_ov
    assert "UNEXPECTED_ANIMAL_GROUP_ASSIGNMENT" in codes_ov
    assert "INDEPENDENT_DESIGN_ANIMAL_OVERLAP" in codes_ov

    # B7: Anti-phase LFP channels (0 vs pi -> resultant length < 1e-15) yield 0 valid-phase events!
    anti_ph = pd.DataFrame(
        [
            {"recording_id": "R1", "channel_id": "L01", "event_id": f"e{i}", "event_name": "stim", "event_time_s": 5.0 + i, "phase_rad": 0.0}
            for i in range(6)
        ]
        + [
            {"recording_id": "R1", "channel_id": "L02", "event_id": f"e{i}", "event_name": "stim", "event_time_s": 5.0 + i, "phase_rad": np.pi}
            for i in range(6)
        ]
    )
    mock_bnd = SimpleNamespace(
        recording_ids=["R1"],
        events=pd.DataFrame([{"recording_id": "R1", "event_id": f"e{i}", "event_name": "stim", "event_time_s": 5.0 + i} for i in range(6)]),
        event_pre_onset_phases=lambda rid: anti_ph,
        recording_duration_s=lambda rid: 30.0,
        bad_intervals=lambda rid: pd.DataFrame(columns=["recording_id", "stream_id", "channel_id", "start_s", "stop_s", "mask_scope"]),
        clean_interval_map=lambda rid: pd.DataFrame(
            [{"recording_id": "R1", "mask_key": "ch0", "mask_channels": "0", "analysis_start_s": 0.02, "analysis_stop_s": 29.98}]
        ),
        curated_units=lambda rid: pd.DataFrame([{"unit_key": "u1", "mask_key": "ch0"}]),
        unit_spike_trains=lambda rid: {"u1": np.array([5.05, 6.05, 7.05])},
    )
    pe_anti = _compute_phase_evoked_from_bundle(mock_bnd, event_name="stim")
    assert pe_anti.empty, f"Anti-phase cancelled channels still emitted phase-evoked rows:\n{pe_anti}"


# ===========================================================================
# Round-19 External Audit Regressions (#3: Locked LFP Band & Coupling Audit)
# ===========================================================================
def test_r19_3_validator_rejects_swapped_lfp_band_labels_and_coupling_tampering(
    locked_ephys_derivatives: Path, tmp_path: Path
) -> None:
    """(#3) Swapping `theta_4_8` and `beta_12_30` labels on Drug animals in `animal_lfp_region_bands`
    (keeping locked bundle & channel table unchanged, and recomputing stats from the swapped table)
    MUST FAIL exit validation with BOTH `LFP_BAND_POWER_MISMATCH` and `INFERENTIAL_STATISTICS_MISMATCH`!
    Tampering `animal_lfp_coupling` MUST likewise fail with `LFP_COUPLING_MISMATCH`."""
    import json
    import shutil

    from ephysflow.contracts import write_table_pair
    from ephysflow.downstream import SubjectInferenceEngine, load_canonical_bundle
    from ephysflow.provenance import full_sha256

    out_ok = tmp_path / "pb3_valid_r19"
    run_region_lfp_coupling(locked_ephys_derivatives, out_ok)
    ok0, issues0 = validate_custom_analysis_dir(out_ok, locked_ephys_derivatives)
    assert ok0, f"Genuine region_coupling_phase_evoked output rejected: {issues0}"

    bnd = load_canonical_bundle(locked_ephys_derivatives, verify_hashes=True)
    inf = SubjectInferenceEngine(bnd.recordings, experimental_design=bnd.experimental_design, minimum_n_for_test=6)

    # (a) Swap theta <-> beta on Drug animals only, recompute stats + omnibus + update manifest hashes
    out_swap = tmp_path / "pb3_drug_theta_beta_swap"
    shutil.copytree(out_ok, out_swap)
    anim_bp = pd.read_parquet(out_swap / "animal_lfp_region_bands.parquet")
    labels_all = sorted(anim_bp["analysis_label"].astype(str).unique().tolist())
    theta_labs = [l for l in labels_all if "theta" in l]
    beta_labs = [l for l in labels_all if "beta" in l]
    assert theta_labs and beta_labs
    t_lab, b_lab = theta_labs[0], beta_labs[0]
    drug_mask = anim_bp["group"].astype(str) == "Drug"
    t_mask = drug_mask & (anim_bp["analysis_label"].astype(str) == t_lab)
    b_mask = drug_mask & (anim_bp["analysis_label"].astype(str) == b_lab)
    anim_bp.loc[t_mask, "analysis_label"] = "__TMP_SWAP__"
    anim_bp.loc[b_mask, "analysis_label"] = t_lab
    anim_bp.loc[anim_bp["analysis_label"] == "__TMP_SWAP__", "analysis_label"] = b_lab

    swapped_stats = inf.compare_groups(anim_bp, value_column="band_power_fraction")
    swapped_omni = inf.repeated_factor_omnibus(anim_bp, value_column="band_power_fraction")
    written = [
        *write_table_pair(out_swap, "animal_lfp_region_bands", anim_bp),
        *write_table_pair(out_swap, "lfp_region_band_statistics", swapped_stats),
        *write_table_pair(out_swap, "group_x_band_omnibus", swapped_omni),
    ]
    mf_p = out_swap / "run_manifest.json"
    mf = json.loads(mf_p.read_text(encoding="utf-8"))
    for pf in written:
        mf["extra"]["output_fingerprints"][pf.name] = full_sha256(pf)
    mf_p.write_text(json.dumps(mf, indent=2), encoding="utf-8")

    ok_sw, issues_sw = validate_custom_analysis_dir(out_swap, locked_ephys_derivatives)
    codes_sw = {i["code"] for i in issues_sw}
    assert not ok_sw, "Validator accepted Drug-group theta/beta band label swap!"
    assert "LFP_BAND_POWER_MISMATCH" in codes_sw, codes_sw
    assert "INFERENTIAL_STATISTICS_MISMATCH" in codes_sw, codes_sw

    # (b) Tamper animal_lfp_coupling values (shifting Drug coherence up by +0.2) -> LFP_COUPLING_MISMATCH!
    cpl_p = out_ok / "animal_lfp_coupling.parquet"
    if cpl_p.is_file():
        out_cpl = tmp_path / "pb3_tampered_coupling"
        shutil.copytree(out_ok, out_cpl)
        anim_cpl = pd.read_parquet(out_cpl / "animal_lfp_coupling.parquet")
        anim_cpl.loc[anim_cpl["group"].astype(str) == "Drug", "coherence"] = np.clip(
            pd.to_numeric(anim_cpl.loc[anim_cpl["group"].astype(str) == "Drug", "coherence"], errors="coerce") + 0.25,
            0.0,
            1.0,
        )
        cpl_stats = inf.compare_groups(anim_cpl, value_column="coherence")
        written_c = [
            *write_table_pair(out_cpl, "animal_lfp_coupling", anim_cpl),
            *write_table_pair(out_cpl, "lfp_coupling_statistics", cpl_stats),
        ]
        mf_c_p = out_cpl / "run_manifest.json"
        mf_c = json.loads(mf_c_p.read_text(encoding="utf-8"))
        for pf in written_c:
            mf_c["extra"]["output_fingerprints"][pf.name] = full_sha256(pf)
        mf_c_p.write_text(json.dumps(mf_c, indent=2), encoding="utf-8")

        ok_cp, issues_cp = validate_custom_analysis_dir(out_cpl, locked_ephys_derivatives)
        codes_cp = {i["code"] for i in issues_cp}
        assert not ok_cp, "Validator accepted tampered animal_lfp_coupling values!"
        assert "LFP_COUPLING_MISMATCH" in codes_cp, codes_cp
        assert "INFERENTIAL_STATISTICS_MISMATCH" in codes_cp, codes_cp


# ===========================================================================
# Round-20 External Audit Regressions (#1 Agent, #7, #8)
# ===========================================================================
def test_r20_1_7_8_validator_blocks_whitespace_dup_channel_lfp_tamper_and_accepts_declared_single_band(
    locked_ephys_derivatives: Path, tmp_path: Path
) -> None:
    """(#1 Agent) Trailing-space duplicate animal IDs (`'M01'` + `'M01 '`) fail with `DUPLICATE_INFERENCE_ROWS`;
    (#7) Multiplying a channel-level row in `lfp_region_band_channels` by 3 (with animal table unchanged)
    fails with `LFP_BAND_POWER_MISMATCH`;
    (#8) Pre-declared single-band custom analysis (`band='theta_4_8'` in `run_manifest.json`) PASSES with
    0 issues, while declaring an unknown band fails with `INVALID_BAND_FILTER`."""
    import json
    import shutil

    from ephysflow.contracts import write_table_pair
    from ephysflow.downstream import SubjectInferenceEngine, bundle_lock_path, load_canonical_bundle
    from ephysflow.provenance import full_sha256, write_run_manifest

    bnd = load_canonical_bundle(locked_ephys_derivatives, verify_hashes=True)
    inf = SubjectInferenceEngine(bnd.recordings, experimental_design=bnd.experimental_design, minimum_n_for_test=6)

    out_ok = tmp_path / "pb3_r20_ok"
    run_region_lfp_coupling(locked_ephys_derivatives, out_ok)
    ok0, issues0 = validate_custom_analysis_dir(out_ok, locked_ephys_derivatives)
    assert ok0, f"Genuine output failed: {issues0}"

    # (#7) Tamper channel-level `lfp_region_band_channels` (multiply 1st theta row power & fraction by 3!)
    out_ch_tamper = tmp_path / "pb3_r20_ch_tamper"
    shutil.copytree(out_ok, out_ch_tamper)
    ch_bp = pd.read_parquet(out_ch_tamper / "lfp_region_band_channels.parquet")
    t_idx = ch_bp.index[ch_bp["band"].astype(str) == "theta_4_8"][0]
    ch_bp.loc[t_idx, "band_power"] = float(ch_bp.loc[t_idx, "band_power"]) * 3.0
    ch_bp.loc[t_idx, "band_power_fraction"] = float(ch_bp.loc[t_idx, "band_power_fraction"]) * 3.0
    written_t = write_table_pair(out_ch_tamper, "lfp_region_band_channels", ch_bp)
    mf_t_p = out_ch_tamper / "run_manifest.json"
    mf_t = json.loads(mf_t_p.read_text(encoding="utf-8"))
    for pf in written_t:
        mf_t["extra"]["output_fingerprints"][pf.name] = full_sha256(pf)
    mf_t_p.write_text(json.dumps(mf_t, indent=2), encoding="utf-8")

    ok_t, issues_t = validate_custom_analysis_dir(out_ch_tamper, locked_ephys_derivatives)
    codes_t = {i["code"] for i in issues_t}
    assert not ok_t, "Validator accepted tampered channel-level lfp_region_band_channels!"
    assert "LFP_BAND_POWER_MISMATCH" in codes_t, codes_t

    # (#8) Pre-declared single-band custom analysis (`band='theta_4_8'`) across all 6 animals MUST PASS!
    bp_parts = [bnd.lfp_band_power(rid) for rid in bnd.recording_ids]
    bp_theta_ch = pd.concat(bp_parts, ignore_index=True)
    bp_theta_ch = bp_theta_ch.loc[bp_theta_ch["band"].astype(str) == "theta_4_8"].copy().reset_index(drop=True)
    anim_theta = inf.aggregate_to_inference_units(bp_theta_ch, label_column="band")
    stat_theta = inf.compare_groups(anim_theta, value_column="band_power_fraction")

    out_single_band = tmp_path / "custom_theta_only"
    out_single_band.mkdir()
    files_sb = [
        *write_table_pair(out_single_band, "lfp_band_channels", bp_theta_ch),
        *write_table_pair(out_single_band, "animal_lfp_bands", anim_theta),
        *write_table_pair(out_single_band, "lfp_band_statistics", stat_theta),
    ]
    write_run_manifest(
        out_single_band / "run_manifest.json",
        command="custom:theta_only_band_power",
        inputs=[bundle_lock_path(locked_ephys_derivatives)],
        config={"band": "theta_4_8", "minimum_n_for_test": 6},
        extra={
            "produced_files": [p.name for p in files_sb],
            "output_fingerprints": {p.name: full_sha256(p) for p in files_sb},
        },
        pinned_input_fingerprints=bnd.pinned_input_fingerprints,
    )
    ok_sb, issues_sb = validate_custom_analysis_dir(out_single_band, locked_ephys_derivatives)
    assert ok_sb, f"Valid pre-declared single-band custom analysis was rejected: {issues_sb}"

    # Declaring an unknown band MUST fail with INVALID_BAND_FILTER!
    out_bad_band = tmp_path / "custom_unknown_band"
    shutil.copytree(out_single_band, out_bad_band)
    mf_bb_p = out_bad_band / "run_manifest.json"
    mf_bb = json.loads(mf_bb_p.read_text(encoding="utf-8"))
    mf_bb["config"]["band"] = "nonexistent_band_99"
    mf_bb_p.write_text(json.dumps(mf_bb, indent=2), encoding="utf-8")
    ok_bb, issues_bb = validate_custom_analysis_dir(out_bad_band, locked_ephys_derivatives)
    assert not ok_bb and any(i["code"] == "INVALID_BAND_FILTER" for i in issues_bb), issues_bb

    # (#1 Agent) Trailing-whitespace duplicate animal rows MUST fail with DUPLICATE_INFERENCE_ROWS!
    out_ws = tmp_path / "custom_ws_dup_animal"
    shutil.copytree(out_single_band, out_ws)
    anim_ws = pd.concat(
        [anim_theta, anim_theta.assign(inference_unit_id=anim_theta["inference_unit_id"].astype(str) + " ")],
        ignore_index=True,
    )
    written_ws = write_table_pair(out_ws, "animal_lfp_bands", anim_ws)
    mf_ws_p = out_ws / "run_manifest.json"
    mf_ws = json.loads(mf_ws_p.read_text(encoding="utf-8"))
    for pf in written_ws:
        mf_ws["extra"]["output_fingerprints"][pf.name] = full_sha256(pf)
    mf_ws_p.write_text(json.dumps(mf_ws, indent=2), encoding="utf-8")
    ok_ws, issues_ws = validate_custom_analysis_dir(out_ws, locked_ephys_derivatives)
    codes_ws = {i["code"] for i in issues_ws}
    assert not ok_ws, "Validator accepted trailing-whitespace duplicate animal IDs!"
    assert "DUPLICATE_INFERENCE_ROWS" in codes_ws, codes_ws


# ===========================================================================
# Round-21 External Audit Regressions (#7 Agent, #8, #9)
# ===========================================================================
def test_r21_7_8_9_validator_blocks_inf_out_of_scope_coupling_and_tampered_lfp_metadata(
    locked_ephys_derivatives: Path, tmp_path: Path
) -> None:
    """(#7 Agent) `+inf` value in animal or statistics table fails with `NON_FINITE_INF_VALUE`;
    (#8 Agent) Declaring single channel `channel_id='0'` while still exporting `lfp_region_pair_coupling`
    pairs fails with `LFP_COUPLING_MISMATCH`;
    (#9 Agent) Tampering band bounds (`lo_hz`/`hi_hz`), fabricating `region='CA1'` on unmapped channels,
    or setting `n_welch_segments=1` while retaining finite coherence ALL fail closed."""
    import json
    import shutil

    from ephysflow.contracts import write_table_pair
    from ephysflow.downstream import SubjectInferenceEngine, bundle_lock_path, load_canonical_bundle
    from ephysflow.provenance import full_sha256, write_run_manifest

    bnd = load_canonical_bundle(locked_ephys_derivatives, verify_hashes=True)
    out_ok = tmp_path / "pb3_r21_base"
    run_region_lfp_coupling(locked_ephys_derivatives, out_ok)
    ok0, issues0 = validate_custom_analysis_dir(out_ok, locked_ephys_derivatives)
    assert ok0, f"Genuine output failed: {issues0}"

    def _rehash(d: Path, files: list[Path]) -> None:
        mp = d / "run_manifest.json"
        m = json.loads(mp.read_text(encoding="utf-8"))
        for pf in files:
            m["extra"]["output_fingerprints"][pf.name] = full_sha256(pf)
        mp.write_text(json.dumps(m, indent=2), encoding="utf-8")

    # (#7 Agent) `+inf` in animal table & mean -> NON_FINITE_INF_VALUE!
    out_inf = tmp_path / "pb3_r21_inf"
    shutil.copytree(out_ok, out_inf)
    anim_inf = pd.read_parquet(out_inf / "animal_lfp_region_bands.parquet")
    anim_inf.loc[0, "band_power_fraction"] = float("inf")
    st_inf = pd.read_parquet(out_inf / "lfp_region_band_statistics.parquet")
    st_inf.loc[0, "mean_Vehicle"] = float("inf")
    _rehash(
        out_inf,
        [*write_table_pair(out_inf, "animal_lfp_region_bands", anim_inf), *write_table_pair(out_inf, "lfp_region_band_statistics", st_inf)],
    )
    ok_i, issues_i = validate_custom_analysis_dir(out_inf, locked_ephys_derivatives)
    assert not ok_i and any(i["code"] == "NON_FINITE_INF_VALUE" for i in issues_i), issues_i

    # (#8 Agent) Declare single channel in manifest while keeping pair coupling table -> LFP_COUPLING_MISMATCH!
    out_sc = tmp_path / "pb3_r21_single_ch_with_coupling"
    shutil.copytree(out_ok, out_sc)
    ch_bp = pd.read_parquet(out_sc / "lfp_region_band_channels.parquet")
    first_ch = str(ch_bp["channel_id"].iloc[0])
    mp_sc = out_sc / "run_manifest.json"
    m_sc = json.loads(mp_sc.read_text(encoding="utf-8"))
    m_sc["config"]["channel_id"] = first_ch
    mp_sc.write_text(json.dumps(m_sc, indent=2), encoding="utf-8")
    ok_sc, issues_sc = validate_custom_analysis_dir(out_sc, locked_ephys_derivatives)
    assert not ok_sc and any(i["code"] == "LFP_COUPLING_MISMATCH" for i in issues_sc), issues_sc

    # (#9a) Tamper theta_4_8 bounds band_lo_hz/band_hi_hz to (8, 12) -> LFP_BAND_POWER_MISMATCH!
    out_bnds = tmp_path / "pb3_r21_bad_bounds"
    shutil.copytree(out_ok, out_bnds)
    ch_b = pd.read_parquet(out_bnds / "lfp_region_band_channels.parquet")
    m_th = ch_b["band"].astype(str) == "theta_4_8"
    ch_b.loc[m_th, "band_lo_hz"] = 8.0
    ch_b.loc[m_th, "band_hi_hz"] = 12.0
    _rehash(out_bnds, list(write_table_pair(out_bnds, "lfp_region_band_channels", ch_b)))
    ok_b, issues_b = validate_custom_analysis_dir(out_bnds, locked_ephys_derivatives)
    assert not ok_b and any(i["code"] == "LFP_BAND_POWER_MISMATCH" for i in issues_b), issues_b

    # (#9b) Fabricate region='CA1' on a channel (both mapped AND unmapped/empty-regions cohort!) -> REGION_MAPPING_MISMATCH!
    out_reg = tmp_path / "pb3_r21_fake_region"
    shutil.copytree(out_ok, out_reg)
    ch_r = pd.read_parquet(out_reg / "lfp_region_band_channels.parquet")
    ch_r.loc[0, "region"] = "CA1"
    _rehash(out_reg, list(write_table_pair(out_reg, "lfp_region_band_channels", ch_r)))
    ok_r, issues_r = validate_custom_analysis_dir(out_reg, locked_ephys_derivatives)
    assert not ok_r and any(i["code"] == "REGION_MAPPING_MISMATCH" for i in issues_r), issues_r

    # Also test when bundle.regions is completely empty (all channels unmapped -> fabricating 'CA1' MUST fail!)
    import sys as _sys
    from unittest.mock import patch as _patch
    empty_reg_bundle = load_canonical_bundle(locked_ephys_derivatives, verify_hashes=True)
    empty_reg_bundle.regions = pd.DataFrame(columns=["recording_id", "stream_id", "channel_id", "region"])
    _val_mod = _sys.modules[validate_custom_analysis_dir.__module__]
    with _patch.object(_val_mod, "load_canonical_bundle", return_value=empty_reg_bundle):
        ok_unm, issues_unm = validate_custom_analysis_dir(out_reg, locked_ephys_derivatives)
    assert not ok_unm and any(i["code"] == "REGION_MAPPING_MISMATCH" for i in issues_unm), issues_unm

    # (#9c) Tamper n_welch_segments to 1 while retaining finite coherence -> LFP_COUPLING_MISMATCH!
    cpl_path = out_ok / "lfp_region_pair_coupling.parquet"
    if cpl_path.is_file():
        out_nw = tmp_path / "pb3_r21_bad_nwelch"
        shutil.copytree(out_ok, out_nw)
        cpl_nw = pd.read_parquet(out_nw / "lfp_region_pair_coupling.parquet")
        cpl_nw["n_welch_segments"] = 1
        _rehash(out_nw, list(write_table_pair(out_nw, "lfp_region_pair_coupling", cpl_nw)))
        ok_nw, issues_nw = validate_custom_analysis_dir(out_nw, locked_ephys_derivatives)
        assert not ok_nw and any(i["code"] == "LFP_COUPLING_MISMATCH" for i in issues_nw), issues_nw


# ===========================================================================
# Round-22 External Audit Regressions (#5 & #6 Agent Validator)
# ===========================================================================
def test_r22_5_6_validator_rejects_foreign_coupling_on_empty_bundle_and_accepts_partial_filtered_cohort(
    locked_ephys_derivatives: Path, tmp_path: Path
) -> None:
    """(#5) When locked bundle has 0 coupling rows across all 6 recordings, smuggling in coupling tables
    from another recording MUST FAIL with `LFP_COUPLING_MISMATCH`;
    (#6) When per-recording `lfp_channel_ids` gives 5 recordings 2 channels and 1 recording 1 channel,
    exporting the exact 5-animal coupling subset MUST PASS with 0 issues."""
    import json
    import shutil
    import sys as _sys
    from unittest.mock import patch as _patch

    from ephysflow.contracts import write_table_pair
    from ephysflow.downstream import SubjectInferenceEngine, bundle_lock_path, load_canonical_bundle
    from ephysflow.provenance import full_sha256, write_run_manifest

    bnd = load_canonical_bundle(locked_ephys_derivatives, verify_hashes=True)
    out_ok = tmp_path / "pb3_r22_src"
    run_region_lfp_coupling(locked_ephys_derivatives, out_ok)
    assert (out_ok / "lfp_region_pair_coupling.parquet").is_file()

    # (#5) Locked bundle with 0 coupling rows MUST reject smuggled coupling tables from `out_ok`!
    empty_cpl_bundle = load_canonical_bundle(locked_ephys_derivatives, verify_hashes=True)
    empty_cpl_bundle.lfp_coupling = lambda rid: None  # type: ignore[method-assign]
    _val_mod = _sys.modules[validate_custom_analysis_dir.__module__]
    with _patch.object(_val_mod, "load_canonical_bundle", return_value=empty_cpl_bundle):
        ok_empty, issues_empty = validate_custom_analysis_dir(out_ok, locked_ephys_derivatives)
    assert not ok_empty and any(i["code"] == "LFP_COUPLING_MISMATCH" for i in issues_empty), issues_empty

    # (#6) Per-recording filter: 1 recording selects 1 channel (no pairs), 5 recordings select 2 channels!
    rids = list(bnd.recording_ids)
    assert len(rids) == 6
    ch_all = sorted(pd.concat([bnd.lfp_band_power(r) for r in rids], ignore_index=True)["channel_id"].astype(str).unique())
    assert len(ch_all) >= 2
    per_rec_ch = {rids[0]: [ch_all[0]], **{r: ch_all[:2] for r in rids[1:]}}

    cpl_5_parts = []
    for r in rids[1:]:
        cp = bnd.lfp_coupling(r)
        assert cp is not None and not cp.empty
        cp_f = cp.loc[cp["channel_i"].astype(str).isin(ch_all[:2]) & cp["channel_j"].astype(str).isin(ch_all[:2])].copy()
        cpl_5_parts.append(cp_f)
    cpl_5 = pd.concat(cpl_5_parts, ignore_index=True)
    cpl_for_agg = cpl_5.assign(channel_id=cpl_5["channel_i"].astype(str) + "|" + cpl_5["channel_j"].astype(str))
    inf = SubjectInferenceEngine(bnd.recordings, experimental_design=bnd.experimental_design, minimum_n_for_test=6)
    anim_cpl_5 = inf.aggregate_to_inference_units(cpl_for_agg, label_column="band")
    stat_cpl_5 = inf.compare_groups(anim_cpl_5, value_column="coherence")
    assert anim_cpl_5["inference_unit_id"].nunique() == 5

    out_partial = tmp_path / "custom_partial_5_animals_cpl"
    out_partial.mkdir()
    files_p = [
        *write_table_pair(out_partial, "lfp_region_pair_coupling", cpl_5),
        *write_table_pair(out_partial, "animal_lfp_coupling", anim_cpl_5),
        *write_table_pair(out_partial, "lfp_coupling_statistics", stat_cpl_5),
    ]
    write_run_manifest(
        out_partial / "run_manifest.json",
        command="custom:partial_per_rec_coupling",
        inputs=[bundle_lock_path(locked_ephys_derivatives)],
        config={"lfp_channel_ids": per_rec_ch, "minimum_n_for_test": 6},
        extra={
            "produced_files": [p.name for p in files_p],
            "output_fingerprints": {p.name: full_sha256(p) for p in files_p},
        },
        pinned_input_fingerprints=bnd.pinned_input_fingerprints,
    )
    ok_p, issues_p = validate_custom_analysis_dir(out_partial, locked_ephys_derivatives)
    assert ok_p, f"Valid 5-of-6 filtered partial-cohort coupling output was rejected: {issues_p}"


def test_publication_preset_uses_locked_roster_and_passes_exit_validator(
    locked_ephys_derivatives: Path, tmp_path: Path
) -> None:
    import json
    from playbooks import publication_figures

    dest = tmp_path / "paper"
    publication_figures.run(locked_ephys_derivatives, dest, event_name="stim")
    manifest = json.loads((dest / "run_manifest.json").read_text())
    for stem in ("publication_population", "publication_examples"):
        info = json.loads((dest / f"{stem}.json").read_text())
        assert all((dest / source).is_file() for source in info["source_tables"])
        for ext in ("png", "pdf", "svg"):
            assert f"figures/{stem}.{ext}" in manifest["extra"]["output_fingerprints"]
    roster = pd.read_parquet(dest / "example_selection.parquet")
    assert roster.example_id.notna().sum() == 2
    assert roster.loc[roster.example_id.notna(), "animal_id"].nunique() == 2
    ok, issues = validate_custom_analysis_dir(dest, locked_ephys_derivatives)
    assert ok, issues
    with pytest.raises(ValueError, match="locked"):
        publication_figures.run(locked_ephys_derivatives, dest, event_name="stim", example_unit=["bad"])
    assert manifest == json.loads((dest / "run_manifest.json").read_text())
    publication_figures.run(locked_ephys_derivatives, dest, event_name="stim", preset="population")
    assert not (dest / "publication_examples.json").exists()
    assert not (dest / "figures/publication_examples.pdf").exists()


def test_publication_gallery_rejects_changed_files_and_mixed_locks(tmp_path: Path, monkeypatch) -> None:
    from ephysflow.provenance import full_sha256, write_run_manifest
    from scripts.publication_gallery import _plates

    lock = tmp_path / "study" / "lock.json"
    lock.parent.mkdir()
    lock.write_text("{}")
    other = tmp_path / "second.json"
    other.write_text('{"scope":"other"}')
    folder = tmp_path / "figures-run"
    (folder / "figures").mkdir(parents=True)
    for extension in ("png", "svg", "pdf"):
        (folder / "figures" / f"publication_population.{extension}").write_bytes(b"test")
    (folder / "data.csv").write_text("unit\nx\n")
    (folder / "publication_population.json").write_text(
        '{"preset":"population","caption":"Example","source_tables":["data.csv"]}'
    )
    hashes = {p.relative_to(folder).as_posix(): full_sha256(p) for p in folder.rglob("*") if p.is_file()}
    write_run_manifest(folder / "run_manifest.json", "test", [lock], {}, extra={"output_fingerprints": hashes})
    assert len(list(_plates(folder, lock))) == 1
    monkeypatch.chdir(tmp_path)
    assert len(list(_plates(Path(folder.name),lock.relative_to(tmp_path))))==1
    with pytest.raises(ValueError, match="mix locks"):
        list(_plates(folder, other))
    (folder / "data.csv").write_text("unit\ny\n")
    with pytest.raises(ValueError, match="Unverified"):
        list(_plates(folder, lock))


def test_advanced_contract_preserves_roster_and_masks(locked_ephys_derivatives, tmp_path):
    from ephysflow.downstream.advanced import run_advanced

    script = Path(__file__).resolve().parents[1] / "playbooks/advanced_analysis.py"
    out = tmp_path / "advanced"
    result = run_advanced(locked_ephys_derivatives, out, event_name="stim", script_path=script)
    ok, issues = validate_custom_analysis_dir(out, locked_ephys_derivatives, script_path=script, require_script=True)
    assert ok, issues
    assert result["n_units"] and (out / "joint_profiles.csv").exists()
    trials = pd.read_parquet(out / "trial_coverage.parquet")
    trials.loc[0, "observed_units"] += 1
    trials.to_parquet(out / "trial_coverage.parquet", index=False)
    trials.to_csv(out / "trial_coverage.csv", index=False)
    ok, issues = validate_custom_analysis_dir(out, locked_ephys_derivatives)
    assert not ok and any(v["code"] == "ADVANCED_CONTRACT" for v in issues), issues


def test_advanced_validator_recomputes_prediction_score():
    from scripts.validator.advanced import _prediction

    y = np.array(["a", "b"] * 15)
    ids = np.arange(30)
    trials = pd.DataFrame(dict(stimulus_id=ids, onset_s=ids, condition=y, all_units_observed=True))
    data = {
        "prediction_trials": pd.DataFrame(dict(stimulus_id=ids, fold=ids // 10, observed=y, prediction=y)),
        "prediction_scores": pd.DataFrame([dict(n_units=3, n_trials=30, metric="balanced_accuracy", heldout=1.0)]),
        "prediction_confusion": pd.DataFrame(dict(observed=list("aabb"), prediction=list("abab"), n=[15, 0, 0, 15])),
    }

    def get(name, _):
        return data[name]

    _prediction(get, 1, trials, None, False, 3)
    data["prediction_scores"].loc[0, "heldout"] = 0.5
    with pytest.raises(ValueError, match="score mismatch"):
        _prediction(get, 1, trials, None, False, 3)


def test_mixed_phase_pairing_and_audited_exclusions(
    locked_ephys_derivatives, tmp_path, monkeypatch
):
    import json
    from ephysflow.core.bundle import CanonicalEphysBundle

    original = CanonicalEphysBundle.event_pre_onset_phases

    def ambiguous_second_wire(self, rid):
        frame = original(self, rid).copy()
        ids = sorted(frame.channel_id.unique())
        assert len(ids) == 2
        frame.loc[frame.channel_id == ids[1], "channel_id"] = "FP99"
        return frame

    monkeypatch.setattr(
        CanonicalEphysBundle, "event_pre_onset_phases", ambiguous_second_wire
    )
    dest = tmp_path / "phase_mixed"
    run_region_lfp_coupling(locked_ephys_derivatives, dest)
    m = dest / "run_manifest.json"
    mf = json.loads(m.read_text())
    assert len(mf["extra"]["unpaired_phase_units"]) == 6
    assert len(pd.read_parquet(dest / "unit_phase_evoked_summary.parquet")) == 6
    ok, issues = validate_custom_analysis_dir(dest, locked_ephys_derivatives)
    assert ok, issues
    mf["extra"]["unpaired_phase_units"].pop()
    m.write_text(json.dumps(mf))
    ok, issues = validate_custom_analysis_dir(dest, locked_ephys_derivatives)
    assert not ok and any(v["code"] == "PHASE_EVOKED_GRID_MISMATCH" for v in issues)


def test_advanced_rejects_rewritten_command_tier_and_missing_family(
    locked_ephys_derivatives, tmp_path
):
    import json
    from ephysflow.downstream.advanced import run_advanced
    from ephysflow.provenance import canonical_json_sha256, full_sha256

    dest = tmp_path / "advanced"
    run_advanced(locked_ephys_derivatives, dest, event_name="stim")
    path = dest / "run_manifest.json"
    original = path.read_text()
    for corruption in ["command", "tier", "family"]:
        mf = json.loads(original)
        if corruption == "command":
            mf["command"] = "custom:other"
        elif corruption == "tier":
            mf["config"]["tier"] = "p2"
            mf["config_sha256"] = canonical_json_sha256(mf["config"])
        else:
            sub = pd.read_parquet(dest / "animal_group_profiles.parquet").query(
                "family!='response'"
            )
            sub.to_parquet(dest / "animal_group_profiles.parquet", index=False)
            sub.to_csv(dest / "animal_group_profiles.csv", index=False)
            for name in ["animal_group_profiles.parquet", "animal_group_profiles.csv"]:
                mf["extra"]["output_fingerprints"][name] = full_sha256(dest / name)
        path.write_text(json.dumps(mf))
        ok, issues = validate_custom_analysis_dir(dest, locked_ephys_derivatives)
        assert not ok and any(v["code"] == "ADVANCED_CONTRACT" for v in issues), issues


def test_advanced_rejects_missing_dpca_and_invalid_csd(monkeypatch):
    from types import SimpleNamespace
    from scripts.validator.advanced import _demixed, _spatial
    from ephysflow.downstream.advanced import spatial

    s = SimpleNamespace(
        rid="r",
        events=pd.DataFrame({"event_name": list("aaabbb")}),
        rates=np.random.default_rng(8).normal(size=(6, 3, 6)),
        common=np.ones(6, dtype=bool),
        edges=np.arange(4),
    )
    with pytest.raises(ValueError, match="Missing or unexpected demixed"):
        _demixed(s, pd.DataFrame(), [])
    row = dict(
        condition="A",
        region="R",
        shank="",
        column_um=0,
        coordinate_um=40,
        axis="y_um",
        spacing_um=40,
        contact="c2",
        lower="c1",
        upper="c3",
        center_s=0.1,
        n_trials=2,
        relative_csd_uv_mm2=1000,
        baseline_uv_mm2=400,
        change_uv_mm2=600,
    )

    def reference(bundle, session, output, *args):
        output["laminar_csd"].append(row)

    monkeypatch.setattr(spatial, "spatial", reference)
    cfg = dict(csd_axis="y_um", baseline_start_s=-0.2, baseline_stop_s=0)
    for ref, changes, message in [
        ("common_average", {}, "requires native"),
        ("none", dict(upper="c4"), "geometry"),
        ("hardware_native", dict(change_uv_mm2=50), "values disagree"),
    ]:
        bundle = SimpleNamespace(
            lfp_traces=lambda rid, mode=ref: dict(rereference_mode=mode),
            recordings=pd.DataFrame(
                dict(recording_id=["r"], lfp_input_reference=["hardware_native"])
            ),
            lfp_source_domain=lambda rid: "LFP",
        )
        data = pd.DataFrame([{**row, **changes}])
        with pytest.raises(ValueError, match=message):
            _spatial(bundle, s, cfg, 1, {"csd"}, lambda *args, frame=data: frame)


def test_prediction_controls_recompute_every_shift_and_percentile():
    from types import SimpleNamespace
    from scripts.validator.advanced import _controls
    from ephysflow.downstream.advanced.models import folds, shift_scores

    rng = np.random.default_rng(42)
    full = rng.poisson(2, size=(30, 4))
    y = np.array(["A", "B"] * 15)
    s = SimpleNamespace(
        events=pd.DataFrame(dict(event_name=y)),
        common=np.ones(30, bool),
        counts=full[:, None, :],
        edges=np.array([0, 1]),
    )
    shifts = pd.DataFrame(
        shift_scores(full, y, folds(y), False, 42), columns=["lag_trials", "score"]
    )
    row = pd.Series(
        dict(
            n_shifts=len(shifts),
            heldout=0.6,
            shift_mean=shifts.score.mean(),
            shift_q95=shifts.score.quantile(0.95, interpolation="higher"),
            shift_p=(1 + (shifts.score >= 0.6).sum()) / (1 + len(shifts)),
        )
    )
    _controls(s, None, False, 42, row, shifts)
    with pytest.raises(ValueError, match="Invalid shift"):
        _controls(s, None, False, 42, row, shifts.assign(lag_trials=1))
    row.shift_q95 += 0.1
    with pytest.raises(ValueError, match="statistics mismatch"):
        _controls(s, None, False, 42, row, shifts)


def test_gallery_links_across_symlink_and_empty_lock(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from scripts import publication_gallery as gallery

    real = tmp_path / "level" / "report"
    real.mkdir(parents=True)
    alias = tmp_path / "alias"
    alias.symlink_to(real, target_is_directory=True)
    folder = real / "data"
    folder.mkdir()
    photo = folder / "p.png"
    photo.write_bytes(b"image")
    d = SimpleNamespace(
        recording_ids=["r"],
        entry=lambda rid: {"unit_scope": "primary"},
        lock_path=real / "lock",
        lock_sha256="1234",
    )
    monkeypatch.setattr(gallery, "load_canonical_bundle", lambda *a, **k: d)
    monkeypatch.setattr(
        gallery, "_plates", lambda f, l: [("p", "c", [photo], [f / "p.csv"], "command")]
    )
    gallery.render(real, alias / "index.html", [alias / "data"])
    assert 'href="data/p.csv"' in (real / "index.html").read_text()
    d.recording_ids = []
    with pytest.raises(ValueError, match="No recordings"):
        gallery.render(real, alias / "empty.html", [folder])


def test_publication_dual_event_overlap_and_trial_order(
    partial_stim_derivatives, tmp_path
):
    import json
    from ephysflow.provenance import canonical_json_sha256, full_sha256

    deriv = partial_stim_derivatives
    from playbooks import publication_figures

    dest = tmp_path / "both_events"
    publication_figures.run(deriv, dest, event_name="stim", compare_event="probe")
    valid, problems = validate_custom_analysis_dir(dest, deriv)
    assert valid, problems
    frame = pd.read_parquet(dest / "event_trials.parquet")
    assert set(frame.loc[frame.event_name == "probe", "trial_index"]) == {1}
    assert frame.recording_id.nunique() == 5
    manifest = dest / "run_manifest.json"
    original = manifest.read_text()
    mf = json.loads(original)
    mf["config"]["check_cross_event_names"] = False
    mf["config_sha256"] = canonical_json_sha256(mf["config"])
    manifest.write_text(json.dumps(mf))
    valid, errors = validate_custom_analysis_dir(dest, deriv)
    assert not valid and any(p["code"] == "INVALID_EVENT_FILTER" for p in errors)
    manifest.write_text(original)
    assert frame.groupby("event_name").size().to_dict() == {"stim": 12, "probe": 8}
    for changed in (frame.loc[frame.event_name == "stim"], frame.assign(trial_index=0)):
        mf = json.loads((dest / "run_manifest.json").read_text())
        changed.to_parquet(dest / "event_trials.parquet", index=False)
        changed.to_csv(dest / "event_trials.csv", index=False)
        for name in ["event_trials.csv", "event_trials.parquet"]:
            mf["extra"]["output_fingerprints"][name] = full_sha256(dest / name)
        (dest / "run_manifest.json").write_text(json.dumps(mf))
        ok, errors = validate_custom_analysis_dir(dest, deriv)
        assert not ok and any(
            p["code"] in {"MISSING_PROTOCOL_EVENTS", "EVENT_ATTRIBUTION_MISMATCH"}
            for p in errors
        ), errors


def test_noevent_advanced_audit_rejects_invalid_window_and_axis(
    locked_ephys_derivatives, tmp_path
):
    import json
    from ephysflow.downstream.advanced import run_advanced
    from ephysflow.provenance import canonical_json_sha256

    dest = tmp_path / "noevent"
    run_advanced(locked_ephys_derivatives, dest, tier="p2")
    path = dest / "run_manifest.json"
    original = path.read_text()
    ok, issues = validate_custom_analysis_dir(dest, locked_ephys_derivatives)
    assert ok, issues
    for field, value in [
        ("baseline_stop_s", 0.1),
        ("baseline_start_s", 0),
        ("csd_axis", "z_um"),
        ("post_s", 0.155),
        ("bin_s", 0),
        ("bin_s", 0.1),
        ("post_s", 5),
    ]:
        mf = json.loads(original)
        mf["config"][field] = value
        mf["config_sha256"] = canonical_json_sha256(mf["config"])
        path.write_text(json.dumps(mf))
        ok, issues = validate_custom_analysis_dir(dest, locked_ephys_derivatives)
        assert not ok and any(item["code"] == "ADVANCED_CONTRACT" for item in issues), (
            issues
        )


def test_directory_audit_invalid_counts_and_mixed_scopes(
    locked_ephys_derivatives, tmp_path, monkeypatch
):
    from scripts.validator import directory_audit
    from ephysflow.downstream import load_canonical_bundle
    from playbooks import publication_figures

    dest = tmp_path / "ordinary"
    publication_figures.run(
        locked_ephys_derivatives, dest, event_name="stim", preset="population"
    )
    bundle = load_canonical_bundle(locked_ephys_derivatives, verify_hashes=True)
    monkeypatch.setattr(
        directory_audit, "load_canonical_bundle", lambda *a, **kw: bundle
    )
    for rid in bundle.recording_ids:
        bundle.entry(rid).update(unit_scope="primary", retained_by_grade={"A": 2})
    curated = bundle.curated_units
    monkeypatch.setattr(
        bundle, "curated_units", lambda rid: curated(rid).assign(quality_grade="A")
    )
    row = bundle.entry(bundle.recording_ids[0])
    for bad in [None, [], {"A": "2"}, {"A": -1}, {"A": 1, "B": 1}]:
        row["retained_by_grade"] = bad
        ok, issues = validate_custom_analysis_dir(dest, locked_ephys_derivatives)
        assert not ok and any(v["code"] == "INCOMPLETE_REVIEW_SCOPE" for v in issues), (
            issues
        )
    row.update(unit_scope="extended", retained_by_grade={"A": 2})
    ok, issues = validate_custom_analysis_dir(dest, locked_ephys_derivatives)
    assert not ok and any(v["code"] == "INVALID_REVIEW_SCOPE" for v in issues), issues


def test_gallery_malformed_metadata(tmp_path):
    import json
    from ephysflow.provenance import full_sha256, write_run_manifest
    from scripts.publication_gallery import _plates

    lock = tmp_path / "lock.json"
    lock.write_text("{}")
    dest = tmp_path / "plots"
    (dest / "figures").mkdir(parents=True)
    for ext in ("pdf", "png", "svg"):
        (dest / f"figures/publication_examples.{ext}").write_bytes(b"a")
    for info in [
        None,
        [],
        {"source_tables": "data.csv"},
        dict(preset="examples", source_tables=[{}], caption="ok"),
    ]:
        (dest / "publication_examples.json").write_text(json.dumps(info))
        hashes = {
            p.relative_to(dest).as_posix(): full_sha256(p)
            for p in dest.rglob("*")
            if p.is_file() and p.name != "run_manifest.json"
        }
        write_run_manifest(
            dest / "run_manifest.json",
            "test",
            [lock],
            {},
            extra={"output_fingerprints": hashes},
        )
        with pytest.raises(ValueError, match="metadata"):
            list(_plates(dest, lock))
    manifest = dest / "run_manifest.json"
    manifest.write_text(json.dumps(dict(json.loads(manifest.read_text()), extra=[])))
    with pytest.raises(ValueError, match="manifest"):
        list(_plates(dest, lock))
