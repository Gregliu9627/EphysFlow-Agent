"""Check the Neuropixels scope without making or revising manual decisions."""

import pandas as pd

from ephysflow.provenance import canonical_json_sha256

from ephysflow.downstream.quality import reviewed_overlaps, session_overlaps


def check_neuropixels(bundle, rid, units):
    policy = bundle.entry(rid).get("quality_policy") or {}
    if not isinstance(policy, dict):
        raise ValueError("Invalid quality policy")
    v4 = "quality_version" in units and units.quality_version.eq(4).any()
    if policy.get("profile") != "neuropixels" or policy.get("version") != 4:
        if v4 or (len(units) and "grade_at_90" in units):
            raise ValueError("Missing Neuropixels v4 quality policy")
        return
    if units.empty:
        return
    fields = {
        "quality_profile",
        "quality_version",
        "min_local_separation",
        "quality_policy_sha256",
        "quality_grade",
        "duplicate_alert",
        "peer_overlap_alert",
        "rp_status",
        "grade_at_90",
        "grade_at_85",
        "grade_at_80",
    }
    if not fields <= set(units) or units[list(fields)].isna().any().any():
        raise ValueError("Missing Neuropixels evidence")
    if (
        not units.quality_profile.eq("neuropixels").all()
        or not units.quality_version.eq(4).all()
        or not units.quality_policy_sha256.eq(canonical_json_sha256(policy)).all()
        or not units.min_local_separation.eq(policy.get("min_local_separation")).all()
        or policy.get("neuropixels_adc_mode") not in ("audit", "guarded")
    ):
        raise ValueError("Inconsistent Neuropixels policy")
    for key in ["duplicate_alert", "peer_overlap_alert"]:
        if not pd.api.types.is_bool_dtype(units[key]):
            raise ValueError(f"Malformed {key}")
    a = units.quality_grade.eq("A")
    if (
        units.duplicate_alert.any()
        or (a & (units.peer_overlap_alert | units.rp_status.ne("supported"))).any()
        or not units.rp_status.isin(
            ["supported", "insufficient", "not_supported"]
        ).all()
    ):
        raise ValueError(
            "Overlap or refractory evidence contradicts the retained grade"
        )
    threshold = policy.get("min_local_separation")
    if type(threshold) not in (float, int) or not 0 < threshold < 1:
        raise ValueError("Invalid local separation threshold")
    for k in [90, 85, 80]:
        grades = units[f"grade_at_{k}"]
        if not grades.isin(["A", "B"]).all() or (
            threshold == k / 100 and not grades.eq(units.quality_grade).all()
        ):
            raise ValueError("Invalid Neuropixels grade preview")
    if not reviewed_overlaps(bundle, rid).empty:
        raise ValueError("Retained Neuropixels pair exceeds the overlap threshold")


def check_microwire(bundle, rid, units):
    """Verify v5 evidence without loading any rejected cluster or unlocked data."""
    policy = bundle.entry(rid).get("quality_policy") or {}
    if not isinstance(policy, dict):
        raise ValueError("Malformed quality policy")
    marked = "wire_target_alert" in units or (
        "quality_version" in units and units.quality_version.eq(5).any()
    )
    if policy.get("profile") != "microwire" or policy.get("version") != 5:
        if marked or "wire_screen" in policy:
            raise ValueError("Missing microwire quality policy")
        return
    from ephysflow.microwire import screen_policy

    if policy.get("wire_screen") != screen_policy():
        raise ValueError("Invalid microwire screening parameters")
    if units.empty or (
        "quality_grade" not in units
        and not marked
        and getattr(bundle, "sorter", "") == "mock_threshold"
        and bundle.entry(rid).get("unit_scope") == "legacy"
    ):
        return
    flags = ["wire_target_alert", "wire_peer_alert", "wire_shared_peak"]
    required = [
        "quality_version",
        "quality_policy_sha256",
        "quality_profile",
        "quality_grade",
        "unit_key",
        "peak_channel_id",
        "mask_key",
        "wire_scan_status",
        *flags,
    ]
    if not set(required) <= set(units) or units[required].isna().any().any():
        raise ValueError("Incomplete microwire evidence")
    if (
        not units.quality_version.eq(5).all()
        or not units.quality_profile.eq("microwire").all()
        or not units.quality_policy_sha256.eq(canonical_json_sha256(policy)).all()
        or not all(pd.api.types.is_bool_dtype(units[k]) for k in flags)
        or not units.wire_scan_status.str.startswith("shared peak")
        .eq(units.wire_shared_peak)
        .all()
        or units.wire_scan_status.nunique() != 1
    ):
        raise ValueError("Inconsistent microwire evidence")
    if (
        units.wire_target_alert.any()
        or (units.wire_peer_alert & units.quality_grade.eq("A")).any()
    ):
        raise ValueError("Cross-contact alert contradicts retained grade")
    pairs = reviewed_overlaps(bundle, rid)
    if (pairs.hits >= 2 * pairs.shift_max).any():
        raise ValueError("Unresolved cross-contact coincidence in retained trains")


def check_pair_alerts(s, pairs, ccg):
    # Pre-v4 non-Neuropixels tables have no overlap field.
    if all("overlap_alert" not in df for df in (pairs, ccg)) and (
        "quality_profile" not in s.roster
        or (
            not s.roster.quality_profile.eq("neuropixels").any()
            and "wire_target_alert" not in s.roster
        )
    ):
        return
    expected = session_overlaps(s)
    for frame in [pairs, ccg]:
        if (
            "overlap_alert" not in frame
            or not pd.api.types.is_bool_dtype(frame.overlap_alert)
            or frame.overlap_alert.isna().any()
        ):
            raise ValueError("Missing or invalid overlap alerts")
        flags = [(a, b) in expected for a, b in zip(frame.profile_a, frame.profile_b)]
        if flags != frame.overlap_alert.tolist() or sum(flags) < len(expected):
            raise ValueError("Pair overlap flags differ from locked spike trains")


def check_pair_review(bundle, rid, units):
    """Never require retrospective decisions on a legacy lock or load a neighbouring file."""
    from ephysflow.pair_review import PIN, check_roster, check_trains, check_summary

    entry = bundle.entry(rid)
    artifact = entry.get("artifacts", {}).get("pair_review")
    pin = entry.get(PIN)
    state = None
    if artifact is not None or pin is not None:
        if not pin or not isinstance(artifact, dict) or artifact.get("sha256") != pin:
            raise ValueError("Unbound pair review artifact")
        state = bundle.pair_review(rid)
    check_roster(units, state, pin, rid)
    check_summary(entry, state)
    if state:
        trains = bundle.unit_spike_trains(rid)
        if set(trains) != set(units.unit_key):
            raise ValueError("Pair review and spike roster differ")
        check_trains(trains, state)
