"""Read-only legacy audit and v4 tamper checks on synthetic locked evidence."""

from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
from ephysflow.provenance import canonical_json_sha256

from ephysflow.downstream.quality import ExposureClock
from scripts.neuropixels_audit import audit
from scripts.validator.quality import check_pair_alerts, check_neuropixels


def example(monkeypatch, duplicate):
    units = pd.DataFrame(
        dict(
            unit_key=["a", "b"],
            profile_id=[1, 2],
            mask_key="one",
            quality_version=4,
            quality_profile="neuropixels",
            quality_grade="A",
            rp_status="supported",
            duplicate_alert=False,
            peer_overlap_alert=False,
            grade_at_90="A",
            grade_at_85="A",
            grade_at_80="A",
        )
    )
    policy = dict(
        profile="neuropixels",
        version=4,
        neuropixels_adc_mode="audit",
        min_local_separation=0.9,
    )
    units["min_local_separation"] = 0.90
    units["quality_policy_sha256"] = canonical_json_sha256(policy)
    a = np.arange(0.01, 12, 0.02)
    trains = {"a": a, "b": a + 0.0001 if duplicate else a + 0.006}
    clock = SimpleNamespace(
        active_start_s=0.0,
        active_stop_s=12.0,
        clean_spans=lambda *a, **kw: [(0.0, 12.0)],
    )
    monkeypatch.setattr(ExposureClock, "from_bundle", lambda *a, **kw: clock)
    bundle = SimpleNamespace(
        recording_ids=["r"],
        entry=lambda rid: dict(quality_policy=policy, unit_scope="primary"),
        curated_units=lambda rid: units,
        unit_spike_trains=lambda rid: trains,
    )
    return bundle, units, policy


def test_reviewed_roster_and_legacy_audit(monkeypatch):
    b, u, p = example(monkeypatch, True)
    with pytest.raises(ValueError, match="pair exceeds"):
        check_neuropixels(b, "r", u)
    p["version"] = 2
    with pytest.raises(ValueError, match="Missing"):
        check_neuropixels(b, "r", u)
    u["quality_version"] = 2
    u.drop(columns=["grade_at_90", "grade_at_85", "grade_at_80"], inplace=True)
    check_neuropixels(b, "r", u)
    result = audit(b)["recordings"][0]
    assert result["n_overlap_pairs"] == 1 and result["pairs"][0]["hits"] == 600
    assert (
        result["split_screen_status"] == "unavailable"
        and result["n_split_candidates"] is None
    )
    assert u.quality_grade.eq("A").all()


def test_evidence_not_optional(monkeypatch):
    b, u, p = example(monkeypatch, False)
    check_neuropixels(b, "r", u)
    for key, value in [
        ("grade_at_90", "B"),
        ("rp_status", "insufficient"),
        ("duplicate_alert", True),
        ("peer_overlap_alert", True),
        ("quality_version", 2),
        ("quality_policy_sha256", "stale"),
        ("duplicate_alert", "False"),
    ]:
        with pytest.raises(ValueError):
            check_neuropixels(b, "r", u.assign(**{key: value}))
    with pytest.raises(ValueError):
        check_neuropixels(b, "r", u.drop(columns="duplicate_alert"))


def test_pair_alert_checked_at_every_lag(monkeypatch):
    b, u, p = example(monkeypatch, True)
    session = SimpleNamespace(
        roster=u,
        rid="r",
        trains=b.unit_spike_trains("r"),
        spans={"a": [(0.0, 12.0)], "b": [(0.0, 12.0)]},
    )
    pairs = pd.DataFrame([dict(profile_a=1, profile_b=2, overlap_alert=True)])
    ccg = pd.concat([pairs] * 3, ignore_index=True)
    check_pair_alerts(session, pairs, ccg)
    ccg.loc[1, "overlap_alert"] = False
    with pytest.raises(ValueError, match="differ"):
        check_pair_alerts(session, pairs, ccg)
    with pytest.raises(ValueError, match="Missing"):
        check_pair_alerts(session, pairs.drop(columns="overlap_alert"), ccg)


def test_reviewed_merges_require_intact_ancestry_and_spikes():
    from ephysflow.pair_review import PIN, POLICY, TABLES, child_key, train_hash
    from scripts.validator.quality import check_pair_review

    sha = "1" * 64
    source = dict(policy=POLICY, manifest=sha, tables=dict.fromkeys(TABLES, sha))
    pair = dict(
        recording_id="r", unit_key_a="r__g__1", unit_key_b="r__g__2", mask_key="g"
    )
    child = child_key(pair)
    decision = dict(
        recording_id="r",
        unit_key_a="r__g__1",
        unit_key_b="r__g__2",
        reviewer="test",
        note="",
        decision="merge",
        evidence_sha256=canonical_json_sha256([source, pair]),
    )
    trains = {child: [0.2, 0.8]}
    step = dict(
        source=source,
        candidates=[pair],
        decisions=[decision],
        merged_train_sha256={child: train_hash(trains[child])},
    )
    state = dict(recording_id="r", policy=POLICY, pending=[], history=[step])
    entry = {PIN: sha, "artifacts": {"pair_review": {"sha256": sha}}}
    entry["split_screen"] = dict(
        policy=POLICY, rounds=1, n_candidates=1, n_merge=1, n_separate=0
    )
    bundle = SimpleNamespace(
        entry=lambda rid: entry,
        pair_review=lambda rid: state,
        unit_spike_trains=lambda rid: trains,
    )
    units = pd.DataFrame(
        [
            dict(
                unit_key=child,
                split_review_required=False,
                pair_review_sha256=sha,
                merge_parents='["r__g__1", "r__g__2"]',
            )
        ]
    )
    check_pair_review(bundle, "r", units)
    for change in [
        dict(merge_parents="[]"),
        dict(unit_key="r__g__1"),
        dict(split_review_required=True),
        dict(pair_review_sha256="0" * 64),
    ]:
        with pytest.raises(ValueError):
            check_pair_review(bundle, "r", units.assign(**change))
    entry["split_screen"]["n_merge"] = 0
    with pytest.raises(ValueError, match="summary"):
        check_pair_review(bundle, "r", units)
    entry["split_screen"]["n_merge"] = 1
    trains[child][0] = 0.21
    with pytest.raises(ValueError, match="spike train"):
        check_pair_review(bundle, "r", units)
    decision["reviewer"] = " "
    with pytest.raises(ValueError, match="reviewer"):
        check_pair_review(bundle, "r", units)
    del entry[PIN]
    with pytest.raises(ValueError, match="Unbound"):
        check_pair_review(bundle, "r", units)
