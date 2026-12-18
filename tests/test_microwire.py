"""Retained trains are authoritative even if both cross-contact flags are cleared."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from ephysflow.downstream.quality import ExposureClock, session_overlaps
from ephysflow.provenance import canonical_json_sha256
from ephysflow.sua_quality import quality_policy
from scripts.validator.quality import check_microwire


def test_wire_locked_roster_and_legacy(monkeypatch):
    p = quality_policy("microwire", {})
    u = pd.DataFrame(
        dict(
            unit_key=["a", "b"],
            peak_channel_id=["01", "02"],
            mask_key=["01", "02"],
            profile_id=[1, 2],
            quality_profile="microwire",
            quality_version=p["version"],
            quality_policy_sha256=canonical_json_sha256(p),
            quality_grade="A",
            wire_target_alert=False,
            wire_peer_alert=False,
            wire_shared_peak=True,
            wire_scan_status="shared peak",
        )
    )
    clock = SimpleNamespace(
        active_start_s=0.0,
        active_stop_s=12.0,
        clean_spans=lambda *a, **kw: [(0.0, 12.0)],
    )
    monkeypatch.setattr(ExposureClock, "from_bundle", lambda *a, **kw: clock)
    a = np.arange(0.1, 11.0, 0.019)
    trains = dict(a=a, b=a + 0.00012)
    bundle = SimpleNamespace(
        entry=lambda r: dict(quality_policy=p),
        curated_units=lambda r: u,
        unit_spike_trains=lambda r: trains,
    )
    check_microwire(bundle, "r", u)
    for change in [
        dict(wire_target_alert=True),
        dict(wire_peer_alert=True),
        dict(wire_shared_peak="true"),
        dict(quality_policy_sha256="bogus"),
    ]:
        with pytest.raises(ValueError):
            check_microwire(bundle, "r", u.assign(**change))
    trains["b"] = a + 0.0001
    with pytest.raises(ValueError, match="coincidence"):
        check_microwire(bundle, "r", u)
    session = SimpleNamespace(
        rid="r", roster=u, trains=trains, spans=dict.fromkeys(trains, [(0.0, 12.0)])
    )
    assert session_overlaps(session) == {(1, 2)}
    p["version"] = 3
    with pytest.raises(ValueError, match="policy"):
        check_microwire(bundle, "r", u)
    p.pop("wire_screen")
    old = u.drop(columns=[c for c in u if c.startswith("wire_")]).assign(
        quality_version=3
    )
    check_microwire(bundle, "r", old)
