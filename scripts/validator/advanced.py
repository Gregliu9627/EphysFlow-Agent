"""Cross-check advanced reports against curated units, locked event windows and out-of-fold rows."""

from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd


def _require(ok, detail):
    if not ok:
        raise ValueError(detail)


def _prediction(get, idx, trials, targets, continuous, n_units):
    obs = get("prediction_trials", idx)
    results = get("prediction_scores", idx)
    eligible = trials.loc[trials.all_units_observed].sort_values(
        "onset_s", kind="mergesort"
    )
    if targets is None:
        expected = eligible.condition
    else:
        expected = eligible.stimulus_id.astype(str).str.strip().map(targets).dropna()
        eligible = eligible.loc[expected.index]
    n = len(obs)
    _require(
        len(results) == 1 and n >= 18 and n == len(expected),
        "Incomplete prediction coverage",
    )
    row = results.iloc[0]
    _require(
        row.n_units == n_units and row.n_trials == n, "Prediction denominators changed"
    )
    _require(
        np.array_equal(eligible.stimulus_id, obs.stimulus_id),
        "Dropped or reordered held-out trials",
    )
    folds = np.concatenate(
        [np.full(len(v), i) for i, v in enumerate(np.array_split(np.arange(n), 3))]
    )
    _require(
        np.array_equal(obs.fold, folds), "Expected three contiguous prediction folds"
    )
    y = expected.to_numpy(float if continuous else str)
    pred = obs.prediction.to_numpy(float if continuous else str)
    _require(
        np.array_equal(y, obs.observed.to_numpy(y.dtype if continuous else str)),
        "Target mismatch",
    )
    if continuous:
        _require(np.std(y) > 0 and row.metric == "R2", "Invalid continuous metric")
        score = 1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)
    else:
        classes, counts = np.unique(y, return_counts=True)
        _require(
            len(classes) >= 2 and min(counts) >= 5 and set(pred) <= set(classes),
            "Invalid classes",
        )
        for k in range(3):
            ids = np.flatnonzero(folds == k)
            train = y[(np.arange(n) < ids[0] - 1) | (np.arange(n) > ids[-1] + 1)]
            _require(
                all(np.sum(train == v) >= 3 for v in classes),
                "Insufficient class coverage per fold",
            )
        _require(row.metric == "balanced_accuracy", "Invalid classification metric")
        score = np.mean([np.mean(pred[y == v] == v) for v in classes])
        cm = get("prediction_confusion", idx).pivot(
            index="observed", columns="prediction", values="n"
        )
        _require(
            np.array_equal(
                cm.loc[classes, classes],
                [[sum((y == a) & (pred == b)) for b in classes] for a in classes],
            ),
            "Confusion matrix mismatch",
        )
    _require(
        np.isfinite(score) and np.isclose(row.heldout, score, rtol=1e-8),
        "Held-out score mismatch",
    )


def check_advanced(out, bundle, manifest):
    from ephysflow.downstream.advanced import read_targets, validate_design
    from ephysflow.downstream.advanced.inputs import session, review_scope
    from ephysflow.downstream.advanced.profiles import embedding_features
    from ephysflow.provenance import canonical_json_sha256

    cfg = manifest["config"]
    _require(
        manifest.get("command") in ("analyze:advanced", "playbook:advanced_analysis"),
        "Invalid advanced command",
    )
    _require(
        manifest.get("config_sha256") == canonical_json_sha256(cfg),
        "Advanced configuration hash mismatch",
    )
    _require(cfg["scope"] == review_scope(bundle), "Wrong review scope")
    validate_design(
        cfg["tier"],
        cfg["baseline_start_s"],
        cfg["baseline_stop_s"],
        cfg["post_s"],
        cfg["bin_s"],
        cfg["csd_axis"],
        cfg["min_spikes"],
        cfg["min_trials"],
    )
    _require(
        isinstance(cfg["umap"], bool) and isinstance(cfg["continuous"], bool),
        "Expected Boolean options",
    )
    _require(
        not cfg.get("activity_phase")
        or cfg["activity_phase"] in set(bundle.epochs.phase),
        "Unknown activity phase",
    )
    _require(
        cfg.get("overlap_policy") == "exclude"
        and cfg.get("check_cross_event_names") is True,
        "Unsafe overlap policy",
    )
    _require(
        isinstance(cfg["events"], list)
        and len(cfg["events"]) <= 2
        and len(set(cfg["events"])) == len(cfg["events"])
        and all(isinstance(v, str) and v.strip() for v in cfg["events"])
        and set(cfg["events"]) <= set(bundle.events.event_name.astype(str).str.strip()),
        "Invalid protocol events",
    )
    _require(
        cfg["embedding_features"] == embedding_features(bool(cfg["events"])),
        "Incorrect embedding feature set",
    )
    plan = {
        "p0": (
            {"profiles", "activity", "umap"},
            {"profiles"},
            {
                "unit_profiles",
                "animal_profiles",
                "animal_group_profiles",
                "joint_profiles",
                "profile_acg",
                "profile_isi",
                "profile_curves",
                "profile_templates",
                "cluster_selection",
                "cluster_diagnostics",
            },
        ),
        "p1": (
            {"population", "ccg", "ensemble", "demixed_pca", "prediction"},
            {"population", "prediction"},
            {
                "population_path",
                "population_spectrum",
                "population_loadings",
                "ensemble_expression",
                "ensemble_weights",
                "ensemble_spectrum",
                "pair_ccg",
                "pair_synchrony",
                "state_distances",
                "encoding",
                "prediction_trials",
                "prediction_scores",
                "prediction_by_size",
                "prediction_shifts",
                "prediction_confusion",
                "prediction_time",
            },
        ),
        "p2": (
            {"regional", "regional_lags", "geometry", "csd"},
            {"regional", "geometry", "csd"},
            {"regional_lag", "regional_prediction", "spatial_positions", "laminar_csd"},
        ),
    }
    enabled = set(plan) if cfg["tier"] == "all" else {cfg["tier"]}
    allowed = set() if cfg["events"] else {"events"}
    required = allowed.copy()
    stems = {p.stem for p in out.glob("*.parquet")}
    for tier, (permitted, mandatory, outputs) in plan.items():
        if tier in enabled:
            allowed.update(permitted)
            required.update(mandatory)
        else:
            _require(
                not stems.intersection(outputs),
                f"Found {tier} outputs outside selected tier",
            )
    _require(not cfg.get("csd_axis") or "p2" in enabled, "CSD outside P2")
    _require(not cfg.get("umap") or "p0" in enabled, "UMAP outside P0")
    _require(
        not cfg.get("targets_path") or ("p1" in enabled and bool(cfg["events"])),
        "Prediction outside P1",
    )

    @lru_cache(maxsize=None)
    def table(name):
        return pd.read_parquet(out / (name + ".parquet"))

    def get(name, idx):
        data = table(name)
        result = data.loc[data.session_index == idx]
        _require(len(result), f"Missing {name} for session {idx}")
        return result

    target_file = cfg.get("targets_path")
    continuous = cfg["continuous"]
    if target_file:
        pin = manifest["input_fingerprints"][target_file]
        _require(
            Path(target_file).is_file() and pin["sha256"] == cfg["targets_sha256"],
            "Unbound targets",
        )
    labels, pin = read_targets(target_file, bundle, continuous)
    _require(pin.get("targets_sha256") == cfg.get("targets_sha256"), "Changed targets")

    cover = table("session_coverage")
    ids = set(bundle.recording_ids)
    _require(
        cover.session_index.is_unique
        and cover.recording_id.is_unique
        and set(cover.recording_id) == ids,
        "Session coverage mismatch",
    )
    n = int(cover.units.sum())
    status = table("analysis_status")
    _require(
        set(status.recording_id) == ids
        and not status.duplicated(["session_index", "module"]).any(),
        "Invalid module coverage",
    )
    _require(
        set(status.session_index) == set(cover.session_index)
        and set(status.module) <= allowed
        and set(status.state) <= {"computed", "insufficient", "disabled"},
        "Invalid advanced modules or sessions",
    )
    _require(n == manifest["extra"]["n_units"], "Wrong manifest unit count")
    for stem in (
        set().union(*(v[2] for v in plan.values())) | {"trial_coverage"}
    ) & stems:
        if stem in plan["p0"][2]:
            continue
        _require(
            set(table(stem).session_index) <= set(cover.session_index),
            f"Unexpected session in {stem}",
        )
    if not n:
        _require(
            not stems.intersection(plan["p0"][2] | {"profile_roster"}),
            "Unexpected unit tables for an empty roster",
        )
    if n:
        roster = table("profile_roster")
        _require(
            len(roster) == n
            and roster.profile_id.is_unique
            and roster.unit_key.is_unique,
            "Duplicate or missing profile IDs",
        )
        if cfg["tier"] in ("all", "p0"):
            profiles = table("unit_profiles")
            keys = [
                "profile_id",
                "recording_id",
                "unit_key",
                "region",
                "animal_id",
                "group",
                "peak_channel_id",
            ]
            _require(
                profiles[keys].equals(roster[keys]),
                "Profile roster disagrees with unit profiles",
            )
            joint = table("joint_profiles")
            _require(
                joint.groupby("recording_id").units.sum().to_dict()
                == dict(zip(cover.recording_id, cover.units)),
                "Joint profile denominators changed",
            )
            _groups(profiles, table("animal_group_profiles"), joint)
            for stem in (
                "animal_profiles",
                "profile_acg",
                "profile_isi",
                "profile_curves",
                "cluster_selection",
            ):
                _require(not table(stem).empty, f"Missing {stem} rows")
            selection = table("cluster_selection")
            _require(
                set(zip(selection.region, selection.family))
                == {
                    (r, f)
                    for r in profiles.region.unique()
                    for f in ("activity", "response", "waveform")
                },
                "Incomplete cluster diagnostics",
            )
    modules = dict(
        population="population_path",
        demixed_pca="population_path",
        ensemble="ensemble_spectrum",
        ccg="pair_synchrony",
        prediction="prediction_scores",
        regional="regional_prediction",
        regional_lags="regional_lag",
        geometry="spatial_positions",
        csd="laminar_csd",
    )
    for r in cover.itertuples():
        idx, rid = r.session_index, r.recording_id
        actual = pd.DataFrame()
        s = session(
            bundle,
            rid,
            cfg["events"],
            (cfg["baseline_start_s"], cfg["baseline_stop_s"]),
            cfg["post_s"],
            cfg["bin_s"],
            cfg["activity_phase"],
        )
        _require(
            (
                r.units,
                r.animal_id,
                r.group,
                r.trials_common,
                r.trials_retained,
                r.trials_excluded_overlap,
            )
            == (
                len(s.roster),
                s.animal,
                s.group,
                s.common.sum(),
                len(s.events),
                s.excluded,
            ),
            f"Locked coverage changed for {rid}",
        )
        if r.units:
            actual = roster[roster.recording_id == rid]
            for key in ["unit_key", "animal_id", "group", "peak_channel_id", "region"]:
                _require(
                    np.array_equal(actual[key], s.roster[key]),
                    f"Locked {key} mismatch in {rid}",
                )
            s.roster["profile_id"] = actual.profile_id.to_numpy()
        if len(s.events):
            tr = get("trial_coverage", idx)
            for col, expected in [
                ("stimulus_id", s.events.event_id),
                ("condition", s.events.event_name),
                ("original_order", s.events.trial_index + 1),
                ("onset_s", s.events.event_time_s),
                ("observed_units", s.valid.sum(axis=1)),
                ("all_units_observed", s.common),
            ]:
                _require(
                    np.array_equal(tr[col], expected), f"Trial {col} mismatch in {rid}"
                )
        states = get("analysis_status", idx)
        _require((states.recording_id == rid).all(), "Mismatched recording IDs")
        _require(required <= set(states.module), f"Missing required module in {rid}")
        done = set(states.loc[states.state == "computed", "module"])
        if "p0" in enabled:
            _require(("profiles" in done) == bool(r.units), "Profile status mismatch")
        if "p1" in enabled:
            if "population" in done:
                path = get("population_path", idx)
                _require(
                    {"demixed_pca", "ensemble", "ccg"} <= set(states.module),
                    "Incomplete population status",
                )
                dcols = [
                    c for c in path if c.startswith("dpc_") and path[c].notna().any()
                ]
                _require(
                    bool(dcols) == ("demixed_pca" in done),
                    "dPCA status or column mismatch",
                )
                _require(
                    all(np.isfinite(path[c]).all() for c in dcols),
                    "Nonfinite demixed components",
                )
                _demixed(s, path, dcols)
                for name in [
                    "population_loadings",
                    "population_spectrum",
                    "state_distances",
                ]:
                    get(name, idx)
            if "prediction" in done:
                for name in ["prediction_by_size", "prediction_time", "encoding"]:
                    get(name, idx)
        if "p2" in enabled and cfg["csd_axis"]:
            _spatial(bundle, s, cfg, idx, done, get)
        for module, name in modules.items():
            if module in done:
                get(name, idx)
            elif module != "demixed_pca" and (out / (name + ".parquet")).exists():
                _require(
                    idx not in table(name).session_index.values,
                    f"Unexpected {name} in {rid}",
                )
        if "prediction" in done:
            _require(r.units and len(s.events), "Prediction without events or units")
            targets = (
                None
                if labels is None
                else labels[labels.recording_id == rid].set_index("event_id").target
            )
            _prediction(get, idx, tr, targets, continuous, r.units)
            shifts = (
                table("prediction_shifts")
                if "prediction_shifts" in stems
                else pd.DataFrame()
            )
            _controls(
                s,
                targets,
                continuous,
                cfg["seed"],
                get("prediction_scores", idx).iloc[0],
                shifts if shifts.empty else shifts.loc[shifts.session_index == idx],
            )
        elif "prediction_shifts" in stems:
            _require(
                idx not in table("prediction_shifts").session_index.values,
                "Shifts without predictions",
            )
        if "ccg" in done:
            _require(r.units >= 2, "Pairs require two simultaneous units")
            pairs = get("pair_synchrony", idx)
            keys = ["profile_a", "profile_b"]
            _require(
                len(pairs) == r.units * (r.units - 1) // 2
                and not pairs.duplicated(keys).any(),
                "Pair coverage mismatch",
            )
            from .quality import check_pair_alerts

            ccg = get("pair_ccg", idx)
            check_pair_alerts(s, pairs, ccg)
            for frame in [pairs, ccg]:
                _require(
                    frame[keys].isin(actual.profile_id.to_numpy()).all().all()
                    and (frame.profile_a < frame.profile_b).all(),
                    "Self or cross-recording pair",
                )
        if "csd" in done:
            v = get("laminar_csd", idx)
            _require(
                cfg["csd_axis"] in ("x_um", "y_um")
                and (v.axis == cfg["csd_axis"]).all(),
                "Unconfirmed CSD axis",
            )
            _require(
                (v.n_trials >= 3).all()
                and (v.spacing_um > 0).all()
                and np.allclose(
                    v.change_uv_mm2, v.relative_csd_uv_mm2 - v.baseline_uv_mm2
                ),
                "Invalid CSD coverage or baseline",
            )


def _controls(s, targets, continuous, seed, score, shifts):
    """Check lags, underlying fold scores, and summaries against the locked spike counts."""
    from ephysflow.downstream.advanced.models import folds, shift_scores

    keep = s.common.copy()
    y = s.events.event_name
    if targets is not None:
        y = s.events.event_id.astype(str).str.strip().map(targets)
        keep &= y.notna().to_numpy()
    y = y[keep].to_numpy(float if continuous else str)
    full = s.counts[keep].sum(axis=1) / s.edges[-1]
    controls = list(shift_scores(full, y, folds(y, continuous), continuous, seed))
    _require(
        len(controls) == len(shifts) == score.n_shifts, "Incomplete shift controls"
    )
    if not controls:
        _require(
            pd.isna([score.shift_p, score.shift_mean, score.shift_q95]).all(),
            "Unsupported shift statistics",
        )
        return
    lags, values = map(np.asarray, zip(*controls))
    _require(
        np.array_equal(lags, shifts.lag_trials) and np.allclose(values, shifts.score),
        "Invalid shift controls",
    )
    _require(
        np.isclose(score.shift_mean, values.mean())
        and np.isclose(
            score.shift_q95,
            np.quantile(values, 0.95, method="higher") if len(values) >= 10 else np.nan,
            equal_nan=True,
        )
        and np.isclose(
            score.shift_p, (1 + (values >= score.heldout).sum()) / (1 + len(values))
        ),
        "Shift statistics mismatch",
    )


def _groups(profiles, exported, joint):
    families = ("waveform", "activity", "response")
    keys = ["region", "group", "animal_id"]
    rec = [*keys, "recording_id"]
    fields = [f + "_group" for f in families]
    _require(
        not exported.empty and not profiles[fields].isna().to_numpy().any(),
        "Missing profile labels",
    )
    joint_keys = rec + fields
    counts = profiles.groupby(joint_keys, observed=True).size()
    observed = joint.loc[joint.units > 0].set_index(joint_keys).units
    _require(
        observed.index.is_unique and counts.to_dict() == observed.to_dict(),
        "Wrong joint unit assignments",
    )
    index = keys + ["family", "label"]
    _require(not exported.duplicated(index).any(), "Duplicate animal group")
    expected = {}
    for (region, group, animal), sub in profiles.groupby(keys, observed=True):
        for family, field in zip(families, fields):
            for label in profiles.loc[profiles.region == region, field].unique():
                selected = sub[field].eq(label)
                expected[(region, group, animal, family, label)] = (
                    selected.sum(),
                    len(sub),
                    selected.groupby(sub.recording_id).mean().mean(),
                )
    obs = exported.set_index(index)
    _require(
        set(expected) == set(obs.index),
        "Missing or unexpected animal, region, family or label",
    )
    _require(
        np.allclose(
            obs.reindex(list(expected))[["units", "total", "fraction_all"]].to_numpy(
                float
            ),
            list(expected.values()),
        ),
        "Incorrect group counts or fractions",
    )


def _demixed(s, path, dcols):
    from ephysflow.downstream.advanced.population import demix

    labels = s.events.event_name.to_numpy()[s.common]
    names = np.unique(labels)
    rates = s.rates[s.common]
    trials = [rates[labels == name] for name in names]
    expected = {}
    if len(names) > 1 and min(map(len, trials)) >= 3:
        expected = demix(np.stack([a.mean(0) for a in trials]), trials)
    _require(
        set(dcols) == {"dpc_" + k for k in expected},
        "Missing or unexpected demixed projection",
    )
    t = (s.edges[1:] + s.edges[:-1]) / 2
    _require(
        np.array_equal(path.condition, np.repeat(names, len(t)))
        and np.allclose(path.center_s, np.tile(t, len(names))),
        "Population condition or time coverage mismatch",
    )
    for key, values in expected.items():
        _require(
            np.allclose(path["dpc_" + key], values.ravel(), rtol=1e-6, atol=1e-7),
            "Demixed projection mismatch",
        )


def _spatial(bundle, s, cfg, idx, done, get):
    from ephysflow.downstream.advanced.spatial import spatial, native_input

    if "csd" in done:
        _require(
            native_input(bundle, s.rid),
            "CSD requires native hardware input on its source stream",
        )
    reference = defaultdict(list)
    spatial(
        bundle,
        s,
        reference,
        lambda *args: None,
        cfg["csd_axis"],
        (cfg["baseline_start_s"], cfg["baseline_stop_s"]),
    )
    ref = pd.DataFrame(reference["laminar_csd"])
    _require(
        ("csd" in done) == (not ref.empty), "Unexpected or missing native LFP triplets"
    )
    if ref.empty:
        return
    lf = bundle.lfp_traces(s.rid)
    _require(
        lf is not None
        and str(lf["rereference_mode"]).lower() in {"none", "hardware_native"},
        "CSD requires native LFP",
    )
    keys = [
        "condition",
        "region",
        "shank",
        "column_um",
        "coordinate_um",
        "axis",
        "spacing_um",
        "contact",
        "lower",
        "upper",
        "center_s",
    ]
    frame = get("laminar_csd", idx)
    actual = frame.set_index(keys)
    expected = ref.set_index(keys)
    _require(
        actual.index.is_unique and set(actual.index) == set(expected.index),
        "Invalid CSD geometry or time grid",
    )
    metrics = ["n_trials", "relative_csd_uv_mm2", "baseline_uv_mm2", "change_uv_mm2"]
    _require(
        np.allclose(actual.reindex(expected.index)[metrics], expected[metrics]),
        "CSD values disagree with native traces",
    )
