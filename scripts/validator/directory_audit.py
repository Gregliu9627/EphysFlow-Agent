"""Directory-level exit-contract audit for custom & built-in EphysFlow analyses."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from typing import Any, Sequence

import numpy as np
import pandas as pd

from ephysflow.contracts import read_table
from ephysflow.downstream import (
    EventEpochEngine,
    ExposureClock,
    SubjectInferenceEngine,
    bundle_lock_path,
    compute_unit_adaptation_slopes,
    has_sufficient_valid_duration,
    load_canonical_bundle,
    resolve_ordered_epoch_phases,
    sort_trial_labels,
    validate_min_valid_fraction,
)
from ephysflow.intervals import mask_times_to_intervals, total_interval_duration
from ephysflow.lfp import pairwise_phase_consistency
from ephysflow.provenance import full_sha256, read_run_manifest, stale_manifest_inputs

from .quality import check_microwire, check_neuropixels, check_pair_review
from .constants import (
    _EPHYS_DOMAIN_METRIC_COLS,
    _FORBIDDEN_ENTITY_COLS,
    _GRID_ENTITY_COLS,
    _GRID_WINDOW_COLS,
    _INFERENTIAL_COLS,
    _KNOWN_LFP_BAND_STEMS,
    _KNOWN_PHASE_STEMS,
    _RATE_COLS,
    _discover_tables,
    _extract_declared_band_filter,
    _extract_declared_channel_filter,
    _extract_declared_coupling_scope_filter,
    _extract_declared_region_filter,
    _extract_declared_unit_filter,
    _is_manual_companion_file,
    _is_sub_animal_table,
    _issue,
    _load_opt_table,
    _tables_values_equal,
    _warning,
)
from .inference_oracle import (
    _recompute_expected_inferential_table,
    _verify_independent_math_invariants,
)
from .regions import (
    _build_bundle_region_lookup,
    build_geometry_xy_map,
    resolve_locked_lfp_region,
    select_single_phase_lfp_channel,
    split_lfp_constituents,
)
from .zero_fork_ast import validate_script_zero_fork


def _safe_cfg_int(cfg: dict[str, Any], key: str, default: int) -> int:
    raw = cfg.get(key, default)
    if raw is None or isinstance(raw, bool):
        return int(default)
    try:
        fv = float(raw)
        if np.isfinite(fv) and fv == int(fv):
            return int(fv)
    except (TypeError, ValueError):
        pass
    return int(default)


def _coerce_exact_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        fv = float(pd.to_numeric(pd.Series([val]), errors="coerce").iloc[0])
        if np.isfinite(fv) and fv == int(fv):
            return int(fv)
    except (TypeError, ValueError):
        pass
    return None


def _safe_float(val: Any) -> float:
    if val is None or isinstance(val, (bool, np.bool_)):
        return float("nan")
    try:
        if pd.isna(val):
            return float("nan")
    except Exception:
        pass
    try:
        return float(val)
    except (TypeError, ValueError):
        return float("nan")


def validate_custom_analysis_dir(
    output_dir: str | Path,
    derivatives_dir: str | Path,
    *,
    script_path: str | Path | None = None,
    require_script: bool = False,
) -> tuple[bool, list[dict[str, str]]]:
    out = Path(output_dir).expanduser().resolve()
    deriv = Path(derivatives_dir).expanduser().resolve()
    issues: list[dict[str, str]] = []

    if not out.is_dir():
        return False, [_issue("MISSING_OUTPUT_DIR", out, f"Output directory does not exist: {out}")]

    # 1. Verify CanonicalEphysBundle integrity
    lock_file = bundle_lock_path(deriv)
    try:
        bundle = load_canonical_bundle(deriv, verify_hashes=True)
    except Exception as exc:
        return False, [_issue("INVALID_CANONICAL_BUNDLE", lock_file, f"Canonical bundle check failed: {exc}")]

    from ephysflow.downstream.advanced.inputs import review_scope

    try:
        review_scope(bundle)
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        return False, [_issue("INVALID_REVIEW_SCOPE", lock_file, str(exc))]

    # 2. Verify run_manifest.json binds current bundle_lock.json SHA-256
    manifest_path = out / "run_manifest.json"
    manifest = read_run_manifest(manifest_path)
    extra: dict[str, Any] = {}
    manifest_cfg: dict[str, Any] = {}
    if manifest is None:
        issues.append(_issue("MISSING_RUN_MANIFEST", manifest_path, "Missing run_manifest.json"))
    else:
        raw_extra_m = manifest.get("extra")
        if raw_extra_m is not None and not isinstance(raw_extra_m, dict):
            issues.append(
                _issue("INVALID_RUN_MANIFEST", manifest_path, f"run_manifest.json 'extra' must be an object; got {type(raw_extra_m).__name__}.")
            )
            extra = {}
        else:
            extra = dict(raw_extra_m or {})
        raw_cfg_m = manifest.get("config")
        if raw_cfg_m is not None and not isinstance(raw_cfg_m, dict):
            issues.append(
                _issue("INVALID_RUN_MANIFEST", manifest_path, f"run_manifest.json 'config' must be an object; got {type(raw_cfg_m).__name__}.")
            )
            manifest_cfg = {}
        else:
            manifest_cfg = dict(raw_cfg_m or {})
        fps = manifest.get("input_fingerprints")
        lock_key = str(lock_file.resolve())
        if not isinstance(fps, dict) or lock_key not in fps:
            issues.append(_issue("UNBOUND_BUNDLE_LOCK", manifest_path, f"run_manifest.json does not bind {lock_key}"))
        else:
            rec_fp = fps[lock_key]
            if not isinstance(rec_fp, dict) or rec_fp.get("sha256") != full_sha256(lock_file):
                issues.append(_issue("STALE_BUNDLE_LOCK_HASH", manifest_path, "bundle_lock.json SHA-256 mismatch"))
        for prob in stale_manifest_inputs(manifest_path):
            issues.append(_issue("STALE_MANIFEST_INPUT", Path(prob["path"]), prob["reason"]))

        # Validate declared group_order entries (reject blanks, duplicates, or unknown cohort groups)
        known_cohort_groups_m = {
            str(g).strip()
            for g in bundle.recordings["group"].dropna().tolist()
            if str(g).strip()
        }
        for src_label, src_obj in (("config", manifest_cfg), ("extra", extra)):
            raw_go = src_obj.get("group_order") if isinstance(src_obj, dict) else None
            if raw_go is None:
                continue
            go_entries: list[tuple[str, Any]] = (
                [(f"{src_label}.group_order[{k!r}]", v) for k, v in raw_go.items()]
                if isinstance(raw_go, dict)
                else [(f"{src_label}.group_order", raw_go)]
            )
            for go_key, go_val in go_entries:
                if not isinstance(go_val, (list, tuple)) or not go_val:
                    issues.append(
                        _issue(
                            "INVALID_GROUP_ORDER",
                            manifest_path,
                            f"run_manifest.json {go_key}={go_val!r} must be a non-empty list of unique group names.",
                        )
                    )
                else:
                    cleaned_go = [str(g).strip() for g in go_val]
                    if any(not g for g in cleaned_go) or len(cleaned_go) != len(set(cleaned_go)):
                        dups_go = sorted({g for g in cleaned_go if cleaned_go.count(g) > 1})
                        issues.append(
                            _issue(
                                "INVALID_GROUP_ORDER",
                                manifest_path,
                                f"run_manifest.json {go_key}={list(go_val)!r} contains blank or duplicate group name(s) {dups_go}.",
                            )
                        )
                    else:
                        unk_go = [g for g in cleaned_go if known_cohort_groups_m and g not in known_cohort_groups_m]
                        if unk_go:
                            issues.append(
                                _issue(
                                    "INVALID_GROUP_ORDER",
                                    manifest_path,
                                    f"run_manifest.json {go_key}={list(go_val)!r} contains unknown group name(s) {unk_go} "
                                    f"absent from locked bundle.recordings['group'] ({sorted(known_cohort_groups_m)}).",
                                )
                            )

    valid_evoked_win_ms: tuple[float, float] | None = None
    has_invalid_evoked_win_cfg = False
    if "evoked_window_ms" in manifest_cfg and manifest_cfg["evoked_window_ms"] is not None:
        raw_ew = manifest_cfg["evoked_window_ms"]
        ew_ok = False
        if isinstance(raw_ew, (list, tuple)) and len(raw_ew) == 2:
            try:
                ew0, ew1 = float(raw_ew[0]), float(raw_ew[1])
                if np.isfinite(ew0) and np.isfinite(ew1) and 0.0 <= ew0 < ew1:
                    valid_evoked_win_ms = (ew0, ew1)
                    ew_ok = True
            except (TypeError, ValueError):
                ew_ok = False
        if not ew_ok:
            has_invalid_evoked_win_cfg = True
            issues.append(
                _issue(
                    "INVALID_CAUSAL_EVOKED_WINDOW",
                    manifest_path,
                    f"run_manifest.json evoked_window_ms={raw_ew!r} violates causal post-onset constraint (finite 0.0 <= start_ms < stop_ms).",
                )
            )

    safe_manifest_mvf = 0.5
    has_invalid_mvf_cfg = False
    if "min_valid_fraction" in manifest_cfg and manifest_cfg["min_valid_fraction"] is not None:
        raw_mvf = manifest_cfg["min_valid_fraction"]
        try:
            safe_manifest_mvf = validate_min_valid_fraction(raw_mvf)
        except ValueError:
            safe_manifest_mvf = 0.5
            has_invalid_mvf_cfg = True
            issues.append(
                _issue(
                    "INVALID_MIN_VALID_FRACTION",
                    manifest_path,
                    f"run_manifest.json min_valid_fraction={raw_mvf!r} must be a finite number in [0.0, 1.0].",
                )
            )

    has_invalid_epoch_mvf_cfg = False
    if "epoch_min_valid_fraction" in manifest_cfg and manifest_cfg["epoch_min_valid_fraction"] is not None:
        raw_ep_mvf_top = manifest_cfg["epoch_min_valid_fraction"]
        try:
            validate_min_valid_fraction(raw_ep_mvf_top)
        except ValueError:
            has_invalid_epoch_mvf_cfg = True
            issues.append(
                _issue(
                    "INVALID_MIN_VALID_FRACTION",
                    manifest_path,
                    f"run_manifest.json epoch_min_valid_fraction={raw_ep_mvf_top!r} must be a finite number in [0.0, 1.0].",
                )
            )

    has_invalid_sliding_cfg = False
    for sw_key in ("window_s", "step_s"):
        if sw_key in manifest_cfg and manifest_cfg[sw_key] is not None:
            raw_sw = manifest_cfg[sw_key]
            sw_ok = False
            if not isinstance(raw_sw, bool):
                try:
                    sw_f = float(raw_sw)
                    if np.isfinite(sw_f) and sw_f > 0.0:
                        sw_ok = True
                except (TypeError, ValueError):
                    sw_ok = False
            if not sw_ok:
                has_invalid_sliding_cfg = True
                issues.append(
                    _issue(
                        "INVALID_SLIDING_WINDOW_CONFIG",
                        manifest_path,
                        f"run_manifest.json {sw_key}={raw_sw!r} must be a finite positive number.",
                    )
                )
    expected_recordings = set(bundle.recording_ids)
    rec_to_animal = {
        str(r.recording_id).strip(): str(r.animal_id).strip()
        for r in bundle.recordings.itertuples(index=False)
    }
    rec_to_group = {
        str(r.recording_id).strip(): str(r.group).strip()
        for r in bundle.recordings.itertuples(index=False)
    }
    rec_to_animal_group: dict[str, tuple[str, str]] = {
        str(r.recording_id).strip(): (str(r.animal_id).strip(), str(r.group).strip())
        for r in bundle.recordings.itertuples(index=False)
    }
    expected_animals = set(rec_to_animal.values())
    expected_all_animal_groups = set(rec_to_animal_group.values())
    pure_sua_trains_by_rec = {rid: bundle.unit_spike_trains(rid) for rid in bundle.recording_ids}
    pure_sua_recordings = {rid for rid, tr_d in pure_sua_trains_by_rec.items() if tr_d}
    raw_mua_fb = extra.get("mua_fallback_recordings")
    if raw_mua_fb is not None and not isinstance(raw_mua_fb, (list, tuple, set)):
        issues.append(
            _issue(
                "INVALID_RUN_MANIFEST",
                manifest_path,
                f"run_manifest.json extra.mua_fallback_recordings must be a list of recording IDs; got {type(raw_mua_fb).__name__}.",
            )
        )
        decl_mua_recs: set[str] = set()
    else:
        decl_mua_recs = {str(r).strip() for r in (raw_mua_fb or ()) if str(r).strip()}
    use_mua_fb = bool(manifest_cfg.get("use_mua_fallback", False)) or bool(decl_mua_recs)
    for rid_fb in sorted(decl_mua_recs):
        if pure_sua_trains_by_rec.get(rid_fb):
            issues.append(
                _issue(
                    "UNWARRANTED_MUA_FALLBACK",
                    manifest_path,
                    f"Recording {rid_fb!r} declared MUA fallback despite having "
                    f"{len(pure_sua_trains_by_rec[rid_fb])} curated SUA unit(s).",
                )
            )
    trains_by_rec: dict[str, dict[str, np.ndarray]] = {}
    mua_fallback_used_recs: set[str] = set()
    for rid in bundle.recording_ids:
        if pure_sua_trains_by_rec[rid]:
            trains_by_rec[rid] = pure_sua_trains_by_rec[rid]
        elif (
            use_mua_fb
            and (not decl_mua_recs or rid in decl_mua_recs)
            and hasattr(bundle, "channel_mua_spike_trains")
        ):
            mua_tr_r = bundle.channel_mua_spike_trains(rid)
            trains_by_rec[rid] = mua_tr_r
            if mua_tr_r:
                mua_fallback_used_recs.add(rid)
        else:
            trains_by_rec[rid] = {}
    expected_units_by_rec = {rid: set(trains_by_rec[rid].keys()) for rid in bundle.recording_ids}
    decl_global_units, decl_per_rec_units = _extract_declared_unit_filter(manifest_cfg, extra)
    if decl_per_rec_units is not None:
        bad_u_decl: list[str] = []
        for r_u, u_set in sorted(decl_per_rec_units.items()):
            if r_u not in expected_units_by_rec:
                bad_u_decl.append(f"{r_u}: unknown recording_id")
            else:
                unk_u = sorted(u_set - expected_units_by_rec[r_u])
                if unk_u:
                    bad_u_decl.append(f"{r_u}: unknown unit_key(s) {unk_u[:4]}")
        if bad_u_decl:
            issues.append(
                _issue(
                    "INVALID_UNIT_FILTER",
                    manifest_path,
                    "run_manifest.json per-recording unit filter contains invalid entries: " + "; ".join(bad_u_decl[:5]),
                )
            )
        expected_units_by_rec = {
            rid: (uset & decl_per_rec_units.get(rid, set()))
            for rid, uset in expected_units_by_rec.items()
        }
    elif decl_global_units is not None:
        all_known_units = set().union(*expected_units_by_rec.values()) if expected_units_by_rec else set()
        unk_u_g = sorted(decl_global_units - all_known_units)
        if unk_u_g:
            issues.append(
                _issue(
                    "INVALID_UNIT_FILTER",
                    manifest_path,
                    f"run_manifest.json declared unknown unit_key(s) {unk_u_g[:5]} absent from locked bundle.",
                )
            )
        expected_units_by_rec = {
            rid: (uset & decl_global_units)
            for rid, uset in expected_units_by_rec.items()
        }
    expected_sua_recordings = {rid for rid, uset in expected_units_by_rec.items() if uset}
    expected_sua_animals = {
        str(r.animal_id).strip()
        for r in bundle.recordings.itertuples(index=False)
        if expected_units_by_rec.get(str(r.recording_id).strip())
    }
    expected_sua_animal_groups: set[tuple[str, str]] = {
        rec_to_animal_group[rid]
        for rid in expected_sua_recordings
        if rid in rec_to_animal_group
    }
    expected_sua_groups: set[str] = {g for _, g in expected_sua_animal_groups}

    req_ev_filter = str(manifest_cfg.get("event_name") or extra.get("analyzed_event_name") or "").strip() or None
    is_publication = (manifest or {}).get("command") == "playbook:publication_figures" or (out/"event_curves.parquet").is_file() and (out/"figure_subjects.parquet").is_file()
    requested_events = [req_ev_filter] if req_ev_filter else []
    cross_events = manifest_cfg.get("check_cross_event_names") is True
    if is_publication:
        names = manifest_cfg.get("events")
        if (not isinstance(names, list) or not 1 <= len(names) <= 2
                or not all(isinstance(v,str) and v.strip() for v in names)
                or len(set(names)) != len(names) or not set(names) <= set(bundle.events.event_name)):
            issues.append(_issue("INVALID_EVENT_FILTER", manifest_path, "Expected one or two distinct locked publication events."))
        else:
            requested_events = names
        if not cross_events or manifest_cfg.get("overlap_policy") != "exclude":
            issues.append(_issue("INVALID_EVENT_FILTER", manifest_path, "Publication presets require cross-event overlap exclusion."))
        cross_events = True
    raw_pb_cfg = manifest_cfg.get("phase_band_hz")
    custom_phase_band_v: tuple[float, float] | None = None
    if raw_pb_cfg is not None:
        if isinstance(raw_pb_cfg, (list, tuple)) and len(raw_pb_cfg) == 2:
            pb0 = _safe_float(raw_pb_cfg[0])
            pb1 = _safe_float(raw_pb_cfg[1])
            if np.isfinite(pb0) and np.isfinite(pb1) and 0.0 < pb0 < pb1:
                custom_phase_band_v = (pb0, pb1)
        if custom_phase_band_v is None:
            issues.append(
                _issue(
                    "INVALID_BAND_FILTER",
                    manifest_path,
                    f"run_manifest.json phase_band_hz={raw_pb_cfg!r} must be a [lo, hi] pair with finite 0 < lo < hi.",
                )
            )

    expected_pe_recordings: set[str] = set()
    expected_pe_animal_groups: set[tuple[str, str]] = set()
    # Populated below after locked regions/clocks/tables are discovered (single unified source of truth
    # via hoisted `locked_pe_rows` using `select_single_phase_lfp_channel` + `known_unipolar_chs`).

    expected_cpl_recordings: set[str] = {
        rid
        for rid in bundle.recording_ids
        if (cpl_p := bundle.lfp_coupling(rid)) is not None and not cpl_p.empty
    }
    expected_cpl_animal_groups: set[tuple[str, str]] = {
        rec_to_animal_group[rid] for rid in expected_cpl_recordings if rid in rec_to_animal_group
    }
    expected_ap_recordings: set[str] = {
        rid
        for rid in bundle.recording_ids
        if (ap_p := bundle.lfp_aperiodic(rid)) is not None and not ap_p.empty
    }
    expected_ap_animal_groups: set[tuple[str, str]] = {
        rec_to_animal_group[rid] for rid in expected_ap_recordings if rid in rec_to_animal_group
    }
    expected_lfp_bp_recordings: set[str] = {
        rid
        for rid in bundle.recording_ids
        if (bp_p := bundle.lfp_band_power(rid)) is not None and not bp_p.empty
    }
    expected_lfp_bp_animal_groups: set[tuple[str, str]] = {
        rec_to_animal_group[rid] for rid in expected_lfp_bp_recordings if rid in rec_to_animal_group
    }

    clocks_by_rec = {rid: ExposureClock.from_bundle(bundle, rid, domain="WBC") for rid in bundle.recording_ids}
    dur_by_rec = {rid: bundle.recording_duration_s(rid) for rid in bundle.recording_ids}
    mask_key_by_rec_unit: dict[tuple[str, str], str] = {}
    for rid in bundle.recording_ids:
        udf = bundle.curated_units(rid)
        try:
            check_pair_review(bundle, rid, udf)
        except (OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
            issues.append(_issue("INVALID_PAIR_REVIEW", lock_file, f"{rid} - {exc}"))
        try:
            check_microwire(bundle, rid, udf)
        except (KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
            issues.append(_issue("INVALID_MICROWIRE_QUALITY", lock_file, f"{rid} - {exc}"))
        try:
            check_neuropixels(bundle, rid, udf)
        except (KeyError, ValueError, TypeError, RuntimeError) as exc:
            issues.append(_issue("INVALID_NEUROPIXELS_QUALITY", lock_file, f"{rid} - {exc}"))
        if "quality_grade" in udf:
            entry = bundle.entry(rid)
            allowed = {"primary": ["A"], "extended": ["A", "B"]}.get(entry.get("unit_scope"))
            if allowed is None or not udf["quality_grade"].isin(allowed).all():
                issues.append(_issue("INVALID_REVIEW_SCOPE", lock_file, f"Out-of-scope unit for {rid}"))
            else:
                counts = entry.get("retained_by_grade")
                if (not isinstance(counts, dict)
                        or any(g not in {"A", "B", "C"} or type(n) is not int or n < 0 for g, n in counts.items())
                        or any(counts.get(g, 0) != int(udf["quality_grade"].eq(g).sum()) for g in allowed)):
                    issues.append(_issue("INCOMPLETE_REVIEW_SCOPE", lock_file, f"Missing or incorrect grade counts for {rid}"))
        if not udf.empty and {"unit_key", "mask_key"} <= set(udf.columns):
            for uk, mk in zip(udf["unit_key"].astype(str), udf["mask_key"].astype(str)):
                mask_key_by_rec_unit[(rid, uk)] = mk
        if rid in mua_fallback_used_recs:
            mua_s_r = bundle.channel_mua_summary(rid) if hasattr(bundle, "channel_mua_summary") else None
            if mua_s_r is not None and not mua_s_r.empty and "channel_id" in mua_s_r.columns:
                for r_m in mua_s_r.itertuples(index=False):
                    cid_m = str(getattr(r_m, "channel_id", "")).strip()
                    mk_m = str(getattr(r_m, "mask_key", "") or "").strip() or f"mua__{cid_m}"
                    if cid_m:
                        mask_key_by_rec_unit[(rid, cid_m)] = mk_m
            for cid_k in trains_by_rec.get(rid, {}):
                mask_key_by_rec_unit.setdefault((rid, str(cid_k)), f"mua__{cid_k}")

    ev_time_by_rec_id: dict[tuple[str, str], float] = {}
    ev_name_by_rec_id: dict[tuple[str, str], str] = {}
    if not bundle.events.empty and {"recording_id", "event_id", "event_time_s"} <= set(bundle.events.columns):
        for er in bundle.events.itertuples(index=False):
            key_ev = (str(er.recording_id).strip(), str(er.event_id).strip())
            ev_time_by_rec_id[key_ev] = float(er.event_time_s)
            ev_name_by_rec_id[key_ev] = str(getattr(er, "event_name", "") or "").strip()

    lfp_strict_reg = _build_bundle_region_lookup(bundle.regions, stream_id="LFP", allow_wbc_fallback=False)
    lfp_wbc_reg = _build_bundle_region_lookup(bundle.regions, stream_id="LFP", allow_wbc_fallback=True)
    wbc_strict_reg = _build_bundle_region_lookup(bundle.regions, stream_id="WBC", allow_wbc_fallback=False)
    has_any_regions = bool(lfp_strict_reg[0] or lfp_strict_reg[1] or lfp_wbc_reg[0] or lfp_wbc_reg[1] or wbc_strict_reg[0] or wbc_strict_reg[1])
    declared_sliding = extra.get("declared_windows_by_recording") if isinstance(extra.get("declared_windows_by_recording"), dict) else None
    expected_labels_list = (
        [str(x) for x in extra["expected_analysis_labels"]]
        if isinstance(extra.get("expected_analysis_labels"), (list, tuple, set))
        else None
    )
    expected_labels = set(expected_labels_list) if expected_labels_list is not None else None

    # Pre-derive authoritative retained target events, sliding windows, and animal x group x label grids from locked bundle!
    b0_m = manifest_cfg.get("baseline_start_s")
    b1_m = manifest_cfg.get("baseline_stop_s")
    r0_m = manifest_cfg.get("response_start_s")
    r1_m = manifest_cfg.get("response_stop_s")
    ov_m = str(manifest_cfg.get("overlap_policy", "exclude"))
    protocol_retained_events_by_rec: dict[str, list[tuple[str, int]]] = {}
    protocol_names = {}
    if not bundle.events.empty:
        for rid_k in bundle.recording_ids:
            entries = []
            if requested_events and all(v is not None for v in (b0_m, b1_m, r0_m, r1_m)):
                for name in requested_events:
                    try:
                        ret_k, _ = EventEpochEngine(clocks_by_rec[rid_k], overlap_policy=ov_m).audit_event_overlaps(
                            bundle.events, event_name=name, baseline_start_s=float(b0_m), baseline_stop_s=float(b1_m),
                            response_start_s=float(r0_m), response_stop_s=float(r1_m), check_cross_event_names=cross_events)
                    except (ValueError, KeyError, TypeError, RuntimeError) as exc:
                        issues.append(_issue("INVALID_EVENT_FILTER", manifest_path, f"{rid_k} / {name}: {exc}"))
                        continue
                    for ev in ret_k.itertuples(index=False):
                        eid = str(ev.event_id).strip()
                        entries.append((eid, int(ev.trial_index)))
                        protocol_names[(rid_k, eid)] = name
            else:
                sub = bundle.events.loc[bundle.events.recording_id.astype(str).str.strip() == rid_k]
                if requested_events:
                    sub = sub[sub.event_name.astype(str).str.strip().isin(requested_events)]
                for ti, ev in enumerate(sub.sort_values("event_time_s",kind="stable").itertuples(index=False)):
                    entries.append((str(ev.event_id).strip(), ti))
            protocol_retained_events_by_rec[rid_k] = entries
    expected_event_recordings: set[str] = {rid for rid, evs in protocol_retained_events_by_rec.items() if evs}
    expected_sua_event_recordings: set[str] = expected_sua_recordings & expected_event_recordings
    expected_sua_event_animal_groups: set[tuple[str, str]] = {
        rec_to_animal_group[rid] for rid in expected_sua_event_recordings if rid in rec_to_animal_group
    }
    expected_sua_event_groups: set[str] = {g for _, g in expected_sua_event_animal_groups}
    if is_publication:
        expected_publication_cells = {(rid, uk, name) for (rid,_),name in protocol_names.items()
                                      for uk in expected_units_by_rec.get(rid, set())}
        if {name for _,_,name in expected_publication_cells} != set(requested_events):
            issues.append(_issue("MISSING_PROTOCOL_EVENTS",out,"An event has no retained trials in the SUA cohort."))
        for stem in ("event_trials", "event_effects", "event_curves", "animal_effects"):
            if not (out/(stem+".parquet")).is_file():
                issues.append(_issue("MISSING_PROTOCOL_EVENTS",out,f"Missing {stem} table."))


    bundle_phases_set: set[str] = (
        set(bundle.epochs["phase"].astype(str).str.strip())
        if (not bundle.epochs.empty and "phase" in bundle.epochs.columns)
        else set()
    )
    expected_epoch_recordings: set[str] = (
        (set(bundle.epochs["recording_id"].astype(str).str.strip()) & expected_recordings)
        if not bundle.epochs.empty
        else set()
    )
    if not has_invalid_sliding_cfg and "window_s" in manifest_cfg and manifest_cfg["window_s"] is not None and not bundle.epochs.empty:
        win_s_cfg = float(manifest_cfg["window_s"])
        step_s_cfg = float(manifest_cfg["step_s"]) if manifest_cfg.get("step_s") is not None else win_s_cfg
        mvf_cfg = safe_manifest_mvf
        protocol_sliding_recordings: set[str] = set()
        for rid_k in expected_epoch_recordings:
            rec_ep_k = bundle.epochs.loc[bundle.epochs["recording_id"].astype(str).str.strip() == rid_k]
            for ep_k in rec_ep_k.itertuples(index=False):
                sw_k = clocks_by_rec[rid_k].build_sliding_windows(
                    float(ep_k.start_s),
                    float(ep_k.stop_s),
                    window_s=win_s_cfg,
                    step_s=step_s_cfg,
                    min_valid_fraction=mvf_cfg,
                    phase=str(ep_k.phase),
                )
                if not sw_k.empty:
                    protocol_sliding_recordings.add(rid_k)
                    break
    else:
        protocol_sliding_recordings = set(expected_epoch_recordings)
    expected_sua_sliding_recordings: set[str] = expected_sua_recordings & protocol_sliding_recordings
    expected_sua_sliding_animal_groups: set[tuple[str, str]] = {
        rec_to_animal_group[rid] for rid in expected_sua_sliding_recordings if rid in rec_to_animal_group
    }
    expected_sua_epoch_recordings: set[str] = expected_sua_recordings & expected_epoch_recordings
    expected_sua_epoch_animal_groups: set[tuple[str, str]] = {
        rec_to_animal_group[rid] for rid in expected_sua_epoch_recordings if rid in rec_to_animal_group
    }

    expected_animal_group_trial_triples: set[tuple[str, str, str]] | None = None
    ordered_protocol_trials: list[str] = []
    manifest_cmd = str((manifest or {}).get("command", "") or "")
    is_repeated_trial_context = bool(
        not bundle.events.empty
        and (
            manifest_cmd in {"playbook:repeated_stim_adaptation", "analyze:repeated-stim"}
            or (expected_labels and all(re.match(r"^trial_\d+$", lab) for lab in expected_labels))
        )
    )
    if is_repeated_trial_context:
        derived_t_triples: set[tuple[str, str, str]] = {
            (rec_to_animal[rid_k], rec_to_group[rid_k], f"trial_{ti_k + 1:02d}")
            for rid_k in expected_sua_event_recordings
            for (_, ti_k) in protocol_retained_events_by_rec.get(rid_k, ())
            if rid_k in rec_to_animal_group
        }
        expected_animal_group_trial_triples = derived_t_triples
        ordered_protocol_trials = sort_trial_labels(t for _, _, t in derived_t_triples)
        if isinstance(extra.get("expected_analysis_labels"), list) and ordered_protocol_trials:
            decl_list = [str(x) for x in extra["expected_analysis_labels"]]
            if not decl_list:
                issues.append(
                    _issue(
                        "MISSING_ANALYSIS_LABELS",
                        manifest_path,
                        f"run_manifest.json expected_analysis_labels is empty ([]), "
                        f"but locked protocol expects {len(ordered_protocol_trials)} trial label(s) "
                        f"({ordered_protocol_trials[0]}..{ordered_protocol_trials[-1]}).",
                    )
                )
            elif all(re.match(r"^trial_\d+$", s) for s in decl_list) and decl_list != ordered_protocol_trials:
                issues.append(
                    _issue(
                        "FIRST_LAST_TRIAL_ENDPOINT_MISMATCH",
                        manifest_path,
                        f"run_manifest.json expected_analysis_labels order/endpoints ({decl_list[0]}..{decl_list[-1]}) "
                        f"disagree with numeric trial order ({ordered_protocol_trials[0]}..{ordered_protocol_trials[-1]}).",
                    )
                )

    expected_animal_group_epoch_triples: set[tuple[str, str, str]] | None = None
    if not bundle.epochs.empty and "phase" in bundle.epochs.columns:
        target_epoch_phases = (
            expected_labels
            if (expected_labels and expected_labels <= bundle_phases_set)
            else (
                bundle_phases_set
                if manifest_cmd in {"playbook:phase_sliding_dynamics", "analyze:phase-pharmacology"}
                else None
            )
        )
        if target_epoch_phases:
            expected_animal_group_epoch_triples = {
                (rec_to_animal[str(ep.recording_id).strip()], rec_to_group[str(ep.recording_id).strip()], str(ep.phase).strip())
                for ep in bundle.epochs.itertuples(index=False)
                if str(ep.recording_id).strip() in expected_sua_sliding_recordings
                and str(ep.recording_id).strip() in rec_to_animal_group
                and str(ep.phase).strip() in target_epoch_phases
            }

    # 2b. Optional (or required via --require-script) Zero-Fork AST audit on custom analysis script
    eff_script_path: Path | None = None
    if script_path is not None:
        eff_script_path = Path(script_path).expanduser().resolve()
    elif isinstance(extra.get("script_path"), str) and extra["script_path"].strip():
        eff_script_path = Path(extra["script_path"].strip()).expanduser()
    if eff_script_path is not None:
        issues.extend(validate_script_zero_fork(eff_script_path))
    elif require_script and not manifest_cmd.startswith("analyze:"):
        issues.append(
            _issue(
                "MISSING_CUSTOM_SCRIPT_PATH",
                manifest_path,
                "Strict Zero-Fork validation (--require-script) requires --script <script.py> or "
                "run_manifest.json extra['script_path'] for non-builtin analyses.",
            )
        )

    # 4. Inspect tables & output directory inventory against run_manifest.json
    tables, stem_pairs = _discover_tables(out)
    csv_files = sorted(out.glob("*.csv"))
    pq_files = sorted(out.glob("*.parquet"))
    json_files_probe = sorted(p for p in out.glob("*.json") if p.name != "run_manifest.json")
    fig_dir_probe = out / "figures"
    fig_files_probe = (
        sorted(p for p in fig_dir_probe.iterdir() if p.is_file() and p.suffix.lower() in {".png", ".svg", ".pdf"})
        if fig_dir_probe.is_dir()
        else []
    )
    actual_rel_files = {
        p.resolve().relative_to(out.resolve()).as_posix()
        for p in (*pq_files, *csv_files, *json_files_probe, *fig_files_probe)
    }

    manual_companion_paths: set[Path] = set()
    if isinstance(extra.get("produced_files"), (list, tuple, set)):
        declared_rel_files = {str(x) for x in extra["produced_files"]}
        raw_extra = sorted(actual_rel_files - declared_rel_files)
        stale_extra: list[str] = []
        for rel_f in raw_extra:
            cand_f = (out / rel_f).resolve()
            if _is_manual_companion_file(cand_f, out_dir=out):
                manual_companion_paths.add(cand_f)
            else:
                stale_extra.append(rel_f)
        missing_decl = sorted(declared_rel_files - actual_rel_files)
        for rel_f in stale_extra:
            issues.append(
                _issue(
                    "UNDECLARED_STALE_OUTPUT_FILE",
                    out / rel_f,
                    f"File {rel_f!r} exists on disk in output_dir but was NOT produced by the current run_manifest.json.",
                )
            )
        for rel_f in missing_decl:
            issues.append(
                _issue(
                    "MISSING_DECLARED_OUTPUT_FILE",
                    out / rel_f,
                    f"File {rel_f!r} declared in run_manifest.json is missing from output_dir.",
                )
            )

    if manual_companion_paths:
        tables = [t for t in tables if t.resolve() not in manual_companion_paths]
        csv_files = [c for c in csv_files if c.resolve() not in manual_companion_paths]

    if isinstance(extra.get("output_fingerprints"), dict):
        fp_map: dict[str, Any] = extra["output_fingerprints"]
        if isinstance(extra.get("produced_files"), (list, tuple, set)):
            for rel_f in sorted({str(x) for x in extra["produced_files"]} - set(map(str, fp_map.keys()))):
                issues.append(
                    _issue("MISSING_OUTPUT_FINGERPRINT", out / rel_f, f"Produced file {rel_f!r} lacks SHA-256 in output_fingerprints.")
                )
        for rel_f, exp_sha in sorted(fp_map.items()):
            cand_p = out / str(rel_f)
            if cand_p.is_file():
                act_sha = full_sha256(cand_p)
                if act_sha != str(exp_sha):
                    issues.append(
                        _issue(
                            "OUTPUT_FINGERPRINT_MISMATCH",
                            cand_p,
                            f"File {rel_f!r} SHA-256 ({act_sha[:16]}...) does not match run_manifest.json output_fingerprints ({str(exp_sha)[:16]}...).",
                        )
                    )

    for flag_key, token in (
        ("has_phase_evoked", "phase_evoked"),
        ("has_coupling", "coupling"),
        ("has_kinetics", "kinetics"),
        ("has_vehicle_did", "did"),
        ("has_spike_field_ppc", "spike_field_ppc"),
    ):
        if extra.get(flag_key) is False:
            tok_re = re.compile(rf"(?:^|_){re.escape(token)}(?:_|$)")
            bad_leftovers = sorted(rf for rf in actual_rel_files if tok_re.search(Path(rf).stem.lower()))
            for rf in bad_leftovers:
                issues.append(
                    _issue(
                        "MANIFEST_FLAG_FILE_MISMATCH",
                        out / rf,
                        f"run_manifest.json declares {flag_key}=false, but leftover artifact {rf!r} is present.",
                    )
                )

    if not tables:
        issues.append(_issue("NO_OUTPUT_TABLES", out, "No .parquet or .csv tables found"))

    if manifest_cmd == "playbook:repeated_stim_adaptation" and len(ordered_protocol_trials) >= 2:
        if not any(t.stem == "first_vs_last_trial_paired" for t in tables):
            issues.append(
                _issue(
                    "MISSING_FIRST_VS_LAST_CONTRAST",
                    out / "first_vs_last_trial_paired.parquet",
                    f"Protocol has {len(ordered_protocol_trials)} retained trials "
                    f"({ordered_protocol_trials[0]}..{ordered_protocol_trials[-1]}), but first_vs_last_trial_paired is missing.",
                )
            )

    traj_ref_df: pd.DataFrame | None = None
    for traj_cand in (out / "animal_trial_trajectory.parquet", out / "animal_trial_trajectory.csv"):
        if traj_cand.is_file():
            try:
                traj_ref_df = read_table(traj_cand)
            except Exception:
                traj_ref_df = None
            break

    unit_trials_ref_df: pd.DataFrame | None = None
    for ut_cand in (
        out / "unit_trial_responses.parquet",
        out / "unit_trial_responses.csv",
        out / "unit_repeated_trials.parquet",
        out / "unit_repeated_trials.csv",
    ):
        if ut_cand.is_file():
            try:
                unit_trials_ref_df = read_table(ut_cand)
            except Exception:
                unit_trials_ref_df = None
            break

    unit_ev_sum_ref_df: pd.DataFrame | None = None
    for ues_cand in (out / "unit_event_summary.parquet", out / "unit_event_summary.csv"):
        if ues_cand.is_file():
            try:
                unit_ev_sum_ref_df = read_table(ues_cand)
            except Exception:
                unit_ev_sum_ref_df = None
            break

    unit_kin_ref_df: pd.DataFrame | None = None
    for uk_cand in (out / "unit_phase_kinetics.parquet", out / "unit_phase_kinetics.csv"):
        if uk_cand.is_file():
            try:
                unit_kin_ref_df = read_table(uk_cand)
            except Exception:
                unit_kin_ref_df = None
            break

    unit_sliding_ref_df: pd.DataFrame | None = None
    for us_cand in (out / "unit_sliding_window_rates.parquet", out / "unit_sliding_window_rates.csv"):
        if us_cand.is_file():
            try:
                unit_sliding_ref_df = read_table(us_cand)
            except Exception:
                unit_sliding_ref_df = None
            break

    unit_pheno_ref_df: pd.DataFrame | None = None
    for up_cand in (out / "unit_waveform_phenotypes.parquet", out / "unit_waveform_phenotypes.csv"):
        if up_cand.is_file():
            try:
                unit_pheno_ref_df = read_table(up_cand)
            except Exception:
                unit_pheno_ref_df = None
            break

    discovered_anim_tables: list[pd.DataFrame] = []
    discovered_sub_anim_tables: list[pd.DataFrame] = []
    all_discovered_cols: set[str] = set()
    all_discovered_endpoints: set[str] = set()
    for t_probe in tables:
        try:
            d_probe = read_table(t_probe)
        except Exception:
            continue
        p_cols = set(d_probe.columns)
        all_discovered_cols.update(p_cols)
        if "endpoint" in p_cols and not d_probe.empty:
            all_discovered_endpoints.update(
                str(x).strip() for x in d_probe["endpoint"].dropna().tolist() if str(x).strip()
            )
        if (
            not d_probe.empty
            and {"inference_unit_id", "group", "analysis_label"} <= p_cols
            and not (_INFERENTIAL_COLS & p_cols)
        ):
            if _is_sub_animal_table(d_probe):
                discovered_sub_anim_tables.append(d_probe)
            else:
                discovered_anim_tables.append(d_probe)

    # Re-derive per-unit adaptation slopes from the (separately spike-validated) unit trial table, then
    # aggregate unit -> recording -> animal exactly like the playbook. Exported animal slopes and their
    # group statistics are checked against THIS chain, never against the exported animal table alone.
    recomputed_anim_slopes: pd.DataFrame | None = None
    if (
        unit_trials_ref_df is not None
        and not unit_trials_ref_df.empty
        and {"recording_id", "unit_key", "trial_index", "delta_rate_hz", "included_for_paired_response"}
        <= set(unit_trials_ref_df.columns)
    ):
        try:
            u_slopes_v = compute_unit_adaptation_slopes(unit_trials_ref_df)
            if not u_slopes_v.empty:
                recomputed_anim_slopes = SubjectInferenceEngine(
                    bundle.recordings,
                    experimental_design=bundle.experimental_design,
                ).aggregate_to_inference_units(u_slopes_v, label_column="analysis_scope")
        except Exception:
            recomputed_anim_slopes = None

    # Re-derive animal-level aperiodic 1/f summaries strictly from locked `bundle.lfp_aperiodic(rid)`
    # with verified per-recording fit ranges (`resolve_aperiodic_fit_labels(..., bundle=bundle)`),
    # honoring any LFP channel subset explicitly declared in `run_manifest.json` (and validating both
    # global AND per-recording LFP channels only when the analysis actually targets LFP aperiodic data!).
    _ap_metric_cols = {"aperiodic_exponent", "aperiodic_offset", "r_squared"}
    _bp_metric_cols = {"band_power_fraction", "covered_band_power_fraction", "band_power", "total_power_1_100"}
    _cpl_metric_cols = {
        "coherence", "imaginary_coherence", "wpli_debiased", "plv", "ppc",
        "amplitude_envelope_correlation", "orth_amplitude_envelope_correlation",
    }
    has_ap_output_table = (
        any("aperiodic" in t_p.stem.lower() for t_p in tables)
        or bool(_ap_metric_cols & all_discovered_cols)
        or bool(_ap_metric_cols & all_discovered_endpoints)
    )
    has_bp_output_table = (
        any(
            ("band" in t_p.stem.lower() or "lfp" in t_p.stem.lower()) and "aperiodic" not in t_p.stem.lower()
            for t_p in tables
        )
        or bool(_bp_metric_cols & all_discovered_cols)
        or bool(_bp_metric_cols & all_discovered_endpoints)
    )
    has_cpl_output_table = (
        any("coupling" in t_p.stem.lower() for t_p in tables)
        or bool(_cpl_metric_cols & all_discovered_cols)
        or bool(_cpl_metric_cols & all_discovered_endpoints)
    )
    recomputed_anim_ap: pd.DataFrame | None = None
    ap_global_ch_filter, ap_per_rec_ch_filter, ap_filter_is_lfp_specific = _extract_declared_channel_filter(
        manifest_cfg, extra
    )
    apply_lfp_ch_filter = (ap_global_ch_filter is not None or ap_per_rec_ch_filter is not None) and (
        has_ap_output_table or ap_filter_is_lfp_specific
    )
    apply_lfp_bp_filter = (ap_global_ch_filter is not None or ap_per_rec_ch_filter is not None) and (
        has_bp_output_table or ap_filter_is_lfp_specific
    )
    apply_lfp_cpl_filter = (ap_global_ch_filter is not None or ap_per_rec_ch_filter is not None) and (
        has_cpl_output_table or ap_filter_is_lfp_specific
    )
    declared_band_filter = _extract_declared_band_filter(manifest_cfg, extra)
    declared_region_filter = _extract_declared_region_filter(manifest_cfg, extra)
    declared_coupling_scope = _extract_declared_coupling_scope_filter(manifest_cfg, extra)

    def _resolve_locked_lfp_region(rid_v: str, cid_v: str) -> str:
        return resolve_locked_lfp_region(bundle, rid_v, cid_v, lfp_strict_reg, lfp_wbc_reg)

    locked_ap_filtered_v: pd.DataFrame | None = None
    locked_ap_reg_mapped_v: pd.DataFrame | None = None
    ap_reg_mapped_recs: set[str] | None = None
    recomputed_anim_ap_region: pd.DataFrame | None = None
    locked_ap_parts_v = []
    for rid_ap_v in bundle.recording_ids:
        ap_r_v = bundle.lfp_aperiodic(rid_ap_v)
        if ap_r_v is not None and not ap_r_v.empty:
            locked_ap_parts_v.append(ap_r_v)
    if locked_ap_parts_v:
        try:
            from ephysflow.lfp import resolve_aperiodic_fit_labels

            locked_ap_all_v = pd.concat(locked_ap_parts_v, ignore_index=True)
            if apply_lfp_ch_filter and "channel_id" in locked_ap_all_v.columns:
                ch_col_s = locked_ap_all_v["channel_id"].astype(str).str.strip()
                avail_ap_ch = set(ch_col_s.tolist())
                if ap_per_rec_ch_filter is not None and "recording_id" in locked_ap_all_v.columns:
                    rid_col_s = locked_ap_all_v["recording_id"].astype(str).str.strip()
                    avail_by_rid: dict[str, set[str]] = {}
                    for r_k, grp_k in locked_ap_all_v.groupby(rid_col_s, sort=False):
                        avail_by_rid[str(r_k)] = set(grp_k["channel_id"].astype(str).str.strip().tolist())
                    bad_per_rec_ch: list[str] = []
                    for r_decl, ch_decl_set in sorted(ap_per_rec_ch_filter.items()):
                        if r_decl not in avail_by_rid:
                            bad_per_rec_ch.append(f"{r_decl}: unknown recording_id")
                        else:
                            miss_c = sorted(ch_decl_set - avail_by_rid[r_decl])
                            if miss_c:
                                bad_per_rec_ch.append(
                                    f"{r_decl}: unknown channel(s) {miss_c} (available: {sorted(avail_by_rid[r_decl])})"
                                )
                    if bad_per_rec_ch:
                        issues.append(
                            _issue(
                                "INVALID_CHANNEL_FILTER",
                                manifest_path,
                                "run_manifest.json per-recording LFP channel filter contains invalid entries: "
                                + "; ".join(bad_per_rec_ch[:5]),
                            )
                        )
                    keep_ch = [
                        ch_v in ap_per_rec_ch_filter.get(str(rid_v).strip(), set())
                        for rid_v, ch_v in zip(rid_col_s, ch_col_s)
                    ]
                    locked_ap_all_v = locked_ap_all_v.loc[keep_ch].copy()
                elif ap_global_ch_filter is not None:
                    missing_decl_ch = sorted(ap_global_ch_filter - avail_ap_ch)
                    if missing_decl_ch:
                        issues.append(
                            _issue(
                                "INVALID_CHANNEL_FILTER",
                                manifest_path,
                                f"run_manifest.json declared unknown channel(s) {missing_decl_ch} absent from locked "
                                f"lfp_aperiodic (available: {sorted(avail_ap_ch)}).",
                            )
                        )
                    locked_ap_all_v = locked_ap_all_v.loc[ch_col_s.isin(ap_global_ch_filter)].copy()
                if locked_ap_all_v.empty:
                    issues.append(
                        _issue(
                            "INVALID_CHANNEL_FILTER",
                            manifest_path,
                            "run_manifest.json channel filter matched 0 rows in locked lfp_aperiodic.",
                        )
                    )
            if not locked_ap_all_v.empty and {"recording_id", "channel_id"} <= set(locked_ap_all_v.columns):
                locked_ap_all_v["region"] = [
                    _resolve_locked_lfp_region(str(r_v).strip(), str(c_v).strip())
                    for r_v, c_v in zip(locked_ap_all_v["recording_id"], locked_ap_all_v["channel_id"])
                ]
                if declared_region_filter is not None and has_ap_output_table:
                    if not has_bp_output_table:
                        avail_ap_regs = set(locked_ap_all_v["region"].astype(str).tolist())
                        unk_ap_regs = sorted(declared_region_filter - avail_ap_regs)
                        if unk_ap_regs:
                            issues.append(
                                _issue(
                                    "INVALID_REGION_FILTER",
                                    manifest_path,
                                    f"run_manifest.json declared unknown region(s) {unk_ap_regs} absent from locked "
                                    f"lfp_aperiodic channels (available: {sorted(avail_ap_regs)}).",
                                )
                            )
                    locked_ap_all_v = locked_ap_all_v.loc[
                        locked_ap_all_v["region"].astype(str).isin(declared_region_filter)
                    ].copy()
            if not locked_ap_all_v.empty:
                locked_ap_all_v["aperiodic_fit_range"] = resolve_aperiodic_fit_labels(locked_ap_all_v, bundle=bundle)
                locked_ap_filtered_v = locked_ap_all_v.copy()
                inf_ap_v = SubjectInferenceEngine(
                    bundle.recordings,
                    experimental_design=bundle.experimental_design,
                )
                recomputed_anim_ap = inf_ap_v.aggregate_to_inference_units(
                    locked_ap_all_v, label_column="aperiodic_fit_range"
                )
                if "region" in locked_ap_all_v.columns:
                    ap_reg_mapped = locked_ap_all_v.loc[locked_ap_all_v["region"].astype(str) != "unmapped"].copy()
                    locked_ap_reg_mapped_v = ap_reg_mapped.copy()
                    ap_reg_mapped_recs = (
                        set(ap_reg_mapped["recording_id"].astype(str).str.strip()) if not ap_reg_mapped.empty else set()
                    )
                    if not ap_reg_mapped.empty:
                        ap_reg_mapped["region_aperiodic"] = (
                            ap_reg_mapped["region"].astype(str) + "__" + ap_reg_mapped["aperiodic_fit_range"].astype(str)
                        )
                        recomputed_anim_ap_region = inf_ap_v.aggregate_to_inference_units(
                            ap_reg_mapped, label_column="region_aperiodic"
                        )
        except Exception:
            recomputed_anim_ap = None
            recomputed_anim_ap_region = None

    # Re-derive animal-level LFP band power & pairwise coupling strictly from locked bundle artifacts
    # so swapped/tampered band labels or altered animal means can never slip past statistical checks!

    recomputed_anim_lfp_bp: pd.DataFrame | None = None
    recomputed_anim_lfp_bp_with_unmapped: pd.DataFrame | None = None
    recomputed_anim_lfp_bp_band: pd.DataFrame | None = None
    locked_bp_filtered_v: pd.DataFrame | None = None
    locked_bp_parts_v = []
    for rid_bp_v in bundle.recording_ids:
        bp_r_v = bundle.lfp_band_power(rid_bp_v)
        if bp_r_v is not None and not bp_r_v.empty:
            locked_bp_parts_v.append(bp_r_v)
    if locked_bp_parts_v:
        try:
            locked_bp_all_v = pd.concat(locked_bp_parts_v, ignore_index=True)
            if apply_lfp_bp_filter and "channel_id" in locked_bp_all_v.columns:
                ch_bp_s = locked_bp_all_v["channel_id"].astype(str).str.strip()
                if ap_per_rec_ch_filter is not None and "recording_id" in locked_bp_all_v.columns:
                    rid_bp_s = locked_bp_all_v["recording_id"].astype(str).str.strip()
                    keep_bp = [
                        c_v in ap_per_rec_ch_filter.get(str(r_v).strip(), set())
                        for r_v, c_v in zip(rid_bp_s, ch_bp_s)
                    ]
                    locked_bp_all_v = locked_bp_all_v.loc[keep_bp].copy()
                elif ap_global_ch_filter is not None:
                    locked_bp_all_v = locked_bp_all_v.loc[ch_bp_s.isin(ap_global_ch_filter)].copy()
            if declared_band_filter is not None and has_bp_output_table and "band" in locked_bp_all_v.columns:
                band_s_bp = locked_bp_all_v["band"].astype(str).str.strip()
                avail_bp_bands = set(band_s_bp.tolist())
                unk_bp_bands = sorted(declared_band_filter - avail_bp_bands)
                if unk_bp_bands:
                    issues.append(
                        _issue(
                            "INVALID_BAND_FILTER",
                            manifest_path,
                            f"run_manifest.json declared unknown LFP band(s) {unk_bp_bands} absent from locked "
                            f"lfp_band_power (available: {sorted(avail_bp_bands)}).",
                        )
                    )
                locked_bp_all_v = locked_bp_all_v.loc[band_s_bp.isin(declared_band_filter)].copy()
                if locked_bp_all_v.empty:
                    issues.append(
                        _issue(
                            "INVALID_BAND_FILTER",
                            manifest_path,
                            "run_manifest.json band filter matched 0 rows in locked lfp_band_power.",
                        )
                    )
            if not locked_bp_all_v.empty and {"recording_id", "channel_id", "band"} <= set(locked_bp_all_v.columns):
                bp_regs = [
                    _resolve_locked_lfp_region(str(r_v).strip(), str(c_v).strip())
                    for r_v, c_v in zip(locked_bp_all_v["recording_id"], locked_bp_all_v["channel_id"])
                ]
                locked_bp_all_v["region"] = bp_regs
                if declared_region_filter is not None and has_bp_output_table:
                    avail_bp_regs = set(bp_regs)
                    unk_regs = sorted(declared_region_filter - avail_bp_regs)
                    if unk_regs:
                        issues.append(
                            _issue(
                                "INVALID_REGION_FILTER",
                                manifest_path,
                                f"run_manifest.json declared unknown region(s) {unk_regs} absent from locked LFP channels (available: {sorted(avail_bp_regs)}).",
                            )
                        )
                    locked_bp_all_v = locked_bp_all_v.loc[
                        locked_bp_all_v["region"].astype(str).isin(declared_region_filter)
                    ].copy()
                    bp_regs = locked_bp_all_v["region"].astype(str).tolist()
                locked_bp_filtered_v = locked_bp_all_v.copy()
                has_bp_regs = any(r != "unmapped" for r in bp_regs)
                inf_bp_v = SubjectInferenceEngine(
                    bundle.recordings,
                    experimental_design=bundle.experimental_design,
                )
                if not locked_bp_all_v.empty:
                    recomputed_anim_lfp_bp_band = inf_bp_v.aggregate_to_inference_units(locked_bp_all_v, label_column="band")
                    if has_bp_regs:
                        locked_bp_all_v["region_band"] = (
                            locked_bp_all_v["region"].astype(str) + "__" + locked_bp_all_v["band"].astype(str)
                        )
                        recomputed_anim_lfp_bp_with_unmapped = inf_bp_v.aggregate_to_inference_units(
                            locked_bp_all_v, label_column="region_band"
                        )
                        bp_mapped_only = locked_bp_all_v.loc[locked_bp_all_v["region"].astype(str) != "unmapped"].copy()
                        recomputed_anim_lfp_bp = (
                            inf_bp_v.aggregate_to_inference_units(bp_mapped_only, label_column="region_band")
                            if not bp_mapped_only.empty
                            else recomputed_anim_lfp_bp_with_unmapped
                        )
                    else:
                        recomputed_anim_lfp_bp = recomputed_anim_lfp_bp_band
        except Exception:
            recomputed_anim_lfp_bp = None
            recomputed_anim_lfp_bp_with_unmapped = None
            recomputed_anim_lfp_bp_band = None

    recomputed_anim_epoch_lfp_bp: pd.DataFrame | None = None
    locked_ep_bp_filtered_v: pd.DataFrame | None = None
    if hasattr(bundle, "lfp_epoch_band_power"):
        ep_bp_parts_v = []
        for rid_ep_v in bundle.recording_ids:
            ep_r_v = bundle.lfp_epoch_band_power(rid_ep_v)
            if ep_r_v is not None and not ep_r_v.empty:
                ep_bp_parts_v.append(ep_r_v)
        if ep_bp_parts_v:
            try:
                ep_bp_all_v = pd.concat(ep_bp_parts_v, ignore_index=True)
                if apply_lfp_bp_filter and "channel_id" in ep_bp_all_v.columns:
                    ch_ep_s = ep_bp_all_v["channel_id"].astype(str).str.strip()
                    if ap_per_rec_ch_filter is not None and "recording_id" in ep_bp_all_v.columns:
                        rid_ep_s = ep_bp_all_v["recording_id"].astype(str).str.strip()
                        keep_ep = [
                            c_v in ap_per_rec_ch_filter.get(str(r_v).strip(), set())
                            for r_v, c_v in zip(rid_ep_s, ch_ep_s)
                        ]
                        ep_bp_all_v = ep_bp_all_v.loc[keep_ep].copy()
                    elif ap_global_ch_filter is not None:
                        ep_bp_all_v = ep_bp_all_v.loc[ch_ep_s.isin(ap_global_ch_filter)].copy()
                if declared_band_filter is not None and has_bp_output_table and "band" in ep_bp_all_v.columns:
                    ep_bp_all_v = ep_bp_all_v.loc[
                        ep_bp_all_v["band"].astype(str).str.strip().isin(declared_band_filter)
                    ].copy()
                if declared_region_filter is not None and has_bp_output_table and {"recording_id", "channel_id"} <= set(ep_bp_all_v.columns):
                    ep_regs = [
                        _resolve_locked_lfp_region(str(r_v).strip(), str(c_v).strip())
                        for r_v, c_v in zip(ep_bp_all_v["recording_id"], ep_bp_all_v["channel_id"])
                    ]
                    ep_bp_all_v = ep_bp_all_v.loc[[r in declared_region_filter for r in ep_regs]].copy()
                locked_ep_bp_filtered_v = ep_bp_all_v.copy()
                if not ep_bp_all_v.empty and {"recording_id", "phase", "band"} <= set(ep_bp_all_v.columns):
                    ep_bp_all_v["phase_band"] = (
                        ep_bp_all_v["phase"].astype(str) + "__" + ep_bp_all_v["band"].astype(str)
                    )
                    recomputed_anim_epoch_lfp_bp = SubjectInferenceEngine(
                        bundle.recordings,
                        experimental_design=bundle.experimental_design,
                    ).aggregate_to_inference_units(ep_bp_all_v, label_column="phase_band")
            except Exception:
                recomputed_anim_epoch_lfp_bp = None

    recomputed_anim_lfp_cpl: pd.DataFrame | None = None
    recomputed_anim_lfp_cpl_with_unmapped: pd.DataFrame | None = None
    recomputed_anim_lfp_cpl_band: pd.DataFrame | None = None
    locked_cpl_filtered_v: pd.DataFrame | None = None
    locked_cpl_filter_emptied = False
    locked_cpl_parts_v = []
    for rid_cp_v in bundle.recording_ids:
        cp_r_v = bundle.lfp_coupling(rid_cp_v)
        if cp_r_v is not None and not cp_r_v.empty:
            locked_cpl_parts_v.append(cp_r_v)
    if locked_cpl_parts_v:
        try:
            locked_cpl_all_v = pd.concat(locked_cpl_parts_v, ignore_index=True)
            had_pre_filter_cpl = not locked_cpl_all_v.empty
            if apply_lfp_cpl_filter and {"channel_i", "channel_j"} <= set(locked_cpl_all_v.columns):
                ci_s = locked_cpl_all_v["channel_i"].astype(str).str.strip()
                cj_s = locked_cpl_all_v["channel_j"].astype(str).str.strip()
                if ap_per_rec_ch_filter is not None and "recording_id" in locked_cpl_all_v.columns:
                    rid_cp_s = locked_cpl_all_v["recording_id"].astype(str).str.strip()
                    keep_cp = [
                        (ci_v in ap_per_rec_ch_filter.get(str(r_v).strip(), set()))
                        and (cj_v in ap_per_rec_ch_filter.get(str(r_v).strip(), set()))
                        for r_v, ci_v, cj_v in zip(rid_cp_s, ci_s, cj_s)
                    ]
                    locked_cpl_all_v = locked_cpl_all_v.loc[keep_cp].copy()
                elif ap_global_ch_filter is not None:
                    locked_cpl_all_v = locked_cpl_all_v.loc[
                        ci_s.isin(ap_global_ch_filter) & cj_s.isin(ap_global_ch_filter)
                    ].copy()
            if declared_band_filter is not None and has_cpl_output_table and "band" in locked_cpl_all_v.columns:
                band_s_cp = locked_cpl_all_v["band"].astype(str).str.strip()
                avail_cp_bands = set(band_s_cp.tolist())
                unk_cp_bands = sorted(declared_band_filter - avail_cp_bands)
                if unk_cp_bands and not has_bp_output_table:
                    issues.append(
                        _issue(
                            "INVALID_BAND_FILTER",
                            manifest_path,
                            f"run_manifest.json declared unknown LFP coupling band(s) {unk_cp_bands} "
                            f"(available: {sorted(avail_cp_bands)}).",
                        )
                    )
                locked_cpl_all_v = locked_cpl_all_v.loc[band_s_cp.isin(declared_band_filter)].copy()
            if had_pre_filter_cpl and locked_cpl_all_v.empty:
                locked_cpl_filter_emptied = True
                locked_cpl_filtered_v = locked_cpl_all_v.copy()
            elif not locked_cpl_all_v.empty and {"recording_id", "channel_i", "channel_j", "band"} <= set(locked_cpl_all_v.columns):
                reg_i_v = [
                    _resolve_locked_lfp_region(str(r_v).strip(), str(c_v).strip())
                    for r_v, c_v in zip(locked_cpl_all_v["recording_id"], locked_cpl_all_v["channel_i"])
                ]
                reg_j_v = [
                    _resolve_locked_lfp_region(str(r_v).strip(), str(c_v).strip())
                    for r_v, c_v in zip(locked_cpl_all_v["recording_id"], locked_cpl_all_v["channel_j"])
                ]
                locked_cpl_all_v["region_i"] = reg_i_v
                locked_cpl_all_v["region_j"] = reg_j_v
                locked_cpl_all_v["region_pair"] = ["|".join(sorted((a, b))) for a, b in zip(reg_i_v, reg_j_v)]
                locked_cpl_all_v["pair_scope"] = [
                    "unmapped" if (a == "unmapped" or b == "unmapped") else ("within_region" if a == b else "between_region")
                    for a, b in zip(reg_i_v, reg_j_v)
                ]
                if declared_region_filter is not None and has_cpl_output_table:
                    locked_cpl_all_v = locked_cpl_all_v.loc[
                        locked_cpl_all_v["region_i"].astype(str).isin(declared_region_filter)
                        & locked_cpl_all_v["region_j"].astype(str).isin(declared_region_filter)
                    ].copy()
                if declared_coupling_scope is not None and has_cpl_output_table:
                    locked_cpl_all_v = locked_cpl_all_v.loc[
                        locked_cpl_all_v["pair_scope"].astype(str).str.lower().isin(declared_coupling_scope)
                    ].copy()
                locked_cpl_filtered_v = locked_cpl_all_v.copy()
                if locked_cpl_all_v.empty:
                    locked_cpl_filter_emptied = True
                else:
                    has_cpl_regs = any(
                        str(s) != "unmapped" for s in locked_cpl_all_v["pair_scope"].tolist()
                    )
                    cpl_for_agg_v = locked_cpl_all_v.assign(
                        channel_id=locked_cpl_all_v["channel_i"].astype(str) + "|" + locked_cpl_all_v["channel_j"].astype(str)
                    )
                    inf_cp_v = SubjectInferenceEngine(
                        bundle.recordings,
                        experimental_design=bundle.experimental_design,
                    )
                    recomputed_anim_lfp_cpl_band = inf_cp_v.aggregate_to_inference_units(cpl_for_agg_v, label_column="band")
                    if has_cpl_regs:
                        cpl_for_agg_v["pair_band_label"] = (
                            cpl_for_agg_v["region_pair"].astype(str) + "__" + cpl_for_agg_v["band"].astype(str)
                        )
                        recomputed_anim_lfp_cpl_with_unmapped = inf_cp_v.aggregate_to_inference_units(
                            cpl_for_agg_v, label_column="pair_band_label"
                        )
                        cpl_mapped_only = cpl_for_agg_v.loc[cpl_for_agg_v["pair_scope"].astype(str) != "unmapped"].copy()
                        recomputed_anim_lfp_cpl = (
                            inf_cp_v.aggregate_to_inference_units(cpl_mapped_only, label_column="pair_band_label")
                            if not cpl_mapped_only.empty
                            else recomputed_anim_lfp_cpl_with_unmapped
                        )
                    else:
                        recomputed_anim_lfp_cpl = recomputed_anim_lfp_cpl_band
        except Exception:
            recomputed_anim_lfp_cpl = None
            recomputed_anim_lfp_cpl_with_unmapped = None
            recomputed_anim_lfp_cpl_band = None

    # Re-derive locked Spike-Field PPC (default or custom phase_band_hz) whenever PPC tables are exported!
    has_ppc_output_table = (
        any("spike_field_ppc" in t_p.stem.lower() for t_p in tables)
        or ("spike_field_ppc" in all_discovered_cols)
        or ("spike_field_ppc" in all_discovered_endpoints)
    )
    locked_ppc_unit_v: pd.DataFrame | None = None
    recomputed_anim_ppc: pd.DataFrame | None = None
    raw_bands_dict_cfg = manifest_cfg.get("bands") if isinstance(manifest_cfg.get("bands"), dict) else (
        extra.get("bands") if isinstance(extra.get("bands"), dict) else None
    )
    parsed_custom_ppc_bands: dict[str, tuple[float, float]] = {}
    if isinstance(raw_bands_dict_cfg, dict):
        for bk_c, bv_c in raw_bands_dict_cfg.items():
            bk_s = str(bk_c).strip()
            if bk_s and isinstance(bv_c, (list, tuple)) and len(bv_c) == 2:
                b_lo_c = _safe_float(bv_c[0])
                b_hi_c = _safe_float(bv_c[1])
                if np.isfinite(b_lo_c) and np.isfinite(b_hi_c) and 0.0 < b_lo_c < b_hi_c:
                    parsed_custom_ppc_bands[bk_s] = (b_lo_c, b_hi_c)
    if has_ppc_output_table:
        ppc_parts_v: list[pd.DataFrame] = []
        try:
            if custom_phase_band_v is not None and hasattr(bundle, "compute_spike_field_ppc"):
                custom_ppc_key = f"custom_{float(custom_phase_band_v[0]):g}_{float(custom_phase_band_v[1]):g}Hz"
                for rid_pp_v in bundle.recording_ids:
                    if bundle.lfp_traces(rid_pp_v) is not None:
                        pp_r = bundle.compute_spike_field_ppc(rid_pp_v, bands={custom_ppc_key: custom_phase_band_v})
                        if pp_r is not None and not pp_r.empty:
                            ppc_parts_v.append(pp_r)
            elif parsed_custom_ppc_bands and hasattr(bundle, "compute_spike_field_ppc"):
                for rid_pp_v in bundle.recording_ids:
                    if bundle.lfp_traces(rid_pp_v) is not None:
                        pp_r = bundle.compute_spike_field_ppc(rid_pp_v, bands=parsed_custom_ppc_bands)
                        if pp_r is not None and not pp_r.empty:
                            ppc_parts_v.append(pp_r)
            elif hasattr(bundle, "spike_field_ppc"):
                for rid_pp_v in bundle.recording_ids:
                    pp_r = bundle.spike_field_ppc(rid_pp_v)
                    if pp_r is not None and not pp_r.empty:
                        ppc_parts_v.append(pp_r)
            if ppc_parts_v:
                locked_ppc_unit_v = pd.concat(ppc_parts_v, ignore_index=True)
                if declared_band_filter is not None and "band" in locked_ppc_unit_v.columns:
                    locked_ppc_unit_v = locked_ppc_unit_v.loc[
                        locked_ppc_unit_v["band"].astype(str).str.strip().isin(declared_band_filter)
                    ].copy()
                if not locked_ppc_unit_v.empty and "band" in locked_ppc_unit_v.columns:
                    recomputed_anim_ppc = SubjectInferenceEngine(
                        bundle.recordings,
                        experimental_design=bundle.experimental_design,
                    ).aggregate_to_inference_units(locked_ppc_unit_v, label_column="band")
        except Exception:
            locked_ppc_unit_v = None
            recomputed_anim_ppc = None

    locked_ap_is_empty = (not locked_ap_parts_v) or (locked_ap_filtered_v is None) or locked_ap_filtered_v.empty
    locked_bp_is_empty = (not locked_bp_parts_v) or (locked_bp_filtered_v is None) or locked_bp_filtered_v.empty
    locked_ep_bp_is_empty = (locked_ep_bp_filtered_v is None) or locked_ep_bp_filtered_v.empty
    locked_cpl_is_empty = (not locked_cpl_parts_v) or locked_cpl_filter_emptied or (locked_cpl_filtered_v is None) or locked_cpl_filtered_v.empty
    locked_ppc_is_empty = has_ppc_output_table and ((locked_ppc_unit_v is None) or locked_ppc_unit_v.empty)

    # Re-scope expected LFP recording / animal-group grids AFTER declared channel/band/region/coupling filters!
    if apply_lfp_ch_filter or (declared_region_filter is not None and has_ap_output_table):
        expected_ap_recordings = (
            set(locked_ap_filtered_v["recording_id"].astype(str).str.strip())
            if (locked_ap_filtered_v is not None and not locked_ap_filtered_v.empty and "recording_id" in locked_ap_filtered_v.columns)
            else set()
        )
        expected_ap_animal_groups = {rec_to_animal_group[r] for r in expected_ap_recordings if r in rec_to_animal_group}
    if ap_reg_mapped_recs is not None:
        expected_ap_region_recordings = set(ap_reg_mapped_recs)
    else:
        expected_ap_region_recordings = set(expected_ap_recordings)
    if apply_lfp_bp_filter or ((declared_band_filter is not None or declared_region_filter is not None) and has_bp_output_table):
        expected_lfp_bp_recordings = (
            set(locked_bp_filtered_v["recording_id"].astype(str).str.strip())
            if (locked_bp_filtered_v is not None and not locked_bp_filtered_v.empty and "recording_id" in locked_bp_filtered_v.columns)
            else set()
        )
        expected_lfp_bp_animal_groups = {
            rec_to_animal_group[r] for r in expected_lfp_bp_recordings if r in rec_to_animal_group
        }
    if apply_lfp_cpl_filter or ((declared_band_filter is not None or declared_region_filter is not None or declared_coupling_scope is not None) and has_cpl_output_table):
        expected_cpl_recordings = (
            set(locked_cpl_filtered_v["recording_id"].astype(str).str.strip())
            if (locked_cpl_filtered_v is not None and not locked_cpl_filtered_v.empty and "recording_id" in locked_cpl_filtered_v.columns)
            else set()
        )
        expected_cpl_animal_groups = {rec_to_animal_group[r] for r in expected_cpl_recordings if r in rec_to_animal_group}

    expected_ppc_recordings: set[str] = (
        set(locked_ppc_unit_v["recording_id"].astype(str).str.strip())
        if (locked_ppc_unit_v is not None and not locked_ppc_unit_v.empty and "recording_id" in locked_ppc_unit_v.columns)
        else set()
    )
    expected_ppc_animal_groups: set[tuple[str, str]] = {
        rec_to_animal_group[r] for r in expected_ppc_recordings if r in rec_to_animal_group
    }

    # Hoisted single source of truth for per-unit phase-evoked derivation (`locked_pe_rows`)!
    # Uses `known_unipolar_chs` (NEVER `avail_lfp_chs`, so bipolar `L01-L02` splits cleanly!) and
    # `select_single_phase_lfp_channel`, driving BOTH `expected_pe_*` grids AND Section 4 validation.
    phase_playbook = manifest_cmd == "playbook:region_coupling_phase_evoked"
    has_pe_output_table = (
        phase_playbook or any("phase_evoked" in t_p.stem.lower() for t_p in tables)
        or bool(
            {"n_events_with_phase", "evoked_response_probability", "phase_modulation_depth_prob", "phase_ppc", "stimulus_phase_ppc"}
            & all_discovered_cols
        )
        or bool(
            {"evoked_response_probability", "phase_modulation_depth_prob", "phase_ppc", "stimulus_phase_ppc"}
            & all_discovered_endpoints
        )
    )
    locked_pe_rows: list[dict[str, Any]] = []
    locked_unpaired = []
    if has_pe_output_table and not has_invalid_evoked_win_cfg:
        eff_ev_win_h = valid_evoked_win_ms if valid_evoked_win_ms is not None else (0.0, 200.0)
        ew_s_h, ew_e_h = eff_ev_win_h[0] / 1000.0, eff_ev_win_h[1] / 1000.0
        ew_decl_h = ew_e_h - ew_s_h
        pe_mvf_h = safe_manifest_mvf
        pe_nbins_h = max(1, _safe_cfg_int(manifest_cfg, "n_phase_bins", 4))
        wbc_reg_pe_h = _build_bundle_region_lookup(bundle.regions, stream_id="WBC", allow_wbc_fallback=False)
        geom_df_pe_h = getattr(bundle, "geometry", None)

        def _resolve_unit_reg_pe_h(rid_u_s: str, cid_u_s: str) -> str:
            if not cid_u_s:
                return "unmapped"
            reg_w = wbc_reg_pe_h[0].get((rid_u_s, cid_u_s), wbc_reg_pe_h[1].get(cid_u_s, "unmapped"))
            if reg_w != "unmapped":
                return reg_w
            src_dom_u = str(bundle.lfp_source_domain(rid_u_s)).strip().upper() if hasattr(bundle, "lfp_source_domain") else "WBC"
            if src_dom_u == "WBC":
                return _resolve_locked_lfp_region(rid_u_s, cid_u_s)
            return "unmapped"

        for rid_pe in bundle.recording_ids:
            if rid_pe not in pure_sua_recordings or rid_pe not in expected_sua_recordings or rid_pe not in clocks_by_rec:
                continue
            geom_xy_pe_h = build_geometry_xy_map(geom_df_pe_h, recording_id=rid_pe)
            if custom_phase_band_v is not None and hasattr(bundle, "compute_event_pre_onset_phases"):
                try:
                    ph_pe = bundle.compute_event_pre_onset_phases(rid_pe, band_hz=custom_phase_band_v, event_name=req_ev_filter)
                except Exception:
                    ph_pe = None
            else:
                ph_pe = bundle.event_pre_onset_phases(rid_pe)
            if ph_pe is None or ph_pe.empty or "phase_rad" not in ph_pe.columns:
                continue
            w_ph_all = ph_pe.copy()
            if "event_name" not in w_ph_all.columns:
                w_ph_all["event_name"] = "default_event"
            w_ph_all["event_name"] = w_ph_all["event_name"].fillna("").astype(str).str.strip()
            if req_ev_filter:
                w_ph_all = w_ph_all.loc[w_ph_all["event_name"] == req_ev_filter]
            w_ph_all = w_ph_all.dropna(subset=["phase_rad"])
            if w_ph_all.empty:
                continue

            units_pe_df = bundle.curated_units(rid_pe)
            pk_ch_pe: dict[str, str] = {}
            if not units_pe_df.empty and "unit_key" in units_pe_df.columns:
                for ur_pe in units_pe_df.itertuples(index=False):
                    uk_p = str(getattr(ur_pe, "unit_key", "")).strip()
                    pch_p = str(getattr(ur_pe, "peak_channel_id", "") or getattr(ur_pe, "channel_id", "") or getattr(ur_pe, "mask_key", "") or "").strip()
                    if uk_p and pch_p:
                        pk_ch_pe[uk_p] = pch_p

            has_ch_pe = "channel_id" in w_ph_all.columns
            known_u_chs_pe = set(pk_ch_pe.values())
            known_unipolar_pe: set[str] = (
                known_u_chs_pe
                | set(geom_xy_pe_h.keys())
                | {cid for (rk_p, cid) in lfp_wbc_reg[0] if rk_p == str(rid_pe)}
                | set(lfp_wbc_reg[1].keys())
                | {cid for (rk_p, cid) in lfp_strict_reg[0] if rk_p == str(rid_pe)}
                | set(lfp_strict_reg[1].keys())
            )
            for qc_attr_p in ("channel_qc", "lfp_channel_qc"):
                qc_fn_p = getattr(bundle, qc_attr_p, None)
                if callable(qc_fn_p):
                    try:
                        qc_df_p = qc_fn_p(rid_pe)
                        if qc_df_p is not None and not qc_df_p.empty and "channel_id" in qc_df_p.columns:
                            known_unipolar_pe.update(
                                str(c).strip() for c in qc_df_p["channel_id"].dropna().tolist() if str(c).strip()
                            )
                    except Exception:
                        pass

            for ev_nm_k, sub_ph_k in w_ph_all.groupby("event_name", sort=False):
                sub_ph_k = sub_ph_k.copy()
                if custom_phase_band_v is not None:
                    band_tag_v = f"pre_onset_{custom_phase_band_v[0]:g}_{custom_phase_band_v[1]:g}Hz_evoked"
                else:
                    band_tag_v = "pre_onset_theta_evoked"
                    for lo_c, hi_c in (("phase_band_lo_hz", "phase_band_hi_hz"), ("band_lo_hz", "band_hi_hz")):
                        if lo_c in sub_ph_k.columns and hi_c in sub_ph_k.columns:
                            lo_u = pd.to_numeric(sub_ph_k[lo_c], errors="coerce").dropna().unique()
                            hi_u = pd.to_numeric(sub_ph_k[hi_c], errors="coerce").dropna().unique()
                            if lo_u.size == 1 and hi_u.size == 1:
                                lo_v, hi_v = float(lo_u[0]), float(hi_u[0])
                                if np.isfinite(lo_v) and np.isfinite(hi_v) and 0.0 < lo_v < hi_v:
                                    if not (abs(lo_v - 4.0) <= 1e-6 and abs(hi_v - 8.0) <= 1e-6):
                                        band_tag_v = f"pre_onset_{lo_v:g}_{hi_v:g}Hz_evoked"
                                    break
                if has_ch_pe:
                    sub_ph_k["_ch_str"] = sub_ph_k["channel_id"].fillna("").astype(str).str.strip()
                    avail_lfp_chs_k = sorted({c for c in sub_ph_k["_ch_str"].tolist() if c})
                    lfp_reg_by_ch_k = {c: _resolve_locked_lfp_region(rid_pe, c) for c in avail_lfp_chs_k}
                    const_by_lfp_k = {
                        c: split_lfp_constituents(c, known_unipolar_pe)
                        for c in avail_lfp_chs_k
                    }
                    phase_by_ch_k = {
                        c: grp_c[["event_id", "event_time_s", "phase_rad"]]
                        .drop_duplicates(subset=["event_id", "event_time_s"])
                        .sort_values("event_time_s")
                        for c, grp_c in sub_ph_k.groupby("_ch_str", sort=False)
                    }
                else:
                    avail_lfp_chs_k = []
                    lfp_reg_by_ch_k = {}
                    const_by_lfp_k = {}
                    phase_by_ch_k = {}
                scope_k = f"{band_tag_v}__{ev_nm_k}" if ev_nm_k else band_tag_v
                for uk_k, sp_raw_k in pure_sua_trains_by_rec.get(rid_pe, {}).items():
                    uk_ks = str(uk_k)
                    if uk_ks not in expected_units_by_rec.get(rid_pe, set()):
                        continue
                    u_ch_k = pk_ch_pe.get(uk_ks, "")
                    u_reg_k = _resolve_unit_reg_pe_h(rid_pe, u_ch_k)
                    chosen_ch_k, pair_scope_k = select_single_phase_lfp_channel(
                        u_ch_k, u_reg_k, avail_lfp_chs_k,
                        lfp_reg_by_ch=lfp_reg_by_ch_k, constituents_by_lfp=const_by_lfp_k,
                        geom_xy=geom_xy_pe_h,
                    )
                    if not chosen_ch_k:
                        locked_unpaired.append(dict(recording_id=str(rid_pe), unit_key=uk_ks, event_name=str(ev_nm_k),
                                                    reason="no_unique_lfp_channel", scope=pair_scope_k))
                        continue
                    ev_phase_k = phase_by_ch_k[chosen_ch_k]
                    if ev_phase_k.empty:
                        continue
                    ev_ts_k = ev_phase_k["event_time_s"].to_numpy(float)
                    ev_rads_k = ev_phase_k["phase_rad"].to_numpy(float)
                    ev_deg_k = np.degrees(ev_rads_k) % 360.0
                    bin_idx_k = np.clip((ev_deg_k / (360.0 / pe_nbins_h)).astype(int), 0, pe_nbins_h - 1)

                    sp_k = np.sort(np.asarray(sp_raw_k, dtype=float))
                    mk_k = mask_key_by_rec_unit.get((rid_pe, uk_ks))
                    obs_m_k = np.zeros(len(ev_ts_k), dtype=bool)
                    resp_m_k = np.zeros(len(ev_ts_k), dtype=bool)
                    lats_k: list[float] = []
                    for i_ev, t0_pe in enumerate(ev_ts_k):
                        spn_pe = clocks_by_rec[rid_pe].clean_spans(t0_pe + ew_s_h, t0_pe + ew_e_h, mask_key=mk_k)
                        vd_pe = total_interval_duration(spn_pe)
                        if not has_sufficient_valid_duration(vd_pe, ew_decl_h, pe_mvf_h):
                            continue
                        obs_m_k[i_ev] = True
                        if sp_k.size and spn_pe:
                            kept_pe = sp_k[mask_times_to_intervals(sp_k, spn_pe)]
                            if kept_pe.size:
                                resp_m_k[i_ev] = True
                                lats_k.append(float((kept_pe[0] - t0_pe) * 1000.0))
                    n_obs_k = int(np.count_nonzero(obs_m_k))
                    bin_p_k = [
                        float(np.mean(resp_m_k[obs_m_k & (bin_idx_k == b_i)]))
                        for b_i in range(pe_nbins_h)
                        if int(np.count_nonzero(obs_m_k & (bin_idx_k == b_i))) >= 2
                    ]
                    mean_bp_k = float(np.mean(bin_p_k)) if bin_p_k else np.nan
                    mod_d_k = (
                        float((max(bin_p_k) - min(bin_p_k)) / mean_bp_k)
                        if (n_obs_k >= 6 and len(bin_p_k) >= 2 and np.isfinite(mean_bp_k) and mean_bp_k > 0.0)
                        else np.nan
                    )
                    resp_ph_k = ev_rads_k[obs_m_k & resp_m_k]
                    ph_ppc_k = pairwise_phase_consistency(resp_ph_k) if resp_ph_k.size >= 5 else np.nan
                    stim_ppc_k = pairwise_phase_consistency(ev_rads_k[obs_m_k]) if n_obs_k >= 5 else np.nan
                    locked_pe_rows.append(
                        {
                            "recording_id": rid_pe,
                            "unit_key": uk_ks,
                            "event_name": str(ev_nm_k),
                            "phase_scope": scope_k,
                            "lfp_pairing_scope": pair_scope_k,
                            "paired_lfp_channel": chosen_ch_k,
                            "n_paired_lfp_channels": 1,
                            "n_events_with_phase": int(len(ev_ts_k)),
                            "n_observable_events": n_obs_k,
                            "evoked_response_probability": float(np.mean(resp_m_k[obs_m_k])) if n_obs_k > 0 else np.nan,
                            "median_first_spike_latency_ms": float(np.median(lats_k)) if lats_k else np.nan,
                            "phase_modulation_depth_prob": mod_d_k,
                            "phase_ppc": ph_ppc_k,
                            "stimulus_phase_ppc": stim_ppc_k,
                        }
                    )
        expected_pe_recordings = {str(r["recording_id"]).strip() for r in locked_pe_rows}
        expected_pe_animal_groups = {
            rec_to_animal_group[rid] for rid in expected_pe_recordings if rid in rec_to_animal_group
        }
    elif has_pe_output_table:
        for rid_pe in sorted(pure_sua_recordings & expected_sua_recordings):
            ph_probe = bundle.event_pre_onset_phases(rid_pe)
            if ph_probe is not None and not ph_probe.empty and "phase_rad" in ph_probe.columns:
                if req_ev_filter and "event_name" in ph_probe.columns:
                    ph_probe = ph_probe.loc[ph_probe["event_name"].fillna("").astype(str).str.strip() == req_ev_filter]
                if not ph_probe.dropna(subset=["phase_rad"]).empty:
                    expected_pe_recordings.add(rid_pe)
                    if rid_pe in rec_to_animal_group:
                        expected_pe_animal_groups.add(rec_to_animal_group[rid_pe])

    if phase_playbook and not has_invalid_evoked_win_cfg:
        expected_exclusions = sorted(json.dumps(row, sort_keys=True) for row in locked_unpaired)
        declared = extra.get("unpaired_phase_units", [])
        if not isinstance(declared,list) or sorted(json.dumps(row, sort_keys=True) for row in declared) != expected_exclusions:
            issues.append(_issue("PHASE_EVOKED_GRID_MISMATCH", manifest_path, "Unpaired phase exclusions disagree with the locked channel assignments."))
        if locked_pe_rows and not (out/"unit_phase_evoked_summary.parquet").is_file():
            issues.append(_issue("PHASE_EVOKED_GRID_MISMATCH", out, "Missing paired phase summary."))
    recomputed_anim_pe: pd.DataFrame | None = None
    recomputed_anim_pe_by_ev: pd.DataFrame | None = None
    if locked_pe_rows:
        try:
            _pe_unit_df_h = pd.DataFrame(locked_pe_rows)
            _inf_pe_h = SubjectInferenceEngine(bundle.recordings, experimental_design=bundle.experimental_design)
            recomputed_anim_pe = _inf_pe_h.aggregate_to_inference_units(_pe_unit_df_h, label_column="phase_scope")
            if "event_name" in _pe_unit_df_h.columns:
                recomputed_anim_pe_by_ev = _inf_pe_h.aggregate_to_inference_units(_pe_unit_df_h, label_column="event_name")
        except Exception:
            recomputed_anim_pe = None
            recomputed_anim_pe_by_ev = None
    locked_pe_is_empty = has_pe_output_table and (not has_invalid_evoked_win_cfg) and (not locked_pe_rows)

    override_anim_map: dict[str, pd.DataFrame] = {}
    if recomputed_anim_slopes is not None:
        override_anim_map["animal_adaptation_slopes"] = recomputed_anim_slopes
    if recomputed_anim_ap is not None:
        override_anim_map["animal_lfp_aperiodic"] = recomputed_anim_ap
        override_anim_map["lfp_aperiodic_animal"] = recomputed_anim_ap
    if recomputed_anim_ap_region is not None:
        override_anim_map["animal_lfp_aperiodic_by_region"] = recomputed_anim_ap_region
    if recomputed_anim_lfp_bp is not None:
        override_anim_map["animal_lfp_region_bands"] = recomputed_anim_lfp_bp
        override_anim_map["lfp_band_power_animal"] = recomputed_anim_lfp_bp
    if recomputed_anim_lfp_bp_with_unmapped is not None:
        override_anim_map["animal_lfp_region_bands_with_unmapped"] = recomputed_anim_lfp_bp_with_unmapped
    if recomputed_anim_lfp_bp_band is not None:
        override_anim_map["animal_lfp_bands_only"] = recomputed_anim_lfp_bp_band
    if recomputed_anim_epoch_lfp_bp is not None:
        override_anim_map["lfp_epoch_band_power_animal"] = recomputed_anim_epoch_lfp_bp
    if recomputed_anim_lfp_cpl is not None:
        override_anim_map["animal_lfp_coupling"] = recomputed_anim_lfp_cpl
    if recomputed_anim_lfp_cpl_with_unmapped is not None:
        override_anim_map["animal_lfp_coupling_with_unmapped"] = recomputed_anim_lfp_cpl_with_unmapped
    if recomputed_anim_lfp_cpl_band is not None:
        override_anim_map["animal_lfp_coupling_bands_only"] = recomputed_anim_lfp_cpl_band
    if recomputed_anim_ppc is not None:
        override_anim_map["animal_spike_field_ppc"] = recomputed_anim_ppc
    if recomputed_anim_pe is not None:
        override_anim_map["animal_phase_evoked_summary"] = recomputed_anim_pe
    if recomputed_anim_pe_by_ev is not None:
        override_anim_map["animal_phase_evoked_by_event"] = recomputed_anim_pe_by_ev

    for pq_p, csv_p in stem_pairs:
        try:
            d_pq = read_table(pq_p)
            d_csv = read_table(csv_p)
            same, reason = _tables_values_equal(d_pq, d_csv)
            if not same:
                issues.append(_issue("PARQUET_CSV_MISMATCH", csv_p, f"{pq_p.name} vs {csv_p.name}: {reason}"))
        except Exception as exc:
            issues.append(_issue("UNREADABLE_TABLE_PAIR", csv_p, str(exc)))

    for tbl in tables:
        try:
            df = read_table(tbl)
        except Exception as exc:
            issues.append(_issue("UNREADABLE_TABLE", tbl, str(exc)))
            continue
        cols = set(df.columns)
        # Reject any +/-inf value in numeric metric or inferential columns (never valid observations!)
        if not df.empty:
            inf_bad_cols: list[str] = []
            for c_inf in df.columns:
                if pd.api.types.is_bool_dtype(df[c_inf]):
                    continue
                if pd.api.types.is_numeric_dtype(df[c_inf]):
                    arr_inf = pd.to_numeric(df[c_inf], errors="coerce").to_numpy(float)
                    if np.any(np.isinf(arr_inf)):
                        inf_bad_cols.append(str(c_inf))
            if inf_bad_cols:
                issues.append(
                    _issue(
                        "NON_FINITE_INF_VALUE",
                        tbl,
                        f"Table contains infinite (+/-inf) value(s) in column(s) {inf_bad_cols[:6]}; "
                        "non-finite infinities must not be counted as valid measurements or exported as statistics.",
                    )
                )
        inf_present = sorted(_INFERENTIAL_COLS & cols)
        is_sub_animal_tbl = _is_sub_animal_table(df)
        rate_cols = [c for c in _RATE_COLS if c in cols]
        ent_cols = [c for c in _GRID_ENTITY_COLS if c in cols]
        win_cols = [c for c in _GRID_WINDOW_COLS if c in cols]

        # Animal adaptation slopes MUST equal the unit -> recording -> animal aggregation of slopes re-fitted
        # from the exported unit trial rows (never trusted as an independent, freely editable table).
        if (
            recomputed_anim_slopes is not None
            and "adaptation_slope_hz_per_trial" in cols
            and {"inference_unit_id", "group", "analysis_label"} <= cols
            and not inf_present
            and not is_sub_animal_tbl
        ):
            exp_sl_map = {
                (str(r.inference_unit_id).strip(), str(r.group).strip(), str(r.analysis_label).strip()): r
                for r in recomputed_anim_slopes.itertuples(index=False)
            }
            obs_sl_keys = [
                (str(r.inference_unit_id).strip(), str(r.group).strip(), str(r.analysis_label).strip())
                for r in df.itertuples(index=False)
            ]
            sl_errs: list[str] = []
            miss_sl = sorted(set(exp_sl_map) - set(obs_sl_keys))
            extra_sl = sorted(set(obs_sl_keys) - set(exp_sl_map))
            if miss_sl:
                sl_errs.append(f"missing animal slope row(s) {miss_sl[:4]}")
            if extra_sl:
                sl_errs.append(f"unexpected animal slope row(s) {extra_sl[:4]}")
            for r_sl, k_sl in zip(df.itertuples(index=False), obs_sl_keys):
                exp_r_sl = exp_sl_map.get(k_sl)
                if exp_r_sl is None:
                    continue
                for c_sl in (
                    "adaptation_slope_hz_per_trial",
                    "adaptation_slope_hz_per_min",
                    "last_minus_first_delta_hz",
                    "own_last_minus_first_delta_hz",
                    "own_valid_trial_span",
                    "own_delta_hz_per_trial_span",
                    "n_valid_trials",
                ):
                    if c_sl not in cols or not hasattr(exp_r_sl, c_sl):
                        continue
                    rv_sl = float(pd.to_numeric(pd.Series([getattr(r_sl, c_sl)]), errors="coerce").iloc[0])
                    ev_sl = float(pd.to_numeric(pd.Series([getattr(exp_r_sl, c_sl)]), errors="coerce").iloc[0])
                    if np.isfinite(rv_sl) != np.isfinite(ev_sl) or (
                        np.isfinite(ev_sl) and not np.isclose(rv_sl, ev_sl, rtol=1e-6, atol=1e-9)
                    ):
                        sl_errs.append(f"{k_sl}.{c_sl}={rv_sl:.6g} != re-fitted from unit trials {ev_sl:.6g}")
                if len(sl_errs) >= 5:
                    break
            if sl_errs:
                issues.append(
                    _issue(
                        "ADAPTATION_SLOPE_MISMATCH",
                        tbl,
                        "Animal adaptation slopes disagree with slopes re-fitted from unit trial responses: "
                        + "; ".join(sl_errs[:5]),
                    )
                )

        # 4a. Pseudoreplication caution & inferential statistics validity checks (including empty-table rejection!)
        if inf_present:
            stem_low_inf = tbl.stem.lower()
            leaked = sorted(_FORBIDDEN_ENTITY_COLS & cols)
            if is_sub_animal_tbl:
                sub_desc = leaked if leaked else ["sub_animal_statistical_unit"]
                issues.append(
                    _warning(
                        "PSEUDOREPLICATION_CAUTION",
                        tbl,
                        f"CAUTION (Pseudoreplication Risk): Table has inferential column(s) {inf_present} at sub-animal level "
                        f"({sub_desc}). Sub-animal statistics are retained for exploratory sensitivity, but observations "
                        "within the same animal are non-independent — interpret p/q values with caution alongside "
                        "animal-level summaries.",
                    )
                )
            is_first_last_tbl = tbl.stem == "first_vs_last_trial_paired" or (
                "contrast" in cols
                and not df.empty
                and df["contrast"].astype(str).str.strip().str.match(r"^trial_\d+_vs_trial_\d+$").any()
            )
            if df.empty:
                expect_nonempty_inf = False
                if tbl.stem == "first_vs_last_trial_paired":
                    expect_nonempty_inf = len(ordered_protocol_trials) >= 2 and bool(expected_sua_event_animal_groups)
                elif "adaptation" in stem_low_inf or "trial" in stem_low_inf or is_repeated_trial_context:
                    expect_nonempty_inf = bool(expected_sua_event_animal_groups)
                elif "phase_paired" in stem_low_inf or "paired_phase" in stem_low_inf or "kinetics" in stem_low_inf:
                    expect_nonempty_inf = len(bundle_phases_set) >= 2 and bool(expected_sua_sliding_animal_groups)
                elif "phase_evoked" in stem_low_inf:
                    expect_nonempty_inf = bool(expected_pe_animal_groups)
                elif "coupling" in stem_low_inf:
                    expect_nonempty_inf = bool(expected_cpl_animal_groups)
                elif "aperiodic" in stem_low_inf:
                    expect_nonempty_inf = bool(expected_ap_animal_groups)
                elif "lfp" in stem_low_inf or (
                    "band" in stem_low_inf
                    and (tbl.stem in _KNOWN_LFP_BAND_STEMS or bool(_bp_metric_cols & cols))
                ):
                    expect_nonempty_inf = bool(expected_lfp_bp_animal_groups)
                else:
                    expect_nonempty_inf = bool(expected_sua_animal_groups or expected_all_animal_groups)

                if expect_nonempty_inf:
                    issues.append(
                        _issue(
                            "EMPTY_REQUIRED_OUTPUT_TABLE",
                            tbl,
                            f"Inferential table {tbl.name!r} has 0 rows even though locked protocol contains analyzable data.",
                        )
                    )
                if tbl.stem == "first_vs_last_trial_paired" and len(ordered_protocol_trials) >= 2 and expected_sua_event_animal_groups:
                    issues.append(
                        _issue(
                            "FIRST_LAST_TRIAL_ENDPOINT_MISMATCH",
                            tbl,
                            f"first_vs_last_trial_paired is empty; expected contrast "
                            f"{ordered_protocol_trials[-1]}_vs_{ordered_protocol_trials[0]}.",
                        )
                    )
            else:
                if "test_status" in cols:
                    st_s = df["test_status"].fillna("").astype(str).str.strip().str.lower()
                    untested = (
                        st_s.str.startswith("descriptive_underpowered")
                        | st_s.str.startswith("not_estimable")
                        | st_s.str.startswith("no_shared")
                        | st_s.str.startswith("unsupported")
                    )
                    if untested.any():
                        _null_inf_toks = {"", "nan", "none", "null", "na", "<na>", "nat"}
                        for ic in inf_present:
                            raw_ic = df.loc[untested, ic]
                            iv = pd.to_numeric(raw_ic, errors="coerce")
                            has_bad_txt_ic = (
                                raw_ic.notna()
                                & iv.isna()
                                & (~raw_ic.astype(str).str.strip().str.lower().isin(_null_inf_toks))
                            )
                            if iv.notna().any() or has_bad_txt_ic.any():
                                issues.append(
                                    _issue(
                                        "UNDERPOWERED_TEST_HAS_P_VALUE",
                                        tbl,
                                        f"Column {ic!r} has finite or non-null text p/q value(s) on rows gated as untested ({st_s[untested].unique().tolist()[:3]}).",
                                    )
                                )
                                break
                    tested_rows = (st_s == "tested") | st_s.str.startswith("tested_")
                    if tested_rows.any() and "analysis_label" in cols:
                        lab_inf_s = df["analysis_label"].fillna("").astype(str).str.strip()
                        unverified_lab = (
                            lab_inf_s.isin({"aperiodic_range_unknown", "aperiodic_unestimable"})
                            | lab_inf_s.str.endswith("__aperiodic_range_unknown")
                            | lab_inf_s.str.endswith("__aperiodic_unestimable")
                        )
                        if (tested_rows & unverified_lab).any():
                            issues.append(
                                _issue(
                                    "UNVERIFIED_FIT_RANGE_TESTED",
                                    tbl,
                                    "Inferential table ran a group test on unverified 1/f fit range label(s) "
                                    f"({sorted(set(lab_inf_s[tested_rows & unverified_lab]))}); preserve descriptive values only.",
                                )
                            )
                    if tested_rows.any():
                        req_p_cols = [c for c in ("p_value", "fdr_q_value", "q_value", "p_adj") if c in cols] or inf_present
                        for ic in req_p_cols:
                            iv_t = pd.to_numeric(df.loc[tested_rows, ic], errors="coerce")
                            if iv_t.isna().any() or not np.all(np.isfinite(iv_t.to_numpy(float))):
                                issues.append(
                                    _issue(
                                        "TESTED_ROW_MISSING_P_VALUE",
                                        tbl,
                                        f"Row(s) marked test_status='tested' have non-finite {ic!r} (unestimable zero-variance tests must be marked not_estimable).",
                                    )
                                )
                                break
                        # Universal underpowered-test gate: any row marked 'tested' with sample size < minimum_n_for_test fails!
                        min_n_gate = _safe_cfg_int(manifest_cfg, "minimum_n_for_test", 6)
                        if min_n_gate > 0:
                            under_n_msgs: list[str] = []
                            df_tested_n = df.loc[tested_rows]
                            if {"n_vehicle", "n_treatment"} <= cols:
                                # Check DiD arm counts BEFORE `n_pairs` because DiD tables always emit `n_pairs`
                                # (which is 0 on independent Welch DiD rows!).
                                st_did_low = df_tested_n["test_status"].astype(str).str.strip().str.lower()
                                paired_did_m = st_did_low.str.contains("paired", na=False)
                                if paired_did_m.any() and "n_pairs" in cols:
                                    np_did = pd.to_numeric(df_tested_n.loc[paired_did_m, "n_pairs"], errors="coerce")
                                    bad_np_did = np_did.isna() | (np_did < min_n_gate)
                                    if bad_np_did.any():
                                        under_n_msgs.append(f"paired DiD n_pairs={np_did[bad_np_did].tolist()[:3]} < {min_n_gate}")
                                welch_did_m = ~paired_did_m
                                if welch_did_m.any():
                                    nv_s = pd.to_numeric(df_tested_n.loc[welch_did_m, "n_vehicle"], errors="coerce")
                                    nt_s = pd.to_numeric(df_tested_n.loc[welch_did_m, "n_treatment"], errors="coerce")
                                    nv_nt = nv_s + nt_s
                                    min_arm_n = max(3, min_n_gate // 2)
                                    bad_nv_nt = nv_s.isna() | nt_s.isna() | (nv_nt < min_n_gate)
                                    if bad_nv_nt.any():
                                        under_n_msgs.append(f"n_vehicle+n_treatment={nv_nt[bad_nv_nt].tolist()[:3]} < {min_n_gate}")
                                    bad_arm = nv_s.isna() | (nv_s < min_arm_n) | nt_s.isna() | (nt_s < min_arm_n)
                                    if bad_arm.any():
                                        under_n_msgs.append(f"per-arm N < {min_arm_n} (n_vehicle={nv_s[bad_arm].tolist()[:2]}, n_treatment={nt_s[bad_arm].tolist()[:2]})")
                            elif "n_pairs" in cols:
                                np_vals = pd.to_numeric(df_tested_n["n_pairs"], errors="coerce")
                                bad_np = np_vals.isna() | (np_vals < min_n_gate)
                                if bad_np.any():
                                    under_n_msgs.append(f"n_pairs={np_vals[bad_np].tolist()[:3]} < {min_n_gate}")
                            elif "n_animals" in cols:
                                na_vals = pd.to_numeric(df_tested_n["n_animals"], errors="coerce")
                                bad_na = na_vals.isna() | (na_vals < min_n_gate)
                                if bad_na.any():
                                    under_n_msgs.append(f"n_animals={na_vals[bad_na].tolist()[:3]} < {min_n_gate}")
                            else:
                                grp_n_cols_u = [
                                    c for c in cols
                                    if c.startswith("n_") and f"mean_{c[2:]}" in cols
                                ]
                                if grp_n_cols_u:
                                    grp_n_series = [pd.to_numeric(df_tested_n[c], errors="coerce") for c in grp_n_cols_u]
                                    any_gn_na = pd.concat([s.isna() for s in grp_n_series], axis=1).any(axis=1)
                                    tot_gn = sum(s.fillna(0.0) for s in grp_n_series)
                                    bad_tot_gn = any_gn_na | (tot_gn < min_n_gate)
                                    if bad_tot_gn.any():
                                        under_n_msgs.append(f"total group N={tot_gn[bad_tot_gn].tolist()[:3]} < {min_n_gate}")
                                    if len(grp_n_cols_u) >= 2:
                                        min_per_grp = max(3, min_n_gate // 2)
                                        for c_gn, gn_col_v in zip(grp_n_cols_u, grp_n_series):
                                            bad_gn = gn_col_v.isna() | (gn_col_v < min_per_grp)
                                            if bad_gn.any():
                                                under_n_msgs.append(
                                                    f"{c_gn}={gn_col_v[bad_gn].tolist()[:3]} < per-group min {min_per_grp}"
                                                )
                                                break
                            if under_n_msgs:
                                issues.append(
                                    _issue(
                                        "UNDERPOWERED_TEST_MARKED_TESTED",
                                        tbl,
                                        f"Inferential row(s) marked test_status='tested' despite N < minimum_n_for_test ({min_n_gate}): "
                                        + "; ".join(under_n_msgs),
                                    )
                                )
                _null_inf_toks_all = {"", "nan", "none", "null", "na", "<na>", "nat"}
                for ic in inf_present:
                    raw_ic_all = df[ic]
                    iv_ser_all = pd.to_numeric(raw_ic_all, errors="coerce")
                    bad_txt_ic_all = (
                        raw_ic_all.notna()
                        & iv_ser_all.isna()
                        & (~raw_ic_all.astype(str).str.strip().str.lower().isin(_null_inf_toks_all))
                    )
                    if bool(bad_txt_ic_all.any()):
                        issues.append(_issue("INVALID_P_OR_Q_VALUE", tbl, f"Column {ic!r} contains non-numeric text value(s)."))
                    iv_all = iv_ser_all.dropna().to_numpy(float)
                    if iv_all.size and (np.any(iv_all < -1e-12) or np.any(iv_all > 1.0 + 1e-12)):
                        issues.append(_issue("INVALID_P_OR_Q_VALUE", tbl, f"Column {ic!r} has probability outside [0, 1]."))
                if {"p_value", "fdr_q_value"} <= cols:
                    pv = pd.to_numeric(df["p_value"], errors="coerce").to_numpy(float)
                    qv = pd.to_numeric(df["fdr_q_value"], errors="coerce").to_numpy(float)
                    both_pq = np.isfinite(pv) & np.isfinite(qv)
                    if np.any(both_pq) and np.any(qv[both_pq] + 1e-9 < pv[both_pq]):
                        issues.append(_issue("INVALID_P_OR_Q_VALUE", tbl, "fdr_q_value is smaller than raw p_value."))

                # Guard against self-contrasts (e.g., infusion_vs_infusion on a single-phase protocol)
                if "contrast" in cols:
                    self_contrasts = []
                    for c_val in df["contrast"].dropna().astype(str).str.strip().tolist():
                        if "_vs_" in c_val:
                            lhs_c, rhs_c = c_val.split("_vs_", 1)
                            if lhs_c.strip() and lhs_c.strip() == rhs_c.strip():
                                self_contrasts.append(c_val)
                    if self_contrasts:
                        issues.append(
                            _issue(
                                "INVALID_SELF_CONTRAST",
                                tbl,
                                f"Paired contrast table compares a phase/label against itself: {sorted(set(self_contrasts))}.",
                            )
                        )
                if {"pre_label", "post_label"} <= cols:
                    self_did = [
                        f"{a}_vs_{b}"
                        for a, b in zip(
                            df["pre_label"].fillna("").astype(str).str.strip(),
                            df["post_label"].fillna("").astype(str).str.strip(),
                        )
                        if a and a == b
                    ]
                    if self_did:
                        issues.append(
                            _issue(
                                "INVALID_SELF_CONTRAST",
                                tbl,
                                f"Difference-in-Differences table uses identical pre_label and post_label: {sorted(set(self_did))}.",
                            )
                        )
                if (
                    ("phase_paired" in stem_low_inf or "paired_phase" in stem_low_inf or "kinetics" in stem_low_inf or "vehicle_did" in stem_low_inf)
                    and len(bundle_phases_set) < 2
                ):
                    issues.append(
                        _issue(
                            "INVALID_SELF_CONTRAST",
                            tbl,
                            f"Phase contrast/kinetics table {tbl.name!r} has rows even though locked bundle.epochs has fewer than 2 distinct phases ({sorted(bundle_phases_set)}).",
                        )
                    )

                # Guard against fabricated group counts or unknown/misspelled group columns
                true_cohort_groups = {
                    str(g).strip()
                    for g in bundle.recordings["group"].dropna().tolist()
                    if str(g).strip()
                }
                _reserved_n_cols = {
                    "n_groups", "n_pairs", "n_animals", "n_vehicle", "n_treatment",
                    "n_valid_trials", "n_recordings", "n_recordings_in_animal", "n_units",
                    "n_entities_aggregated", "n_events_with_phase", "n_observable_events",
                    "n_permutations_evaluated", "n_levels", "n_units_in_cluster", "n_units_total",
                    "n_channels", "n_fit_bins", "n_spikes",
                }
                unknown_group_cols = sorted(
                    c[2:]
                    for c in cols
                    if c.startswith("n_")
                    and c not in _reserved_n_cols
                    and f"mean_{c[2:]}" in cols
                    and true_cohort_groups
                    and c[2:] not in true_cohort_groups
                )
                if unknown_group_cols:
                    issues.append(
                        _issue(
                            "INVALID_GROUP_ORDER",
                            tbl,
                            f"Inferential table contains unknown/misspelled group column(s) {unknown_group_cols} "
                            f"not present in locked bundle.recordings['group'] ({sorted(true_cohort_groups)}).",
                        )
                    )
                if "n_groups" in cols:
                    ng_vals = pd.to_numeric(df["n_groups"], errors="coerce").dropna().to_numpy(float)
                    if ng_vals.size and true_cohort_groups:
                        max_ng = int(np.max(ng_vals))
                        min_ng = int(np.min(ng_vals))
                        if min_ng < 0 or max_ng > len(true_cohort_groups):
                            issues.append(
                                _issue(
                                    "INVALID_GROUP_COUNT",
                                    tbl,
                                    f"Inferential table reports n_groups in [{min_ng}, {max_ng}], outside valid range "
                                    f"[0, {len(true_cohort_groups)}] for locked bundle.recordings "
                                    f"({sorted(true_cohort_groups)}).",
                                )
                            )
                        elif min_ng < 1 and "test_status" in cols:
                            st_ng = df["test_status"].fillna("").astype(str).str.strip().str.lower()
                            zero_tested = (pd.to_numeric(df["n_groups"], errors="coerce") < 1) & (
                                (st_ng == "tested") | st_ng.str.startswith("tested_")
                            )
                            if zero_tested.any():
                                issues.append(
                                    _issue(
                                        "INVALID_GROUP_COUNT",
                                        tbl,
                                        "Inferential table marks row(s) as tested despite n_groups < 1.",
                                    )
                                )
                    present_group_n_cols = [f"n_{g}" for g in sorted(true_cohort_groups) if f"n_{g}" in cols]
                    if present_group_n_cols and ng_vals.size:
                        if any(int(round(v)) != len(present_group_n_cols) for v in ng_vals):
                            issues.append(
                                _issue(
                                    "INVALID_GROUP_COUNT",
                                    tbl,
                                    f"Inferential table reports n_groups={sorted({int(round(v)) for v in ng_vals})}, "
                                    f"which disagrees with the {len(present_group_n_cols)} distinct group count column(s) "
                                    f"present ({present_group_n_cols}).",
                                )
                            )

                # Recompute inferential test_status, statistic, p_value, and fdr_q_value directly from
                # animal OR sub-animal summary tables + independent SciPy/BH-FDR mathematical cross-check!
                exp_inf_df = _recompute_expected_inferential_table(
                    tbl.stem,
                    df,
                    out_dir=out,
                    bundle=bundle,
                    manifest_cfg=manifest_cfg,
                    anim_tables=discovered_anim_tables,
                    manifest_extra=extra,
                    override_anim_tables=override_anim_map or None,
                    sub_anim_tables=discovered_sub_anim_tables,
                    is_sub_animal=is_sub_animal_tbl,
                )
                if exp_inf_df is not None and not exp_inf_df.empty:
                    common_inf_cols = [c for c in exp_inf_df.columns if c in df.columns]
                    if len(df) != len(exp_inf_df) or not {"test_status", "p_value"} <= set(common_inf_cols):
                        issues.append(
                            _issue(
                                "INFERENTIAL_STATISTICS_MISMATCH",
                                tbl,
                                f"Inferential table shape/columns ({df.shape}) disagree with recomputed statistics ({exp_inf_df.shape}).",
                            )
                        )
                    else:
                        _inf_key_cands = [
                            c
                            for c in (
                                "endpoint",
                                "analysis_label",
                                "factor",
                                "group",
                                "contrast",
                                "pre_label",
                                "post_label",
                                "vehicle_arm",
                                "treatment_arm",
                            )
                            if c in common_inf_cols
                        ]
                        exp_cmp_df = exp_inf_df[common_inf_cols]
                        obs_cmp_df = df[common_inf_cols]
                        if (
                            _inf_key_cands
                            and not exp_cmp_df.duplicated(_inf_key_cands).any()
                            and not obs_cmp_df.duplicated(_inf_key_cands).any()
                        ):
                            exp_cmp_df = exp_cmp_df.sort_values(_inf_key_cands, kind="mergesort").reset_index(drop=True)
                            obs_cmp_df = obs_cmp_df.sort_values(_inf_key_cands, kind="mergesort").reset_index(drop=True)
                        eq_inf, reason_inf = _tables_values_equal(exp_cmp_df, obs_cmp_df)
                        if not eq_inf:
                            issues.append(
                                _issue(
                                    "INFERENTIAL_STATISTICS_MISMATCH",
                                    tbl,
                                    f"Inferential statistics disagree with recomputed test ({reason_inf}).",
                                )
                            )
                indep_errs = _verify_independent_math_invariants(
                    df,
                    discovered_sub_anim_tables if is_sub_animal_tbl else discovered_anim_tables,
                )
                if indep_errs:
                    issues.append(
                        _issue(
                            "INFERENTIAL_STATISTICS_MISMATCH",
                            tbl,
                            "Independent mathematical sanity check failed: " + "; ".join(indep_errs[:3]),
                        )
                    )

                # 4a-i. Paired within-group contrast completeness & numeric first-vs-last trial endpoint check!
                if is_first_last_tbl:
                    exp_c_groups = expected_sua_event_groups
                elif (
                    tbl.stem in _KNOWN_PHASE_STEMS
                    or (("phase" in stem_low_inf or "sliding" in stem_low_inf) and bool(_EPHYS_DOMAIN_METRIC_COLS & cols))
                ):
                    exp_c_groups = {g for _, g in (expected_sua_sliding_animal_groups or expected_sua_epoch_animal_groups)}
                else:
                    exp_c_groups = expected_sua_groups
                if {"group", "contrast"} <= cols and exp_c_groups:
                    raw_gf_chk = (
                        manifest_cfg.get("group_filter")
                        if "group_filter" in manifest_cfg
                        else extra.get("group_filter")
                    )
                    eff_exp_c_groups = set(exp_c_groups)
                    if raw_gf_chk is not None and str(raw_gf_chk).strip():
                        gf_s = str(raw_gf_chk).strip()
                        true_cohort_grps = {
                            str(g).strip() for g in bundle.recordings["group"].dropna().tolist() if str(g).strip()
                        }
                        if gf_s not in true_cohort_grps:
                            issues.append(
                                _issue(
                                    "INVALID_GROUP_ORDER",
                                    manifest_path,
                                    f"run_manifest.json declared unknown group_filter={gf_s!r} "
                                    f"(available cohort groups: {sorted(true_cohort_grps)}).",
                                )
                            )
                        else:
                            eff_exp_c_groups = {gf_s}
                    obs_c_groups = set(df["group"].astype(str).str.strip())
                    if bundle.experimental_design == "paired" or obs_c_groups != {"all"}:
                        miss_c_groups = sorted(eff_exp_c_groups - obs_c_groups)
                        if miss_c_groups:
                            issues.append(
                                _issue(
                                    "MISSING_PROTOCOL_ANIMAL_GROUPS",
                                    tbl,
                                    f"Paired contrast table dropped experimental group(s): {miss_c_groups}.",
                                )
                            )
                if is_first_last_tbl and "contrast" in cols and not is_sub_animal_tbl:
                    cand_trials = ordered_protocol_trials
                    if not cand_trials and traj_ref_df is not None and "analysis_label" in traj_ref_df.columns:
                        cand_trials = sort_trial_labels(traj_ref_df["analysis_label"])
                    if len(cand_trials) >= 2:
                        true_first, true_last = cand_trials[0], cand_trials[-1]
                        exp_contrast = f"{true_last}_vs_{true_first}"
                        obs_contrasts = sorted({str(c).strip() for c in df["contrast"].dropna().tolist()})
                        if obs_contrasts != [exp_contrast]:
                            issues.append(
                                _issue(
                                    "FIRST_LAST_TRIAL_ENDPOINT_MISMATCH",
                                    tbl,
                                    f"First-vs-last trial contrast used {obs_contrasts}, expected numeric endpoints "
                                    f"{exp_contrast!r} (first={true_first!r}, last={true_last!r}).",
                                )
                            )
                        elif (
                            traj_ref_df is not None
                            and {"inference_unit_id", "group", "analysis_label", "delta_rate_hz"} <= set(traj_ref_df.columns)
                            and "mean_paired_delta" in cols
                            and "group" in cols
                        ):
                            for crow in df.itertuples(index=False):
                                grp_c = str(getattr(crow, "group", "")).strip()
                                sub_tr = (
                                    traj_ref_df
                                    if grp_c == "all"
                                    else traj_ref_df.loc[traj_ref_df["group"].astype(str).str.strip() == grp_c]
                                )
                                if sub_tr.empty:
                                    issues.append(
                                        _issue(
                                            "FIRST_LAST_TRIAL_ENDPOINT_MISMATCH",
                                            tbl,
                                            f"animal_trial_trajectory has no source rows for group={grp_c!r} to verify contrast.",
                                        )
                                    )
                                    continue
                                piv = (
                                    sub_tr.assign(_v=pd.to_numeric(sub_tr["delta_rate_hz"], errors="coerce"))
                                    .pivot_table(index="inference_unit_id", columns="analysis_label", values="_v", aggfunc="mean")
                                )
                                if true_first in piv.columns and true_last in piv.columns:
                                    d_vec = (piv[true_last] - piv[true_first]).dropna().to_numpy(float)
                                    exp_md = float(np.mean(d_vec)) if d_vec.size else float("nan")
                                    rep_md = float(pd.to_numeric(pd.Series([getattr(crow, "mean_paired_delta")]), errors="coerce").iloc[0])
                                    rep_np_c = _coerce_exact_int(getattr(crow, "n_pairs")) if "n_pairs" in cols else None
                                    bad_np = "n_pairs" in cols and (rep_np_c is None or rep_np_c != int(d_vec.size))
                                    bad_md = bool(d_vec.size) and (
                                        not np.isfinite(rep_md) or not np.isclose(rep_md, exp_md, rtol=1e-4, atol=1e-4)
                                    )
                                    if bad_np or bad_md:
                                        issues.append(
                                            _issue(
                                                "FIRST_LAST_TRIAL_ENDPOINT_MISMATCH",
                                                tbl,
                                                f"Group {grp_c!r} reported mean_paired_delta={rep_md:.4f} "
                                                f"(n_pairs={getattr(crow, 'n_pairs', '?')}) disagrees with true "
                                                f"{true_last} - {true_first} delta={exp_md:.4f} (n_pairs={d_vec.size}).",
                                            )
                                        )

        # 4a-ii. Stale event/phase-evoked output when locked bundle has 0 events + causal latency/probability checks!
        _obs_ep_ev_chk = (
            {str(x).strip() for x in df["endpoint"].dropna().tolist() if str(x).strip()}
            if ("endpoint" in cols and not df.empty)
            else set()
        )
        _EVENT_ENDPOINTS_EMPTY = {
            "evoked_response_probability",
            "phase_modulation_depth_prob",
            "phase_ppc",
            "stimulus_phase_ppc",
            "delta_rate_hz",
            "adaptation_slope_hz_per_trial",
            "adaptation_slope_hz_per_min",
            "own_last_minus_first_delta_hz",
        }
        _PE_ENDPOINTS_EMPTY = {
            "evoked_response_probability",
            "phase_modulation_depth_prob",
            "phase_ppc",
            "stimulus_phase_ppc",
        }
        _EVENT_METRIC_COLS_EMPTY = {
            "n_events_with_phase",
            "evoked_response_probability",
            "phase_modulation_depth_prob",
            "phase_ppc",
            "stimulus_phase_ppc",
            "adaptation_slope_hz_per_trial",
            "adaptation_slope_hz_per_min",
            "own_last_minus_first_delta_hz",
        }
        _PE_METRIC_COLS_EMPTY = {
            "n_events_with_phase",
            "evoked_response_probability",
            "phase_modulation_depth_prob",
            "phase_ppc",
            "stimulus_phase_ppc",
        }
        if bundle.events.empty and not df.empty:
            if (
                ({"event_id"} <= cols)
                or bool(_EVENT_METRIC_COLS_EMPTY & cols)
                or ("phase_evoked" in tbl.stem.lower())
                or bool(_obs_ep_ev_chk & _EVENT_ENDPOINTS_EMPTY)
            ):
                issues.append(
                    _issue(
                        "STALE_EVENT_OUTPUT_WITH_NO_EVENTS",
                        tbl,
                        "Table reports event / phase-evoked results even though locked bundle.events has 0 events.",
                    )
                )
        elif locked_pe_is_empty and not df.empty:
            if (
                ("phase_evoked" in tbl.stem.lower())
                or bool(_PE_METRIC_COLS_EMPTY & cols)
                or bool(_obs_ep_ev_chk & _PE_ENDPOINTS_EMPTY)
            ):
                issues.append(
                    _issue(
                        "PHASE_EVOKED_RESPONSE_MISMATCH",
                        tbl,
                        f"Exported phase-evoked table {tbl.name!r} has {len(df)} row(s), but locked bundle yields 0 valid phase-evoked rows.",
                    )
                )

        if "median_first_spike_latency_ms" in cols and not df.empty:
            lat_vals = pd.to_numeric(df["median_first_spike_latency_ms"], errors="coerce").dropna().to_numpy(float)
            lo_ms = valid_evoked_win_ms[0] if valid_evoked_win_ms is not None else 0.0
            hi_ms = valid_evoked_win_ms[1] if valid_evoked_win_ms is not None else np.inf
            if lat_vals.size and (np.any(lat_vals < lo_ms - 1e-4) or np.any(lat_vals > hi_ms + 1e-4)):
                issues.append(
                    _issue(
                        "INVALID_CAUSAL_EVOKED_WINDOW",
                        tbl,
                        f"median_first_spike_latency_ms range [{float(np.min(lat_vals)):.3f}, {float(np.max(lat_vals)):.3f}] ms "
                        f"violates causal post-onset window [{lo_ms:.3f}, {hi_ms:.3f}] ms.",
                    )
                )

        if "evoked_response_probability" in cols and not df.empty:
            prob_vals = pd.to_numeric(df["evoked_response_probability"], errors="coerce").to_numpy(float)
            fin_p = prob_vals[np.isfinite(prob_vals)]
            if fin_p.size and (np.any(fin_p < -1e-9) or np.any(fin_p > 1.0 + 1e-9)):
                issues.append(
                    _issue("INVALID_PROBABILITY_VALUE", tbl, "evoked_response_probability falls outside [0, 1].")
                )
            if "n_observable_events" in cols:
                n_obs_v = pd.to_numeric(df["n_observable_events"], errors="coerce").to_numpy(float)
                if np.any((n_obs_v > 0) & ~np.isfinite(prob_vals)) or np.any((n_obs_v <= 0) & np.isfinite(prob_vals)):
                    issues.append(
                        _issue(
                            "PHASE_EVOKED_OBSERVABILITY_MISMATCH",
                            tbl,
                            "evoked_response_probability finiteness disagrees with n_observable_events > 0.",
                        )
                    )
                if "unit_key" in cols:
                    bad_quant: list[str] = []
                    for idx_q, (n_q, p_q) in enumerate(zip(n_obs_v, prob_vals)):
                        if np.isfinite(n_q) and n_q > 0 and np.isfinite(p_q):
                            k_imp = p_q * n_q
                            if abs(k_imp - round(k_imp)) > 1e-4 or round(k_imp) < 0 or round(k_imp) > int(round(n_q)):
                                bad_quant.append(
                                    f"row {idx_q}: probability={p_q:.6f} * n_observable_events={int(round(n_q))} = {k_imp:.4f} is not an integer trial count"
                                )
                                if len(bad_quant) >= 5:
                                    break
                    if bad_quant:
                        issues.append(
                            _issue(
                                "PHASE_EVOKED_RESPONSE_MISMATCH",
                                tbl,
                                "Unit evoked_response_probability is incompatible with integer response count out of n_observable_events: "
                                + "; ".join(bad_quant),
                            )
                        )

            # Reuse hoisted `locked_pe_rows` (derived once strictly from locked bundle spike trains,
            # pre-onset phases, `known_unipolar_chs`, and shared `has_sufficient_valid_duration` gate)!
            if not has_invalid_evoked_win_cfg and (
                {"unit_key", "recording_id"} <= cols or {"inference_unit_id", "analysis_label"} <= cols
            ):
                if {"unit_key", "recording_id"} <= cols:
                    use_ev_key = "event_name" in cols
                    if not use_ev_key and len({(r["recording_id"], r["unit_key"]) for r in locked_pe_rows}) != len(locked_pe_rows):
                        issues.append(
                            _issue(
                                "PHASE_EVOKED_GRID_MISMATCH",
                                tbl,
                                "Multi-event phase-evoked unit table lacks required 'event_name' column.",
                            )
                        )
                    exp_unit_map = (
                        {(r["recording_id"], r["unit_key"], r["event_name"]): r for r in locked_pe_rows}
                        if use_ev_key
                        else {(r["recording_id"], r["unit_key"]): r for r in locked_pe_rows}
                    )
                    obs_unit_keys = [
                        (
                            (str(r_pe.recording_id).strip(), str(r_pe.unit_key).strip(), str(getattr(r_pe, "event_name", "") or "").strip())
                            if use_ev_key
                            else (str(r_pe.recording_id).strip(), str(r_pe.unit_key).strip())
                        )
                        for r_pe in df.itertuples(index=False)
                    ]
                    if len(obs_unit_keys) != len(set(obs_unit_keys)):
                        issues.append(
                            _issue(
                                "PHASE_EVOKED_GRID_MISMATCH",
                                tbl,
                                "Duplicate (recording_id, unit_key, event_name) row(s) in unit phase-evoked summary.",
                            )
                        )
                    obs_unit_set = set(obs_unit_keys)
                    exp_unit_set = set(exp_unit_map.keys())
                    unexpected_u = sorted(obs_unit_set - exp_unit_set)
                    missing_u_pe = sorted(exp_unit_set - obs_unit_set)
                    if unexpected_u:
                        issues.append(
                            _issue(
                                "EVENT_ATTRIBUTION_MISMATCH",
                                tbl,
                                f"Unit phase-evoked table contains unknown (recording_id, unit_key, event_name) key(s) not in locked bundle: {unexpected_u[:5]}",
                            )
                        )
                    if missing_u_pe:
                        issues.append(
                            _issue(
                                "SILENT_UNITS_DROPPED",
                                tbl,
                                f"Unit phase-evoked table omitted {len(missing_u_pe)} expected (recording_id, unit_key, event_name) row(s): {missing_u_pe[:5]}",
                            )
                        )
                    obs_mismatch: list[str] = []
                    resp_mismatch: list[str] = []
                    scope_mismatch: list[str] = []
                    for r_pe, k_pe in zip(df.itertuples(index=False), obs_unit_keys):
                        rid_pe = str(r_pe.recording_id).strip()
                        uk_pe = str(r_pe.unit_key).strip()
                        exp_rec = exp_unit_map.get(k_pe)
                        if exp_rec is None:
                            continue
                        if (str(getattr(r_pe, "paired_lfp_channel", "")).strip() != exp_rec["paired_lfp_channel"]
                                or str(getattr(r_pe, "lfp_pairing_scope", "")).strip() != exp_rec["lfp_pairing_scope"]
                                or str(getattr(r_pe, "n_paired_lfp_channels", "")) not in {"1", "1.0"}):
                            if len(scope_mismatch) < 5:
                                scope_mismatch.append(f"{rid_pe}/{uk_pe}: expected exactly one LFP channel {exp_rec['paired_lfp_channel']}")
                        if "phase_scope" in cols:
                            rep_sc = str(getattr(r_pe, "phase_scope", "") or "").strip()
                            if rep_sc != exp_rec["phase_scope"] and len(scope_mismatch) < 5:
                                scope_mismatch.append(f"{rid_pe}/{uk_pe}: phase_scope={rep_sc!r} != locked {exp_rec['phase_scope']!r}")
                        if "n_events_with_phase" in cols:
                            rep_nep = _coerce_exact_int(getattr(r_pe, "n_events_with_phase"))
                            if rep_nep is None or rep_nep != exp_rec["n_events_with_phase"]:
                                obs_mismatch.append(
                                    f"{rid_pe}/{uk_pe}: n_events_with_phase={getattr(r_pe, 'n_events_with_phase')!r} != locked {exp_rec['n_events_with_phase']}"
                                )
                        if "n_observable_events" in cols:
                            rep_n_obs = _coerce_exact_int(getattr(r_pe, "n_observable_events"))
                            if rep_n_obs is None or rep_n_obs != exp_rec["n_observable_events"]:
                                obs_mismatch.append(
                                    f"{rid_pe}/{uk_pe}: n_observable_events={getattr(r_pe, 'n_observable_events')!r} != locked {exp_rec['n_observable_events']}"
                                )
                        rep_prob = float(pd.to_numeric(pd.Series([getattr(r_pe, "evoked_response_probability")]), errors="coerce").iloc[0])
                        exp_prob = float(exp_rec["evoked_response_probability"])
                        if np.isfinite(rep_prob) != np.isfinite(exp_prob) or (
                            np.isfinite(exp_prob) and not np.isclose(rep_prob, exp_prob, rtol=1e-4, atol=1e-5)
                        ):
                            resp_mismatch.append(
                                f"{rid_pe}/{uk_pe}: evoked_response_probability={rep_prob:.6f} != locked {exp_prob:.6f}"
                            )
                        if "median_first_spike_latency_ms" in cols:
                            rep_lat = float(pd.to_numeric(pd.Series([getattr(r_pe, "median_first_spike_latency_ms")]), errors="coerce").iloc[0])
                            exp_lat = float(exp_rec["median_first_spike_latency_ms"])
                            if np.isfinite(rep_lat) != np.isfinite(exp_lat) or (
                                np.isfinite(exp_lat) and not np.isclose(rep_lat, exp_lat, rtol=1e-4, atol=1e-3)
                            ):
                                resp_mismatch.append(
                                    f"{rid_pe}/{uk_pe}: median_first_spike_latency_ms={rep_lat} != locked {exp_lat}"
                                )
                        if "phase_modulation_depth_prob" in cols:
                            rep_md = float(pd.to_numeric(pd.Series([getattr(r_pe, "phase_modulation_depth_prob")]), errors="coerce").iloc[0])
                            exp_md = float(exp_rec["phase_modulation_depth_prob"])
                            if np.isfinite(rep_md) != np.isfinite(exp_md) or (
                                np.isfinite(exp_md) and not np.isclose(rep_md, exp_md, rtol=1e-4, atol=1e-4)
                            ):
                                resp_mismatch.append(
                                    f"{rid_pe}/{uk_pe}: phase_modulation_depth_prob={rep_md} != locked {exp_md}"
                                )
                        for ppc_col_u in ("phase_ppc", "stimulus_phase_ppc"):
                            if ppc_col_u in cols and ppc_col_u in exp_rec:
                                rep_ppu = float(pd.to_numeric(pd.Series([getattr(r_pe, ppc_col_u)]), errors="coerce").iloc[0])
                                exp_ppu = float(exp_rec[ppc_col_u])
                                if np.isfinite(rep_ppu) != np.isfinite(exp_ppu) or (
                                    np.isfinite(exp_ppu) and not np.isclose(rep_ppu, exp_ppu, rtol=1e-4, atol=1e-4)
                                ):
                                    resp_mismatch.append(
                                        f"{rid_pe}/{uk_pe}: {ppc_col_u}={rep_ppu} != locked {exp_ppu}"
                                    )
                        if len(obs_mismatch) >= 5 and len(resp_mismatch) >= 5:
                            break
                    if scope_mismatch:
                        issues.append(
                            _issue(
                                "EVENT_ATTRIBUTION_MISMATCH",
                                tbl,
                                "Phase-evoked scope labels disagree with locked events: " + "; ".join(scope_mismatch),
                            )
                        )
                    if obs_mismatch:
                        issues.append(
                            _issue(
                                "PHASE_EVOKED_OBSERVABILITY_MISMATCH",
                                tbl,
                                "Phase-evoked observable trial counts disagree with locked bundle: " + "; ".join(obs_mismatch[:5]),
                            )
                        )
                    if resp_mismatch:
                        issues.append(
                            _issue(
                                "PHASE_EVOKED_RESPONSE_MISMATCH",
                                tbl,
                                "Phase-evoked response metrics disagree with locked spike trains & response window: "
                                + "; ".join(resp_mismatch[:5]),
                            )
                        )
                elif {"inference_unit_id", "group", "analysis_label"} <= cols and not inf_present and not is_sub_animal_tbl:
                    if locked_pe_rows:
                        obs_pe_labs = {
                            str(x).strip()
                            for x in df["analysis_label"].dropna().tolist()
                            if str(x).strip()
                        }
                        ev_pe_labs = (
                            {str(x).strip() for x in recomputed_anim_pe_by_ev["analysis_label"].dropna().tolist()}
                            if (recomputed_anim_pe_by_ev is not None and not recomputed_anim_pe_by_ev.empty and "analysis_label" in recomputed_anim_pe_by_ev.columns)
                            else set()
                        )
                        sc_pe_labs = (
                            {str(x).strip() for x in recomputed_anim_pe["analysis_label"].dropna().tolist()}
                            if (recomputed_anim_pe is not None and not recomputed_anim_pe.empty and "analysis_label" in recomputed_anim_pe.columns)
                            else set()
                        )
                        if obs_pe_labs and ev_pe_labs and (obs_pe_labs <= ev_pe_labs) and not (sc_pe_labs and obs_pe_labs <= sc_pe_labs):
                            exp_anim_pe = recomputed_anim_pe_by_ev
                        elif recomputed_anim_pe is not None:
                            exp_anim_pe = recomputed_anim_pe
                        else:
                            locked_pe_df = pd.DataFrame(locked_pe_rows)
                            exp_anim_pe = SubjectInferenceEngine(
                                bundle.recordings,
                                experimental_design=bundle.experimental_design,
                            ).aggregate_to_inference_units(locked_pe_df, label_column="phase_scope")
                        exp_anim_map = {
                            (str(r.inference_unit_id).strip(), str(r.group).strip(), str(r.analysis_label).strip()): r
                            for r in exp_anim_pe.itertuples(index=False)
                        }
                    else:
                        exp_anim_map = {}
                    obs_anim_keys = [
                        (
                            str(r_ap.inference_unit_id).strip(),
                            str(r_ap.group).strip(),
                            str(r_ap.analysis_label).strip(),
                        )
                        for r_ap in df.itertuples(index=False)
                    ]
                    if len(obs_anim_keys) != len(set(obs_anim_keys)):
                        issues.append(
                            _issue(
                                "DUPLICATE_INFERENCE_ROWS",
                                tbl,
                                "Duplicate (inference_unit_id, group, analysis_label) row(s) in animal phase-evoked summary.",
                            )
                        )
                    obs_anim_set = set(obs_anim_keys)
                    exp_anim_set = set(exp_anim_map.keys())
                    unexpected_ap = sorted(obs_anim_set - exp_anim_set)
                    missing_ap = sorted(exp_anim_set - obs_anim_set)
                    if unexpected_ap:
                        issues.append(
                            _issue(
                                "EVENT_ATTRIBUTION_MISMATCH",
                                tbl,
                                f"Animal phase-evoked table contains unknown (animal_id, group, analysis_label) key(s): {unexpected_ap[:5]}",
                            )
                        )
                    if missing_ap:
                        issues.append(
                            _issue(
                                "INCOMPLETE_ANIMAL_LABEL_GRID",
                                tbl,
                                f"Animal phase-evoked table omitted {len(missing_ap)} expected (animal_id, group, analysis_label) row(s): {missing_ap[:5]}",
                            )
                        )
                    anim_resp_errs: list[str] = []
                    for r_ap, k_ap in zip(df.itertuples(index=False), obs_anim_keys):
                        exp_ap = exp_anim_map.get(k_ap)
                        if exp_ap is None:
                            continue
                        rep_ap_p = float(pd.to_numeric(pd.Series([getattr(r_ap, "evoked_response_probability")]), errors="coerce").iloc[0])
                        exp_ap_p = float(getattr(exp_ap, "evoked_response_probability"))
                        if np.isfinite(rep_ap_p) != np.isfinite(exp_ap_p) or (
                            np.isfinite(exp_ap_p) and not np.isclose(rep_ap_p, exp_ap_p, rtol=1e-4, atol=1e-5)
                        ):
                            anim_resp_errs.append(
                                f"{k_ap}: evoked_response_probability={rep_ap_p:.6f} != locked {exp_ap_p:.6f}"
                            )
                        if "median_first_spike_latency_ms" in cols and hasattr(exp_ap, "median_first_spike_latency_ms"):
                            rep_ap_l = float(pd.to_numeric(pd.Series([getattr(r_ap, "median_first_spike_latency_ms")]), errors="coerce").iloc[0])
                            exp_ap_l = float(getattr(exp_ap, "median_first_spike_latency_ms"))
                            if np.isfinite(rep_ap_l) != np.isfinite(exp_ap_l) or (
                                np.isfinite(exp_ap_l) and not np.isclose(rep_ap_l, exp_ap_l, rtol=1e-4, atol=1e-3)
                            ):
                                anim_resp_errs.append(
                                    f"{k_ap}: median_first_spike_latency_ms={rep_ap_l} != locked {exp_ap_l}"
                                )
                        if "phase_modulation_depth_prob" in cols and hasattr(exp_ap, "phase_modulation_depth_prob"):
                            rep_ap_m = float(pd.to_numeric(pd.Series([getattr(r_ap, "phase_modulation_depth_prob")]), errors="coerce").iloc[0])
                            exp_ap_m = float(getattr(exp_ap, "phase_modulation_depth_prob"))
                            if np.isfinite(rep_ap_m) != np.isfinite(exp_ap_m) or (
                                np.isfinite(exp_ap_m) and not np.isclose(rep_ap_m, exp_ap_m, rtol=1e-4, atol=1e-4)
                            ):
                                anim_resp_errs.append(
                                    f"{k_ap}: phase_modulation_depth_prob={rep_ap_m} != locked {exp_ap_m}"
                                )
                        for ppc_col_a in ("phase_ppc", "stimulus_phase_ppc"):
                            if ppc_col_a in cols and hasattr(exp_ap, ppc_col_a):
                                rep_ppa = float(pd.to_numeric(pd.Series([getattr(r_ap, ppc_col_a)]), errors="coerce").iloc[0])
                                exp_ppa = float(getattr(exp_ap, ppc_col_a))
                                if np.isfinite(rep_ppa) != np.isfinite(exp_ppa) or (
                                    np.isfinite(exp_ppa) and not np.isclose(rep_ppa, exp_ppa, rtol=1e-4, atol=1e-4)
                                ):
                                    anim_resp_errs.append(f"{k_ap}: {ppc_col_a}={rep_ppa} != locked {exp_ppa}")
                        for cnt_col in ("n_events_with_phase", "n_observable_events"):
                            if cnt_col in cols and hasattr(exp_ap, cnt_col):
                                rep_ap_c = float(pd.to_numeric(pd.Series([getattr(r_ap, cnt_col)]), errors="coerce").iloc[0])
                                exp_ap_c = float(getattr(exp_ap, cnt_col))
                                if np.isfinite(rep_ap_c) != np.isfinite(exp_ap_c) or (
                                    np.isfinite(exp_ap_c) and not np.isclose(rep_ap_c, exp_ap_c, rtol=1e-4, atol=1e-5)
                                ):
                                    anim_resp_errs.append(f"{k_ap}: {cnt_col}={rep_ap_c} != locked {exp_ap_c}")
                        if len(anim_resp_errs) >= 5:
                            break
                    if anim_resp_errs:
                        issues.append(
                            _issue(
                                "PHASE_EVOKED_RESPONSE_MISMATCH",
                                tbl,
                                "Animal-level phase-evoked metrics disagree with locked spike trains: " + "; ".join(anim_resp_errs),
                            )
                        )

        # 4a-iii. Derived-rate checks: unit/trial rows enforce direct single-entity arithmetic;
        #         animal-aggregated rows (`inference_unit_id`) recompute strictly via 2-stage
        #         `SubjectInferenceEngine.aggregate_to_inference_units` on the unit source table
        #         (because non-linear `modulation_index = (r - b)/(r + b)` does NOT commute with averaging!).
        if {"baseline_rate_hz", "response_rate_hz", "delta_rate_hz"} <= cols and not df.empty:
            if "inference_unit_id" not in cols:
                b_arr = pd.to_numeric(df["baseline_rate_hz"], errors="coerce").to_numpy(float)
                r_arr = pd.to_numeric(df["response_rate_hz"], errors="coerce").to_numpy(float)
                d_arr = pd.to_numeric(df["delta_rate_hz"], errors="coerce").to_numpy(float)
                if "included_for_paired_response" in cols:
                    inc_arr = df["included_for_paired_response"].fillna(False).astype(bool).to_numpy()
                else:
                    inc_arr = np.isfinite(b_arr) & np.isfinite(r_arr)
                both_fin = inc_arr & np.isfinite(b_arr) & np.isfinite(r_arr)
                bad_delta = False
                if np.any(both_fin):
                    if not np.all(np.isfinite(d_arr[both_fin])) or not np.allclose(
                        d_arr[both_fin], r_arr[both_fin] - b_arr[both_fin], rtol=1e-4, atol=1e-5
                    ):
                        bad_delta = True
                if np.any((~both_fin) & np.isfinite(d_arr)):
                    bad_delta = True
                if bad_delta:
                    issues.append(
                        _issue(
                            "RATE_ARITHMETIC_MISMATCH",
                            tbl,
                            "delta_rate_hz disagrees with response_rate_hz - baseline_rate_hz (or has finite value on excluded/unobserved row).",
                        )
                    )
                if "modulation_index" in cols and np.any(both_fin):
                    mi_arr = pd.to_numeric(df["modulation_index"], errors="coerce").to_numpy(float)
                    denom = r_arr[both_fin] + b_arr[both_fin]
                    exp_mi = np.where(denom > 0.0, (r_arr[both_fin] - b_arr[both_fin]) / np.where(denom > 0.0, denom, 1.0), 0.0)
                    if not np.all(np.isfinite(mi_arr[both_fin])) or not np.allclose(mi_arr[both_fin], exp_mi, rtol=1e-4, atol=1e-5):
                        issues.append(
                            _issue(
                                "RATE_ARITHMETIC_MISMATCH",
                                tbl,
                                "modulation_index disagrees with (response_rate_hz - baseline_rate_hz) / (response_rate_hz + baseline_rate_hz).",
                            )
                        )
            elif not is_sub_animal_tbl:
                if "modulation_index" in cols:
                    mi_anim = pd.to_numeric(df["modulation_index"], errors="coerce").dropna().to_numpy(float)
                    if mi_anim.size and (np.any(mi_anim < -1.0 - 1e-6) or np.any(mi_anim > 1.0 + 1e-6)):
                        issues.append(
                            _issue("RATE_ARITHMETIC_MISMATCH", tbl, "Animal modulation_index falls outside [-1, 1].")
                        )
                exp_anim_ev: pd.DataFrame | None = None
                if (
                    unit_trials_ref_df is not None
                    and not unit_trials_ref_df.empty
                    and {"recording_id", "trial_label"} <= set(unit_trials_ref_df.columns)
                ):
                    try:
                        exp_anim_ev = SubjectInferenceEngine(
                            bundle.recordings,
                            experimental_design=bundle.experimental_design,
                        ).aggregate_to_inference_units(unit_trials_ref_df, label_column="trial_label")
                    except Exception:
                        exp_anim_ev = None
                elif (
                    unit_ev_sum_ref_df is not None
                    and not unit_ev_sum_ref_df.empty
                    and {"recording_id", "event_name"} <= set(unit_ev_sum_ref_df.columns)
                ):
                    try:
                        exp_anim_ev = SubjectInferenceEngine(
                            bundle.recordings,
                            experimental_design=bundle.experimental_design,
                        ).aggregate_to_inference_units(unit_ev_sum_ref_df, label_column="event_name")
                    except Exception:
                        exp_anim_ev = None
                if exp_anim_ev is not None and {"inference_unit_id", "group", "analysis_label"} <= cols:
                    exp_ev_map = {
                        (str(r.inference_unit_id).strip(), str(r.group).strip(), str(r.analysis_label).strip()): r
                        for r in exp_anim_ev.itertuples(index=False)
                    }
                    agg_errs: list[str] = []
                    check_ev_cols = [
                        c
                        for c in ("baseline_rate_hz", "response_rate_hz", "delta_rate_hz", "modulation_index")
                        if c in cols and c in exp_anim_ev.columns
                    ]
                    for r_ae in df.itertuples(index=False):
                        k_ae = (
                            str(r_ae.inference_unit_id).strip(),
                            str(r_ae.group).strip(),
                            str(r_ae.analysis_label).strip(),
                        )
                        exp_row_ae = exp_ev_map.get(k_ae)
                        if exp_row_ae is None:
                            continue
                        for c_chk in check_ev_cols:
                            rep_v = float(pd.to_numeric(pd.Series([getattr(r_ae, c_chk)]), errors="coerce").iloc[0])
                            exp_v = float(pd.to_numeric(pd.Series([getattr(exp_row_ae, c_chk)]), errors="coerce").iloc[0])
                            if np.isfinite(rep_v) != np.isfinite(exp_v) or (
                                np.isfinite(exp_v) and not np.isclose(rep_v, exp_v, rtol=1e-4, atol=1e-5)
                            ):
                                agg_errs.append(f"{k_ae}.{c_chk}={rep_v:.6f} != aggregated unit value {exp_v:.6f}")
                                if len(agg_errs) >= 5:
                                    break
                        if len(agg_errs) >= 5:
                            break
                    if agg_errs:
                        issues.append(
                            _issue(
                                "RATE_ARITHMETIC_MISMATCH",
                                tbl,
                                "Animal-level event metrics disagree with 2-stage aggregation of unit results: "
                                + "; ".join(agg_errs),
                            )
                        )
                else:
                    b_arr = pd.to_numeric(df["baseline_rate_hz"], errors="coerce").to_numpy(float)
                    r_arr = pd.to_numeric(df["response_rate_hz"], errors="coerce").to_numpy(float)
                    d_arr = pd.to_numeric(df["delta_rate_hz"], errors="coerce").to_numpy(float)
                    both_fin = np.isfinite(b_arr) & np.isfinite(r_arr)
                    if (
                        np.any(both_fin)
                        and (not np.all(np.isfinite(d_arr[both_fin])) or not np.allclose(d_arr[both_fin], r_arr[both_fin] - b_arr[both_fin], rtol=1e-4, atol=1e-5))
                    ) or np.any((~both_fin) & np.isfinite(d_arr)):
                        issues.append(
                            _issue("RATE_ARITHMETIC_MISMATCH", tbl, "Animal delta_rate_hz disagrees with response_rate_hz - baseline_rate_hz.")
                        )

        if {"baseline_mean_rate_hz", "steady_state_rate_hz", "steady_state_delta_hz"} <= cols and not df.empty:
            if len(bundle_phases_set) < 2:
                issues.append(
                    _issue(
                        "INVALID_SELF_CONTRAST",
                        tbl,
                        f"Kinetics table {tbl.name!r} requires at least two distinct phases (baseline vs treatment), "
                        f"but locked bundle.epochs contains only {sorted(bundle_phases_set)}.",
                    )
                )
            for sc_col in ("kinetics_scope", "analysis_label"):
                if sc_col in cols:
                    bad_sc = []
                    for sc_v in df[sc_col].dropna().astype(str).str.strip().tolist():
                        for sep_sc in ("_vs_", "_to_"):
                            if sep_sc in sc_v:
                                p_lhs, p_rhs = sc_v.split(sep_sc, 1)
                                if p_lhs.strip() and p_lhs.strip() == p_rhs.strip():
                                    bad_sc.append(sc_v)
                    if bad_sc:
                        issues.append(
                            _issue(
                                "INVALID_SELF_CONTRAST",
                                tbl,
                                f"Kinetics table {tbl.name!r} compares a phase against itself in {sc_col!r}: {sorted(set(bad_sc))}.",
                            )
                        )
            if "inference_unit_id" not in cols:
                bm = pd.to_numeric(df["baseline_mean_rate_hz"], errors="coerce").to_numpy(float)
                ss = pd.to_numeric(df["steady_state_rate_hz"], errors="coerce").to_numpy(float)
                sd = pd.to_numeric(df["steady_state_delta_hz"], errors="coerce").to_numpy(float)
                fin_k = np.isfinite(bm) & np.isfinite(ss)
                if (np.any(fin_k) and (not np.all(np.isfinite(sd[fin_k])) or not np.allclose(sd[fin_k], ss[fin_k] - bm[fin_k], rtol=1e-4, atol=1e-5))) or np.any((~fin_k) & np.isfinite(sd)):
                    issues.append(
                        _issue("RATE_ARITHMETIC_MISMATCH", tbl, "steady_state_delta_hz disagrees with steady_state_rate_hz - baseline_mean_rate_hz.")
                    )
            elif (
                not is_sub_animal_tbl
                and unit_kin_ref_df is not None
                and not unit_kin_ref_df.empty
                and {"recording_id", "kinetics_scope"} <= set(unit_kin_ref_df.columns)
                and {"inference_unit_id", "group", "analysis_label"} <= cols
            ):
                try:
                    exp_anim_kin = SubjectInferenceEngine(
                        bundle.recordings,
                        experimental_design=bundle.experimental_design,
                    ).aggregate_to_inference_units(unit_kin_ref_df, label_column="kinetics_scope")
                except Exception as exc:
                    issues.append(
                        _issue("RATE_ARITHMETIC_MISMATCH", tbl, f"Unit kinetics table failed animal-level aggregation: {exc}")
                    )
                    exp_anim_kin = pd.DataFrame()
                exp_kin_map = (
                    {
                        (str(r.inference_unit_id).strip(), str(r.group).strip(), str(r.analysis_label).strip()): r
                        for r in exp_anim_kin.itertuples(index=False)
                    }
                    if not exp_anim_kin.empty
                    else {}
                )
                kin_errs: list[str] = []
                for r_ak in df.itertuples(index=False):
                    k_ak = (
                        str(r_ak.inference_unit_id).strip(),
                        str(r_ak.group).strip(),
                        str(r_ak.analysis_label).strip(),
                    )
                    exp_rk = exp_kin_map.get(k_ak)
                    if exp_rk is None:
                        continue
                    for ck in ("baseline_mean_rate_hz", "steady_state_rate_hz", "steady_state_delta_hz", "t50_onset_s", "t50_peak_onset_s", "plateau_iqr_hz", "peak_delta_hz", "t_peak_s"):
                        if ck in cols and hasattr(exp_rk, ck):
                            rv_k = float(pd.to_numeric(pd.Series([getattr(r_ak, ck)]), errors="coerce").iloc[0])
                            ev_k = float(pd.to_numeric(pd.Series([getattr(exp_rk, ck)]), errors="coerce").iloc[0])
                            if np.isfinite(rv_k) != np.isfinite(ev_k) or (
                                np.isfinite(ev_k) and not np.isclose(rv_k, ev_k, rtol=1e-4, atol=1e-5)
                            ):
                                kin_errs.append(f"{k_ak}.{ck}={rv_k:.6f} != aggregated unit value {ev_k:.6f}")
                                break
                    if len(kin_errs) >= 5:
                        break
                if kin_errs:
                    issues.append(
                        _issue("RATE_ARITHMETIC_MISMATCH", tbl, "Animal kinetics disagree with 2-stage aggregation of unit kinetics: " + "; ".join(kin_errs))
                    )

        # 4b. Region mapping fidelity per (recording_id, stream_domain, channel_id) — ALWAYS enforced
        # even when bundle.regions is empty (every unmapped channel must remain 'unmapped', never fabricated e.g. 'CA1'!).
        if {"recording_id", "channel_id", "region"} <= cols and not df.empty:
            mismatches = []
            is_wbc_reg_tbl = bool({"unit_key", "unit_id", "mua_key"} & cols)
            has_st_col_reg = "stream_id" in cols
            st_vals_reg = (
                df["stream_id"].astype(object).where(df["stream_id"].notna(), "").astype(str).str.strip().str.upper().tolist()
                if has_st_col_reg
                else [""] * len(df)
            )
            for r_id, c_id, reg_obs, st_r_v in zip(
                df["recording_id"].astype(str).str.strip(),
                df["channel_id"].astype(str).str.strip(),
                df["region"].astype(str).str.strip(),
                st_vals_reg,
            ):
                if "|" in c_id:
                    continue  # pair key
                use_wbc_reg = (st_r_v in {"WBC", "SPIKE"}) or (st_r_v != "LFP" and is_wbc_reg_tbl)
                if use_wbc_reg:
                    exp_reg = wbc_strict_reg[0].get((r_id, c_id), wbc_strict_reg[1].get(c_id, "unmapped"))
                    src_dom_4b = str(bundle.lfp_source_domain(r_id)).strip().upper() if hasattr(bundle, "lfp_source_domain") else "WBC"
                    if exp_reg == "unmapped" and src_dom_4b == "WBC":
                        exp_reg = _resolve_locked_lfp_region(r_id, c_id)
                else:
                    exp_reg = _resolve_locked_lfp_region(r_id, c_id)
                if reg_obs != exp_reg:
                    mismatches.append(f"({r_id},{c_id}): got {reg_obs!r}, expected {exp_reg!r}")
                    if len(mismatches) >= 5:
                        break
            if mismatches:
                issues.append(
                    _issue(
                        "REGION_MAPPING_MISMATCH",
                        tbl,
                        "Region labels disagree with locked bundle.regions: " + "; ".join(mismatches),
                    )
                )

        if (
            {"recording_id", "channel_i", "channel_j"} <= cols
            and bool({"region_i", "region_j", "region_pair", "pair_scope"} & cols)
            and not df.empty
        ):
            pair_reg_errs: list[str] = []
            for r_pr in df.itertuples(index=False):
                rid_p = str(r_pr.recording_id).strip()
                ci_p = str(r_pr.channel_i).strip()
                cj_p = str(r_pr.channel_j).strip()
                exp_ri = _resolve_locked_lfp_region(rid_p, ci_p)
                exp_rj = _resolve_locked_lfp_region(rid_p, cj_p)
                exp_rp = "|".join(sorted((exp_ri, exp_rj)))
                exp_ps = (
                    "unmapped"
                    if (exp_ri == "unmapped" or exp_rj == "unmapped")
                    else ("within_region" if exp_ri == exp_rj else "between_region")
                )
                for col_p, exp_v in (
                    ("region_i", exp_ri),
                    ("region_j", exp_rj),
                    ("region_pair", exp_rp),
                    ("pair_scope", exp_ps),
                ):
                    if col_p in cols:
                        obs_v = str(getattr(r_pr, col_p, "") or "").strip()
                        if obs_v != exp_v:
                            pair_reg_errs.append(f"({rid_p},{ci_p},{cj_p}).{col_p}={obs_v!r} != {exp_v!r}")
                            break
                if len(pair_reg_errs) >= 5:
                    break
            if pair_reg_errs:
                issues.append(
                    _issue(
                        "REGION_MAPPING_MISMATCH",
                        tbl,
                        "Pairwise region metadata disagrees with locked bundle.regions: " + "; ".join(pair_reg_errs),
                    )
                )

        # 4c. Animal-level summary checks (enforcing non-empty expected tables & complete animal_id x group x label grids!)
        if {"inference_unit_id", "analysis_label"} <= cols and not is_sub_animal_tbl and not inf_present:
            stem_low = tbl.stem.lower()
            has_ephys_cols = bool(_EPHYS_DOMAIN_METRIC_COLS & cols)
            is_event_scoped_animal_tbl = has_ephys_cols and (
                "trial" in stem_low
                or "adaptation" in stem_low
                or "event" in stem_low
                or (
                    is_repeated_trial_context
                    and "lfp" not in stem_low
                    and "phase" not in stem_low
                    and "sliding" not in stem_low
                )
            )
            def _ag_from_recomp(recomp_df: pd.DataFrame | None, fallback_ag: set[tuple[str, str]]) -> set[tuple[str, str]]:
                if (
                    recomp_df is not None
                    and not recomp_df.empty
                    and {"inference_unit_id", "group"} <= set(recomp_df.columns)
                ):
                    return set(
                        zip(
                            recomp_df["inference_unit_id"].astype(str).str.strip(),
                            recomp_df["group"].astype(str).str.strip(),
                        )
                    )
                return fallback_ag

            obs_labels_pre = set(df["analysis_label"].astype(str).str.strip()) if not df.empty else set()
            has_reg_sep_lbl = any("__" in l for l in obs_labels_pre)
            if "phase_evoked" in stem_low and has_ephys_cols:
                target_ag = expected_pe_animal_groups
            elif ("spike_field_ppc" in stem_low or "spike_field_ppc" in cols) and has_ephys_cols:
                target_ag = _ag_from_recomp(recomputed_anim_ppc, expected_ppc_animal_groups)
            elif is_event_scoped_animal_tbl:
                target_ag = expected_sua_event_animal_groups
            elif "coupling" in stem_low and has_ephys_cols:
                ref_cpl_ag = recomputed_anim_lfp_cpl if has_reg_sep_lbl else (recomputed_anim_lfp_cpl_band if recomputed_anim_lfp_cpl_band is not None else recomputed_anim_lfp_cpl)
                target_ag = _ag_from_recomp(ref_cpl_ag, expected_cpl_animal_groups)
            elif "aperiodic" in stem_low and has_ephys_cols:
                is_reg_ap_tbl = ("region" in stem_low or has_reg_sep_lbl) and recomputed_anim_ap_region is not None
                ref_ap_ag = recomputed_anim_ap_region if is_reg_ap_tbl else recomputed_anim_ap
                target_ag = _ag_from_recomp(ref_ap_ag, expected_ap_animal_groups)
            elif "epoch" in stem_low and "lfp" in stem_low and has_ephys_cols:
                target_ag = _ag_from_recomp(recomputed_anim_epoch_lfp_bp, expected_lfp_bp_animal_groups)
            elif "lfp" in stem_low and has_ephys_cols:
                ref_bp_ag = recomputed_anim_lfp_bp if has_reg_sep_lbl else (recomputed_anim_lfp_bp_band if recomputed_anim_lfp_bp_band is not None else recomputed_anim_lfp_bp)
                target_ag = _ag_from_recomp(ref_bp_ag, expected_lfp_bp_animal_groups)
            elif ("sliding" in stem_low or "kinetics" in stem_low) and has_ephys_cols:
                target_ag = expected_sua_sliding_animal_groups
            elif tbl.stem in _KNOWN_PHASE_STEMS or ("phase" in stem_low and has_ephys_cols):
                target_ag = expected_sua_sliding_animal_groups or expected_sua_epoch_animal_groups
            elif not has_ephys_cols and not expected_sua_animal_groups:
                target_ag = expected_all_animal_groups
            else:
                target_ag = expected_sua_animal_groups if has_ephys_cols else expected_all_animal_groups

            if "group" not in cols:
                issues.append(_issue("MISSING_GROUP_COLUMN", tbl, "Animal-level summary table lacks required 'group' column."))
            key_cols = ["inference_unit_id", "analysis_label"] + ([c for c in ("group",) if c in cols])
            if not df.empty:
                norm_key_df = pd.DataFrame(
                    {c: df[c].fillna("").astype(str).str.strip() for c in key_cols},
                    index=df.index,
                )
                if norm_key_df.duplicated().any():
                    issues.append(_issue("DUPLICATE_INFERENCE_ROWS", tbl, f"Duplicate rows for biological replicate key {key_cols}."))
            obs_animals = set(df["inference_unit_id"].astype(str).str.strip()) if not df.empty else set()
            obs_labels = set(df["analysis_label"].astype(str).str.strip()) if not df.empty else set()

            is_trial_tbl = bool(
                expected_animal_group_trial_triples is not None
                and (
                    "trial" in stem_low
                    or (obs_labels and all(re.match(r"^trial_\d+$", l) for l in obs_labels))
                )
            )
            is_epoch_tbl = bool(
                not is_trial_tbl
                and expected_animal_group_epoch_triples is not None
                and (
                    "phase_summary" in stem_low
                    or (expected_labels and obs_labels and obs_labels <= expected_labels)
                )
            )

            is_sliding_tc_tbl = bool(
                "sliding_timecourse" in stem_low
                and unit_sliding_ref_df is not None
                and not unit_sliding_ref_df.empty
                and {"recording_id", "bin_label"} <= set(unit_sliding_ref_df.columns)
            )
            is_pheno_react_tbl = bool(
                "phenotype" in stem_low
                and "cluster_fraction" not in cols
                and unit_pheno_ref_df is not None
                and not unit_pheno_ref_df.empty
                and {"recording_id", "waveform_cluster"} <= set(unit_pheno_ref_df.columns)
            )

            if is_publication and stem_low == "animal_effects":
                exp_triples = {(*rec_to_animal_group[rid], name) for rid,_,name in expected_publication_cells}
                exp_ag_for_tbl = {(a,g) for a,g,_ in exp_triples}
                exp_labels_for_tbl = {l for _,_,l in exp_triples}
            elif is_trial_tbl and expected_animal_group_trial_triples is not None:
                exp_triples = expected_animal_group_trial_triples
                exp_ag_for_tbl = {(a, g) for a, g, _ in exp_triples}
                exp_labels_for_tbl = {l for _, _, l in exp_triples}
            elif is_epoch_tbl and expected_animal_group_epoch_triples is not None:
                exp_triples = expected_animal_group_epoch_triples
                exp_ag_for_tbl = {(a, g) for a, g, _ in exp_triples}
                exp_labels_for_tbl = {l for _, _, l in exp_triples}
            elif is_sliding_tc_tbl:
                exp_triples = {
                    (rec_to_animal[rid_s], rec_to_group[rid_s], str(bl_s).strip())
                    for rid_s, bl_s in zip(
                        unit_sliding_ref_df["recording_id"].astype(str).str.strip(),
                        unit_sliding_ref_df["bin_label"].fillna("").astype(str).str.strip(),
                    )
                    if rid_s in rec_to_animal_group and bl_s
                }
                exp_ag_for_tbl = {(a, g) for a, g, _ in exp_triples}
                exp_labels_for_tbl = {l for _, _, l in exp_triples}
            elif is_pheno_react_tbl:
                _sent_cl = {"", "waveform_invalid", "waveform_ambiguous"}
                _need_ev_pheno = bool(
                    ("evoked" in stem_low or "reactivity" in stem_low or "delta_rate_hz" in cols)
                    and expected_sua_event_recordings
                )
                exp_triples = {
                    (rec_to_animal[rid_p], rec_to_group[rid_p], cl_p)
                    for rid_p, cl_p in zip(
                        unit_pheno_ref_df["recording_id"].astype(str).str.strip(),
                        unit_pheno_ref_df["waveform_cluster"].fillna("").astype(str).str.strip(),
                    )
                    if rid_p in rec_to_animal_group
                    and cl_p not in _sent_cl
                    and (not _need_ev_pheno or rid_p in expected_sua_event_recordings)
                }
                exp_ag_for_tbl = {(a, g) for a, g, _ in exp_triples}
                exp_labels_for_tbl = {l for _, _, l in exp_triples}
            else:
                exp_ag_for_tbl = target_ag
                exp_labels_for_tbl = expected_labels or set()
                exp_triples = (
                    {(a, g, l) for (a, g) in target_ag for l in exp_labels_for_tbl}
                    if (expected_labels and (not obs_labels or obs_labels <= expected_labels) and len(expected_labels) >= 2 and target_ag and "sliding_timecourse" not in stem_low and "slopes" not in stem_low and "kinetics" not in stem_low)
                    else set()
                )

            if df.empty and (exp_ag_for_tbl or exp_triples):
                issues.append(
                    _issue(
                        "EMPTY_REQUIRED_OUTPUT_TABLE",
                        tbl,
                        f"Animal-level table {tbl.name!r} has 0 rows even though locked protocol expects {len(exp_ag_for_tbl)} (animal_id, group) replicate(s).",
                    )
                )

            exp_animals_for_tbl = {a for a, _ in exp_ag_for_tbl}
            missing_animals = sorted(exp_animals_for_tbl - obs_animals)
            if missing_animals:
                issues.append(_issue("MISSING_PROTOCOL_ANIMALS", tbl, f"Dropped biological replicate(s): {missing_animals}"))

            if "group" in cols and not df.empty:
                obs_ag_all = set(zip(df["inference_unit_id"].astype(str).str.strip(), df["group"].astype(str).str.strip()))
                unexpected_ag = sorted(obs_ag_all - expected_all_animal_groups)
                if unexpected_ag:
                    issues.append(
                        _issue(
                            "UNEXPECTED_ANIMAL_GROUP_ASSIGNMENT",
                            tbl,
                            f"Animal summary table contains (animal_id, group) pair(s) absent from locked "
                            f"bundle.recordings: {unexpected_ag[:6]}.",
                        )
                    )
                if bundle.experimental_design == "independent":
                    g_per_a_chk = df.groupby(df["inference_unit_id"].astype(str).str.strip())["group"].nunique()
                    overlap_a_chk = sorted(g_per_a_chk[g_per_a_chk > 1].index.tolist())
                    if overlap_a_chk:
                        issues.append(
                            _issue(
                                "INDEPENDENT_DESIGN_ANIMAL_OVERLAP",
                                tbl,
                                f"Independent design violation: animal(s) {overlap_a_chk[:6]} appear in multiple groups.",
                            )
                        )

            if "group" in cols and exp_ag_for_tbl:
                obs_ag = (
                    set(zip(df["inference_unit_id"].astype(str).str.strip(), df["group"].astype(str).str.strip()))
                    if not df.empty
                    else set()
                )
                missing_ag = sorted(exp_ag_for_tbl - obs_ag)
                if missing_ag:
                    issues.append(
                        _issue(
                            "MISSING_PROTOCOL_ANIMAL_GROUPS",
                            tbl,
                            f"Missing {len(missing_ag)} expected (animal_id, group) replicate-condition pair(s) "
                            f"(e.g. {missing_ag[:6]}).",
                        )
                    )

            if exp_labels_for_tbl and obs_labels <= exp_labels_for_tbl and obs_labels != exp_labels_for_tbl:
                issues.append(_issue("MISSING_ANALYSIS_LABELS", tbl, f"Missing expected label(s): {sorted(exp_labels_for_tbl - obs_labels)}"))

            is_bundle_backed_hetero_grid = bool(
                (bool(_bp_metric_cols & cols) and recomputed_anim_lfp_bp is not None)
                or (bool(_cpl_metric_cols & cols) and recomputed_anim_lfp_cpl is not None)
                or (("spike_field_ppc" in cols) and recomputed_anim_ppc is not None)
                or (("evoked_response_probability" in cols) and bool(expected_pe_animal_groups))
                or bool(_ap_metric_cols & cols)
                or ("sliding_timecourse" in stem_low)
                or is_pheno_react_tbl
            )
            if exp_triples and "group" in cols:
                obs_triples = (
                    set(
                        zip(
                            df["inference_unit_id"].astype(str).str.strip(),
                            df["group"].astype(str).str.strip(),
                            df["analysis_label"].astype(str).str.strip(),
                        )
                    )
                    if not df.empty
                    else set()
                )
                missing_triples = sorted(exp_triples - obs_triples)
                if missing_triples:
                    issues.append(
                        _issue(
                            "INCOMPLETE_ANIMAL_LABEL_GRID",
                            tbl,
                            f"Missing {len(missing_triples)} expected (animal_id, group, label) cell(s) (e.g. {missing_triples[:6]}).",
                        )
                    )
            elif (
                not df.empty
                and "group" in cols
                and (len(obs_labels) >= 2 or "cluster_fraction" in cols)
                and not is_bundle_backed_hetero_grid
            ):
                # Universal multi-label / composition grid completeness even when expected_analysis_labels is omitted!
                obs_ag_pairs = sorted(
                    set(zip(df["inference_unit_id"].astype(str).str.strip(), df["group"].astype(str).str.strip()))
                )
                obs_triples_u = set(
                    zip(
                        df["inference_unit_id"].astype(str).str.strip(),
                        df["group"].astype(str).str.strip(),
                        df["analysis_label"].astype(str).str.strip(),
                    )
                )
                exp_univ_triples = {(a_u, g_u, l_u) for a_u, g_u in obs_ag_pairs for l_u in obs_labels}
                miss_univ = sorted(exp_univ_triples - obs_triples_u)
                if miss_univ:
                    issues.append(
                        _issue(
                            "INCOMPLETE_ANIMAL_LABEL_GRID",
                            tbl,
                            f"Multi-label animal summary table omitted {len(miss_univ)} (animal_id, group, label) cell(s) "
                            f"(e.g. {miss_univ[:6]}); preserve complete grids (including 0% / NaN cells).",
                        )
                    )

        # 4c-ii. Per-animal aperiodic 1/f fit-range & value fidelity strictly against locked bundle.lfp_aperiodic
        # Applies to ANY aperiodic metric column (exponent, standalone offset, or r_squared)!
        if (
            recomputed_anim_ap is not None
            and bool(_ap_metric_cols & cols)
            and {"inference_unit_id", "group", "analysis_label"} <= cols
            and not inf_present
            and not is_sub_animal_tbl
            and not df.empty
        ):
            use_reg_ap = (
                recomputed_anim_ap_region is not None
                and (
                    tbl.stem == "animal_lfp_aperiodic_by_region"
                    or any("__" in str(x) for x in df["analysis_label"].dropna().tolist())
                )
            )
            ref_anim_ap = recomputed_anim_ap_region if use_reg_ap else recomputed_anim_ap
            exp_ap_map = {
                (str(r.inference_unit_id).strip(), str(r.group).strip(), str(r.analysis_label).strip()): r
                for r in ref_anim_ap.itertuples(index=False)
            }
            obs_ap_keys = [
                (str(r.inference_unit_id).strip(), str(r.group).strip(), str(r.analysis_label).strip())
                for r in df.itertuples(index=False)
            ]
            ap_errs: list[str] = []
            miss_ap_k = sorted(set(exp_ap_map) - set(obs_ap_keys))
            extra_ap_k = sorted(set(obs_ap_keys) - set(exp_ap_map))
            if miss_ap_k:
                ap_errs.append(f"missing expected (animal, group, fit_range) row(s): {miss_ap_k[:5]}")
            if extra_ap_k:
                ap_errs.append(f"mismatched/forged (animal, group, fit_range) row(s): {extra_ap_k[:5]}")
            for r_ap_v, k_ap_v in zip(df.itertuples(index=False), obs_ap_keys):
                exp_r_ap = exp_ap_map.get(k_ap_v)
                if exp_r_ap is None:
                    continue
                for c_ap in ("aperiodic_exponent", "aperiodic_offset", "r_squared", "fit_lo_hz", "fit_hi_hz"):
                    if c_ap not in cols or not hasattr(exp_r_ap, c_ap):
                        continue
                    rv_ap = float(pd.to_numeric(pd.Series([getattr(r_ap_v, c_ap)]), errors="coerce").iloc[0])
                    ev_ap = float(pd.to_numeric(pd.Series([getattr(exp_r_ap, c_ap)]), errors="coerce").iloc[0])
                    if np.isfinite(rv_ap) != np.isfinite(ev_ap) or (
                        np.isfinite(ev_ap) and not np.isclose(rv_ap, ev_ap, rtol=1e-4, atol=1e-5)
                    ):
                        ap_errs.append(f"{k_ap_v}.{c_ap}={rv_ap:.6g} != locked {ev_ap:.6g}")
                if len(ap_errs) >= 5:
                    break
            if ap_errs:
                issues.append(
                    _issue(
                        "APERIODIC_FIT_RANGE_MISMATCH",
                        tbl,
                        "Animal aperiodic 1/f table disagrees with per-animal locked fit ranges/values: "
                        + "; ".join(ap_errs[:5]),
                    )
                )

        # 4c-iii. Per-animal LFP band power label & value fidelity strictly against locked bundle.lfp_band_power
        if (
            recomputed_anim_lfp_bp is not None
            and bool(_bp_metric_cols & cols)
            and {"inference_unit_id", "group", "analysis_label"} <= cols
            and not inf_present
            and not is_sub_animal_tbl
            and not df.empty
        ):
            obs_bp_labs = {str(x).strip() for x in df["analysis_label"].dropna().tolist() if str(x).strip()}
            ref_bp_df = recomputed_anim_lfp_bp
            if (
                recomputed_anim_epoch_lfp_bp is not None
                and not recomputed_anim_epoch_lfp_bp.empty
                and (
                    "epoch" in tbl.stem.lower()
                    or (
                        obs_bp_labs
                        and obs_bp_labs <= {str(x).strip() for x in recomputed_anim_epoch_lfp_bp["analysis_label"].dropna().tolist()}
                    )
                )
            ):
                ref_bp_df = recomputed_anim_epoch_lfp_bp
            elif (
                recomputed_anim_lfp_bp_band is not None
                and not recomputed_anim_lfp_bp_band.empty
                and obs_bp_labs
                and obs_bp_labs <= {str(x).strip() for x in recomputed_anim_lfp_bp_band["analysis_label"].dropna().tolist()}
            ):
                ref_bp_df = recomputed_anim_lfp_bp_band
            elif (
                recomputed_anim_lfp_bp_with_unmapped is not None
                and not recomputed_anim_lfp_bp_with_unmapped.empty
                and any(lab.startswith("unmapped__") for lab in obs_bp_labs)
            ):
                ref_bp_df = recomputed_anim_lfp_bp_with_unmapped
            exp_bp_map = {
                (str(r.inference_unit_id).strip(), str(r.group).strip(), str(r.analysis_label).strip()): r
                for r in ref_bp_df.itertuples(index=False)
            }
            obs_bp_keys = [
                (str(r.inference_unit_id).strip(), str(r.group).strip(), str(r.analysis_label).strip())
                for r in df.itertuples(index=False)
            ]
            bp_errs: list[str] = []
            miss_bp_k = sorted(set(exp_bp_map) - set(obs_bp_keys))
            extra_bp_k = sorted(set(obs_bp_keys) - set(exp_bp_map))
            if miss_bp_k:
                bp_errs.append(f"missing expected (animal, group, band) row(s): {miss_bp_k[:5]}")
            if extra_bp_k:
                bp_errs.append(f"unexpected/mismatched (animal, group, band) row(s): {extra_bp_k[:5]}")
            for r_bp_v, k_bp_v in zip(df.itertuples(index=False), obs_bp_keys):
                exp_r_bp = exp_bp_map.get(k_bp_v)
                if exp_r_bp is None:
                    continue
                for c_bp in ("band_power_fraction", "covered_band_power_fraction", "band_power", "total_power_1_100", "band_lo_hz", "band_hi_hz", "lo_hz", "hi_hz", "nyquist_hz", "spectrum_max_hz"):
                    if c_bp not in cols or not hasattr(exp_r_bp, c_bp):
                        continue
                    rv_bp = float(pd.to_numeric(pd.Series([getattr(r_bp_v, c_bp)]), errors="coerce").iloc[0])
                    ev_bp = float(pd.to_numeric(pd.Series([getattr(exp_r_bp, c_bp)]), errors="coerce").iloc[0])
                    if np.isfinite(rv_bp) != np.isfinite(ev_bp) or (
                        np.isfinite(ev_bp) and not np.isclose(rv_bp, ev_bp, rtol=1e-4, atol=1e-5)
                    ):
                        bp_errs.append(f"{k_bp_v}.{c_bp}={rv_bp:.6g} != locked {ev_bp:.6g}")
                        break
                if len(bp_errs) >= 5:
                    break
            if bp_errs:
                issues.append(
                    _issue(
                        "LFP_BAND_POWER_MISMATCH",
                        tbl,
                        "Animal LFP band-power table disagrees with locked per-channel bundle.lfp_band_power aggregation: "
                        + "; ".join(bp_errs[:5]),
                    )
                )

        # 4c-iv. Per-animal LFP coupling label & value fidelity strictly against locked bundle.lfp_coupling
        obs_endpoints_tbl = (
            {str(x).strip() for x in df["endpoint"].dropna().tolist() if str(x).strip()}
            if ("endpoint" in cols and not df.empty)
            else set()
        )
        if (
            locked_cpl_is_empty
            and not df.empty
            and (
                bool(_cpl_metric_cols & cols)
                or bool(_cpl_metric_cols & obs_endpoints_tbl)
                or "coupling" in tbl.stem.lower()
            )
        ):
            issues.append(
                _issue(
                    "LFP_COUPLING_MISMATCH",
                    tbl,
                    f"Exported LFP coupling table {tbl.name!r} has {len(df)} row(s), but locked bundle contains 0 "
                    "matching channel-pair coupling rows (possible foreign/unfiltered data).",
                )
            )
        if (
            locked_bp_is_empty
            and not df.empty
            and (bool(_bp_metric_cols & cols) or bool(_bp_metric_cols & obs_endpoints_tbl))
        ):
            issues.append(
                _issue(
                    "LFP_BAND_POWER_MISMATCH",
                    tbl,
                    f"Exported LFP band-power table {tbl.name!r} has {len(df)} row(s), but locked bundle contains 0 "
                    "matching band-power rows.",
                )
            )
        if (
            locked_ep_bp_is_empty
            and not df.empty
            and (
                tbl.stem.lower().startswith("lfp_epoch_band_power")
                or (bool({"epoch_id", "phase"} & cols) and bool(_bp_metric_cols & cols))
                or ("epoch" in tbl.stem.lower() and (bool(_bp_metric_cols & cols) or bool(_bp_metric_cols & obs_endpoints_tbl)))
            )
        ):
            issues.append(
                _issue(
                    "LFP_BAND_POWER_MISMATCH",
                    tbl,
                    f"Exported epoch LFP band-power table {tbl.name!r} has {len(df)} row(s), but locked bundle contains 0 "
                    "matching epoch band-power rows.",
                )
            )
        if (
            locked_ap_is_empty
            and not df.empty
            and (bool(_ap_metric_cols & cols) or bool(_ap_metric_cols & obs_endpoints_tbl))
        ):
            issues.append(
                _issue(
                    "APERIODIC_FIT_RANGE_MISMATCH",
                    tbl,
                    f"Exported LFP aperiodic table {tbl.name!r} has {len(df)} row(s), but locked bundle contains 0 "
                    "matching aperiodic rows.",
                )
            )
        if (
            recomputed_anim_lfp_cpl is not None
            and bool(_cpl_metric_cols & cols)
            and {"inference_unit_id", "group", "analysis_label"} <= cols
            and not inf_present
            and not is_sub_animal_tbl
            and not df.empty
        ):
            obs_cp_labs = {str(x).strip() for x in df["analysis_label"].dropna().tolist() if str(x).strip()}
            ref_cp_df = recomputed_anim_lfp_cpl
            if (
                recomputed_anim_lfp_cpl_band is not None
                and not recomputed_anim_lfp_cpl_band.empty
                and obs_cp_labs
                and obs_cp_labs <= {str(x).strip() for x in recomputed_anim_lfp_cpl_band["analysis_label"].dropna().tolist()}
            ):
                ref_cp_df = recomputed_anim_lfp_cpl_band
            elif (
                recomputed_anim_lfp_cpl_with_unmapped is not None
                and not recomputed_anim_lfp_cpl_with_unmapped.empty
                and any("unmapped" in lab.split("__", 1)[0].split("|") for lab in obs_cp_labs if "__" in lab)
            ):
                ref_cp_df = recomputed_anim_lfp_cpl_with_unmapped
            exp_cp_map = {
                (str(r.inference_unit_id).strip(), str(r.group).strip(), str(r.analysis_label).strip()): r
                for r in ref_cp_df.itertuples(index=False)
            }
            obs_cp_keys = [
                (str(r.inference_unit_id).strip(), str(r.group).strip(), str(r.analysis_label).strip())
                for r in df.itertuples(index=False)
            ]
            cp_errs: list[str] = []
            miss_cp_k = sorted(set(exp_cp_map) - set(obs_cp_keys))
            extra_cp_k = sorted(set(obs_cp_keys) - set(exp_cp_map))
            if miss_cp_k:
                cp_errs.append(f"missing expected (animal, group, pair_band) row(s): {miss_cp_k[:5]}")
            if extra_cp_k:
                cp_errs.append(f"unexpected/mismatched (animal, group, pair_band) row(s): {extra_cp_k[:5]}")
            for r_cp_v, k_cp_v in zip(df.itertuples(index=False), obs_cp_keys):
                exp_r_cp = exp_cp_map.get(k_cp_v)
                if exp_r_cp is None:
                    continue
                for c_cp in (
                    "coherence",
                    "imaginary_coherence",
                    "wpli_debiased",
                    "plv",
                    "ppc",
                    "amplitude_envelope_correlation",
                    "orth_amplitude_envelope_correlation",
                    "n_welch_segments",
                ):
                    if c_cp not in cols or not hasattr(exp_r_cp, c_cp):
                        continue
                    rv_cp = float(pd.to_numeric(pd.Series([getattr(r_cp_v, c_cp)]), errors="coerce").iloc[0])
                    ev_cp = float(pd.to_numeric(pd.Series([getattr(exp_r_cp, c_cp)]), errors="coerce").iloc[0])
                    if np.isfinite(rv_cp) != np.isfinite(ev_cp) or (
                        np.isfinite(ev_cp) and not np.isclose(rv_cp, ev_cp, rtol=1e-4, atol=1e-5)
                    ):
                        cp_errs.append(f"{k_cp_v}.{c_cp}={rv_cp:.6g} != locked {ev_cp:.6g}")
                        break
                if len(cp_errs) >= 5:
                    break
            if cp_errs:
                issues.append(
                    _issue(
                        "LFP_COUPLING_MISMATCH",
                        tbl,
                        "Animal LFP coupling table disagrees with locked per-channel bundle.lfp_coupling aggregation: "
                        + "; ".join(cp_errs[:5]),
                    )
                )

        # Single-Welch-segment coherence guard: any row reporting n_welch_segments < 2 MUST NOT carry finite coherence!
        if "n_welch_segments" in cols and bool({"coherence", "imaginary_coherence"} & cols) and not df.empty:
            nw_v = pd.to_numeric(df["n_welch_segments"], errors="coerce").to_numpy(float)
            bad_nw = np.isfinite(nw_v) & (nw_v < 2.0)
            if np.any(bad_nw):
                for c_coh in ("coherence", "imaginary_coherence"):
                    if c_coh in cols:
                        coh_v = pd.to_numeric(df[c_coh], errors="coerce").to_numpy(float)
                        if np.any(bad_nw & np.isfinite(coh_v)):
                            issues.append(
                                _issue(
                                    "LFP_COUPLING_MISMATCH",
                                    tbl,
                                    f"Column {c_coh!r} has finite value(s) on row(s) with n_welch_segments < 2 "
                                    "(single-window coherence is mathematically degenerate).",
                                )
                            )
                            break

        # 4c-v. Per-channel LFP source table fidelity strictly against locked bundle artifacts
        is_epoch_ch_bp_tbl = bool({"epoch_id", "phase"} & cols)
        if (
            is_epoch_ch_bp_tbl
            and locked_ep_bp_filtered_v is not None
            and not locked_ep_bp_filtered_v.empty
            and {"recording_id", "channel_id", "band"} <= cols
            and bool(_bp_metric_cols & cols)
            and not inf_present
            and not df.empty
        ):
            ep_k_col = "epoch_id" if ("epoch_id" in cols and "epoch_id" in locked_ep_bp_filtered_v.columns) else "phase"
            exp_ch_ep_map = {
                (str(r.recording_id).strip(), str(getattr(r, ep_k_col)).strip(), str(r.channel_id).strip(), str(r.band).strip()): r
                for r in locked_ep_bp_filtered_v.itertuples(index=False)
            }
            obs_ch_ep_keys = [
                (str(r.recording_id).strip(), str(getattr(r, ep_k_col)).strip(), str(r.channel_id).strip(), str(r.band).strip())
                for r in df.itertuples(index=False)
            ]
            ch_ep_errs: list[str] = []
            if len(obs_ch_ep_keys) != len(set(obs_ch_ep_keys)):
                ch_ep_errs.append(f"duplicate (recording_id, {ep_k_col}, channel_id, band) row(s)")
            miss_ch_ep = sorted(set(exp_ch_ep_map) - set(obs_ch_ep_keys))
            extra_ch_ep = sorted(set(obs_ch_ep_keys) - set(exp_ch_ep_map))
            if miss_ch_ep:
                ch_ep_errs.append(f"missing expected channel epoch-band row(s): {miss_ch_ep[:5]}")
            if extra_ch_ep:
                ch_ep_errs.append(f"unexpected channel epoch-band row(s): {extra_ch_ep[:5]}")
            for r_cb, k_cb in zip(df.itertuples(index=False), obs_ch_ep_keys):
                exp_r_cb = exp_ch_ep_map.get(k_cb)
                if exp_r_cb is None:
                    continue
                for c_cb in ("band_power", "band_power_fraction", "covered_band_power_fraction", "total_power_1_100", "band_lo_hz", "band_hi_hz", "nyquist_hz", "spectrum_max_hz", "valid_duration_s"):
                    if c_cb not in cols or not hasattr(exp_r_cb, c_cb):
                        continue
                    rv_cb = float(pd.to_numeric(pd.Series([getattr(r_cb, c_cb)]), errors="coerce").iloc[0])
                    ev_cb = float(pd.to_numeric(pd.Series([getattr(exp_r_cb, c_cb)]), errors="coerce").iloc[0])
                    if np.isfinite(rv_cb) != np.isfinite(ev_cb) or (
                        np.isfinite(ev_cb) and not np.isclose(rv_cb, ev_cb, rtol=1e-4, atol=1e-5)
                    ):
                        ch_ep_errs.append(f"{k_cb}.{c_cb}={rv_cb:.6g} != locked {ev_cb:.6g}")
                        break
                if len(ch_ep_errs) >= 5:
                    break
            if ch_ep_errs:
                issues.append(
                    _issue(
                        "LFP_BAND_POWER_MISMATCH",
                        tbl,
                        "Per-channel epoch LFP band-power table disagrees with locked bundle.lfp_epoch_band_power: "
                        + "; ".join(ch_ep_errs[:5]),
                    )
                )
        elif (
            not is_epoch_ch_bp_tbl
            and locked_bp_filtered_v is not None
            and not locked_bp_filtered_v.empty
            and {"recording_id", "channel_id", "band"} <= cols
            and bool(_bp_metric_cols & cols)
            and not inf_present
            and not df.empty
        ):
            exp_ch_bp_map = {
                (str(r.recording_id).strip(), str(r.channel_id).strip(), str(r.band).strip()): r
                for r in locked_bp_filtered_v.itertuples(index=False)
            }
            obs_ch_bp_keys = [
                (str(r.recording_id).strip(), str(r.channel_id).strip(), str(r.band).strip())
                for r in df.itertuples(index=False)
            ]
            ch_bp_errs: list[str] = []
            if len(obs_ch_bp_keys) != len(set(obs_ch_bp_keys)):
                ch_bp_errs.append("duplicate (recording_id, channel_id, band) row(s)")
            miss_ch_bp = sorted(set(exp_ch_bp_map) - set(obs_ch_bp_keys))
            extra_ch_bp = sorted(set(obs_ch_bp_keys) - set(exp_ch_bp_map))
            if miss_ch_bp:
                ch_bp_errs.append(f"missing expected channel band row(s): {miss_ch_bp[:5]}")
            if extra_ch_bp:
                ch_bp_errs.append(f"unexpected channel band row(s): {extra_ch_bp[:5]}")
            for r_cb, k_cb in zip(df.itertuples(index=False), obs_ch_bp_keys):
                exp_r_cb = exp_ch_bp_map.get(k_cb)
                if exp_r_cb is None:
                    continue
                for c_cb in ("band_power", "band_power_fraction", "covered_band_power_fraction", "total_power_1_100", "band_lo_hz", "band_hi_hz", "lo_hz", "hi_hz", "nyquist_hz", "spectrum_max_hz"):
                    if c_cb not in cols or not hasattr(exp_r_cb, c_cb):
                        continue
                    rv_cb = float(pd.to_numeric(pd.Series([getattr(r_cb, c_cb)]), errors="coerce").iloc[0])
                    ev_cb = float(pd.to_numeric(pd.Series([getattr(exp_r_cb, c_cb)]), errors="coerce").iloc[0])
                    if np.isfinite(rv_cb) != np.isfinite(ev_cb) or (
                        np.isfinite(ev_cb) and not np.isclose(rv_cb, ev_cb, rtol=1e-4, atol=1e-5)
                    ):
                        ch_bp_errs.append(f"{k_cb}.{c_cb}={rv_cb:.6g} != locked {ev_cb:.6g}")
                        break
                for b_cb in ("band_fully_covered", "total_range_fully_covered"):
                    if b_cb in cols and hasattr(exp_r_cb, b_cb):
                        if bool(getattr(r_cb, b_cb)) != bool(getattr(exp_r_cb, b_cb)):
                            ch_bp_errs.append(f"{k_cb}.{b_cb}={getattr(r_cb, b_cb)!r} != locked {getattr(exp_r_cb, b_cb)!r}")
                            break
                if len(ch_bp_errs) >= 5:
                    break
            if ch_bp_errs:
                issues.append(
                    _issue(
                        "LFP_BAND_POWER_MISMATCH",
                        tbl,
                        "Per-channel LFP band-power table disagrees with locked bundle.lfp_band_power: "
                        + "; ".join(ch_bp_errs[:5]),
                    )
                )

        if (
            locked_cpl_filtered_v is not None
            and not locked_cpl_filtered_v.empty
            and {"recording_id", "channel_i", "channel_j", "band"} <= cols
            and bool(_cpl_metric_cols & cols)
            and not inf_present
            and not df.empty
        ):
            exp_ch_cp_map = {
                (
                    str(r.recording_id).strip(),
                    str(r.channel_i).strip(),
                    str(r.channel_j).strip(),
                    str(r.band).strip(),
                ): r
                for r in locked_cpl_filtered_v.itertuples(index=False)
            }
            obs_ch_cp_keys = [
                (
                    str(r.recording_id).strip(),
                    str(r.channel_i).strip(),
                    str(r.channel_j).strip(),
                    str(r.band).strip(),
                )
                for r in df.itertuples(index=False)
            ]
            ch_cp_errs: list[str] = []
            if len(obs_ch_cp_keys) != len(set(obs_ch_cp_keys)):
                ch_cp_errs.append("duplicate (recording_id, channel_i, channel_j, band) row(s)")
            miss_ch_cp = sorted(set(exp_ch_cp_map) - set(obs_ch_cp_keys))
            extra_ch_cp = sorted(set(obs_ch_cp_keys) - set(exp_ch_cp_map))
            if miss_ch_cp:
                ch_cp_errs.append(f"missing expected channel-pair coupling row(s): {miss_ch_cp[:5]}")
            if extra_ch_cp:
                ch_cp_errs.append(f"unexpected channel-pair coupling row(s): {extra_ch_cp[:5]}")
            for r_cc, k_cc in zip(df.itertuples(index=False), obs_ch_cp_keys):
                exp_r_cc = exp_ch_cp_map.get(k_cc)
                if exp_r_cc is None:
                    continue
                for c_cc in (
                    "coherence",
                    "imaginary_coherence",
                    "wpli_debiased",
                    "plv",
                    "ppc",
                    "amplitude_envelope_correlation",
                    "orth_amplitude_envelope_correlation",
                    "n_welch_segments",
                ):
                    if c_cc not in cols or not hasattr(exp_r_cc, c_cc):
                        continue
                    rv_cc = float(pd.to_numeric(pd.Series([getattr(r_cc, c_cc)]), errors="coerce").iloc[0])
                    ev_cc = float(pd.to_numeric(pd.Series([getattr(exp_r_cc, c_cc)]), errors="coerce").iloc[0])
                    if np.isfinite(rv_cc) != np.isfinite(ev_cc) or (
                        np.isfinite(ev_cc) and not np.isclose(rv_cc, ev_cc, rtol=1e-4, atol=1e-5)
                    ):
                        ch_cp_errs.append(f"{k_cc}.{c_cc}={rv_cc:.6g} != locked {ev_cc:.6g}")
                        break
                if len(ch_cp_errs) >= 5:
                    break
            if ch_cp_errs:
                issues.append(
                    _issue(
                        "LFP_COUPLING_MISMATCH",
                        tbl,
                        "Per-channel LFP coupling table disagrees with locked bundle.lfp_coupling: "
                        + "; ".join(ch_cp_errs[:5]),
                    )
                )

        use_mapped_ch_ap = bool(
            locked_ap_reg_mapped_v is not None
            and not locked_ap_reg_mapped_v.empty
            and ("region" in tbl.stem.lower() or "region" in cols)
            and ("region" not in cols or not (df["region"].astype(str).str.strip() == "unmapped").any())
            and (
                "region" in tbl.stem.lower()
                or len(df) == len(locked_ap_reg_mapped_v)
            )
        )
        ap_ref_ch_df = locked_ap_reg_mapped_v if use_mapped_ch_ap else locked_ap_filtered_v
        if (
            ap_ref_ch_df is not None
            and not ap_ref_ch_df.empty
            and {"recording_id", "channel_id"} <= cols
            and bool(_ap_metric_cols & cols)
            and not inf_present
            and not df.empty
        ):
            exp_ch_ap_map = {
                (str(r.recording_id).strip(), str(r.channel_id).strip()): r
                for r in ap_ref_ch_df.itertuples(index=False)
            }
            obs_ch_ap_keys = [
                (str(r.recording_id).strip(), str(r.channel_id).strip())
                for r in df.itertuples(index=False)
            ]
            ch_ap_errs: list[str] = []
            if len(obs_ch_ap_keys) != len(set(obs_ch_ap_keys)):
                ch_ap_errs.append("duplicate (recording_id, channel_id) aperiodic row(s)")
            miss_ch_ap = sorted(set(exp_ch_ap_map) - set(obs_ch_ap_keys))
            extra_ch_ap = sorted(set(obs_ch_ap_keys) - set(exp_ch_ap_map))
            if miss_ch_ap:
                ch_ap_errs.append(f"missing expected channel aperiodic row(s): {miss_ch_ap[:5]}")
            if extra_ch_ap:
                ch_ap_errs.append(f"unexpected channel aperiodic row(s): {extra_ch_ap[:5]}")
            for r_ca, k_ca in zip(df.itertuples(index=False), obs_ch_ap_keys):
                exp_r_ca = exp_ch_ap_map.get(k_ca)
                if exp_r_ca is None:
                    continue
                for c_ca in ("aperiodic_exponent", "aperiodic_offset", "r_squared", "fit_lo_hz", "fit_hi_hz"):
                    if c_ca not in cols or not hasattr(exp_r_ca, c_ca):
                        continue
                    rv_ca = float(pd.to_numeric(pd.Series([getattr(r_ca, c_ca)]), errors="coerce").iloc[0])
                    ev_ca = float(pd.to_numeric(pd.Series([getattr(exp_r_ca, c_ca)]), errors="coerce").iloc[0])
                    if np.isfinite(rv_ca) != np.isfinite(ev_ca) or (
                        np.isfinite(ev_ca) and not np.isclose(rv_ca, ev_ca, rtol=1e-4, atol=1e-5)
                    ):
                        ch_ap_errs.append(f"{k_ca}.{c_ca}={rv_ca:.6g} != locked {ev_ca:.6g}")
                        break
                if len(ch_ap_errs) >= 5:
                    break
            if ch_ap_errs:
                issues.append(
                    _issue(
                        "APERIODIC_FIT_RANGE_MISMATCH",
                        tbl,
                        "Per-channel LFP aperiodic table disagrees with locked bundle.lfp_aperiodic: "
                        + "; ".join(ch_ap_errs[:5]),
                    )
                )

        # 4c-vi. Spike-Field PPC fidelity strictly against locked bundle.spike_field_ppc / compute_spike_field_ppc
        if (
            locked_ppc_is_empty
            and not df.empty
            and (
                "spike_field_ppc" in cols
                or "spike_field_ppc" in obs_endpoints_tbl
                or "spike_field_ppc" in tbl.stem.lower()
            )
        ):
            issues.append(
                _issue(
                    "SPIKE_FIELD_PPC_MISMATCH",
                    tbl,
                    "Non-empty Spike-Field PPC table emitted even though locked bundle contains 0 Spike-Field PPC rows.",
                )
            )
        elif ("spike_field_ppc" in cols or "spike_field_ppc" in tbl.stem.lower()) and not inf_present and not df.empty:
            if (
                locked_ppc_unit_v is not None
                and not locked_ppc_unit_v.empty
                and {"recording_id", "unit_key", "band"} <= cols
            ):
                exp_up_map = {
                    (str(r.recording_id).strip(), str(r.unit_key).strip(), str(r.band).strip()): r
                    for r in locked_ppc_unit_v.itertuples(index=False)
                }
                obs_up_keys = [
                    (str(r.recording_id).strip(), str(r.unit_key).strip(), str(r.band).strip())
                    for r in df.itertuples(index=False)
                ]
                ppc_u_errs: list[str] = []
                if len(obs_up_keys) != len(set(obs_up_keys)):
                    ppc_u_errs.append("duplicate (recording_id, unit_key, band) row(s)")
                miss_up = sorted(set(exp_up_map) - set(obs_up_keys))
                extra_up = sorted(set(obs_up_keys) - set(exp_up_map))
                if miss_up:
                    ppc_u_errs.append(f"missing unit PPC row(s): {miss_up[:4]}")
                if extra_up:
                    ppc_u_errs.append(f"unexpected unit PPC row(s): {extra_up[:4]}")
                for r_pu, k_pu in zip(df.itertuples(index=False), obs_up_keys):
                    exp_pu = exp_up_map.get(k_pu)
                    if exp_pu is None:
                        continue
                    for c_pu in (
                        "spike_field_ppc",
                        "n_spikes_clean",
                        "n_spikes_used",
                        "mean_phase_rad",
                        "mean_phase_deg",
                        "resultant_length",
                    ):
                        if c_pu not in cols or not hasattr(exp_pu, c_pu):
                            continue
                        rv_pu = float(pd.to_numeric(pd.Series([getattr(r_pu, c_pu)]), errors="coerce").iloc[0])
                        ev_pu = float(pd.to_numeric(pd.Series([getattr(exp_pu, c_pu)]), errors="coerce").iloc[0])
                        if np.isfinite(rv_pu) != np.isfinite(ev_pu) or (
                            np.isfinite(ev_pu) and not np.isclose(rv_pu, ev_pu, rtol=1e-4, atol=1e-5)
                        ):
                            ppc_u_errs.append(f"{k_pu}.{c_pu}={rv_pu:.6g} != locked {ev_pu:.6g}")
                            break
                    if len(ppc_u_errs) >= 5:
                        break
                if ppc_u_errs:
                    issues.append(
                        _issue(
                            "SPIKE_FIELD_PPC_MISMATCH",
                            tbl,
                            "Unit Spike-Field PPC table disagrees with locked bundle: " + "; ".join(ppc_u_errs[:5]),
                        )
                    )
            elif (
                recomputed_anim_ppc is not None
                and not recomputed_anim_ppc.empty
                and {"inference_unit_id", "group", "analysis_label"} <= cols
                and not is_sub_animal_tbl
            ):
                exp_ap_ppc_map = {
                    (str(r.inference_unit_id).strip(), str(r.group).strip(), str(r.analysis_label).strip()): r
                    for r in recomputed_anim_ppc.itertuples(index=False)
                }
                obs_ap_ppc_keys = [
                    (str(r.inference_unit_id).strip(), str(r.group).strip(), str(r.analysis_label).strip())
                    for r in df.itertuples(index=False)
                ]
                ppc_a_errs: list[str] = []
                miss_app = sorted(set(exp_ap_ppc_map) - set(obs_ap_ppc_keys))
                extra_app = sorted(set(obs_ap_ppc_keys) - set(exp_ap_ppc_map))
                if miss_app:
                    ppc_a_errs.append(f"missing animal PPC row(s): {miss_app[:4]}")
                if extra_app:
                    ppc_a_errs.append(f"unexpected animal PPC row(s): {extra_app[:4]}")
                for r_pa, k_pa in zip(df.itertuples(index=False), obs_ap_ppc_keys):
                    exp_pa = exp_ap_ppc_map.get(k_pa)
                    if exp_pa is None:
                        continue
                    for c_pa in ("spike_field_ppc", "n_spikes_clean", "resultant_length"):
                        if c_pa not in cols or not hasattr(exp_pa, c_pa):
                            continue
                        rv_pa = float(pd.to_numeric(pd.Series([getattr(r_pa, c_pa)]), errors="coerce").iloc[0])
                        ev_pa = float(pd.to_numeric(pd.Series([getattr(exp_pa, c_pa)]), errors="coerce").iloc[0])
                        if np.isfinite(rv_pa) != np.isfinite(ev_pa) or (
                            np.isfinite(ev_pa) and not np.isclose(rv_pa, ev_pa, rtol=1e-4, atol=1e-5)
                        ):
                            ppc_a_errs.append(f"{k_pa}.{c_pa}={rv_pa:.6g} != locked {ev_pa:.6g}")
                            break
                    if len(ppc_a_errs) >= 5:
                        break
                if ppc_a_errs:
                    issues.append(
                        _issue(
                            "SPIKE_FIELD_PPC_MISMATCH",
                            tbl,
                            "Animal Spike-Field PPC table disagrees with locked bundle: " + "; ".join(ppc_a_errs[:5]),
                        )
                    )

        # 4d. Recording completeness (scoped to protocol-eligible recordings & rejecting emptied tables!)
        if "recording_id" in cols and not inf_present:
            stem_low_rec = tbl.stem.lower()
            has_ephys_cols_rec = bool(_EPHYS_DOMAIN_METRIC_COLS & cols)
            if is_publication and stem_low_rec in {"event_trials","event_curves","event_effects"}:
                fields = ["recording_id","unit_key","event_name"]
                if not set(fields) <= cols or set(df[fields].astype(str).itertuples(index=False,name=None)) != expected_publication_cells:
                    issues.append(_issue("MISSING_PROTOCOL_EVENTS", tbl, "Recording × unit × event coverage differs from the locked protocol."))
                if stem_low_rec == "event_trials":
                    if not {"event_id","event_name","trial_index"} <= cols or any(
                        protocol_names.get((str(r.recording_id),str(r.event_id))) != str(r.event_name)
                        for r in df.itertuples(index=False)
                    ):
                        issues.append(_issue("EVENT_ATTRIBUTION_MISMATCH",tbl,"Expected locked event IDs, labels and original indices."))
            is_event_rec_tbl = (
                stem_low_rec in {"publication_population_rows","publication_adaptation_rows"}
                or "event_name" in cols
                or "psth" in stem_low_rec
                or (
                    has_ephys_cols_rec
                    and (
                        "event_id" in cols
                        or "trial" in stem_low_rec
                        or "adaptation" in stem_low_rec
                        or ("event" in stem_low_rec and "phase_evoked" not in stem_low_rec)
                        or (is_repeated_trial_context and "lfp" not in stem_low_rec and "coverage" not in stem_low_rec)
                    )
                )
            )
            is_ppc_rec_tbl = bool(("spike_field_ppc" in stem_low_rec or "spike_field_ppc" in cols) and has_ephys_cols_rec)
            is_pheno_react_rec_tbl = bool(
                "phenotype" in stem_low_rec
                and "cluster_fraction" not in cols
                and "waveform_cluster" not in cols
                and unit_pheno_ref_df is not None
                and not unit_pheno_ref_df.empty
                and {"recording_id", "unit_key", "waveform_cluster"} <= set(unit_pheno_ref_df.columns)
            )
            pheno_valid_units_by_rec: dict[str, set[str]] = {}
            if is_pheno_react_rec_tbl and unit_pheno_ref_df is not None:
                _sent_pheno_4d = {"", "waveform_invalid", "waveform_ambiguous"}
                for r_ph in unit_pheno_ref_df.itertuples(index=False):
                    wc_s = str(getattr(r_ph, "waveform_cluster", "") or "").strip()
                    if wc_s not in _sent_pheno_4d:
                        rid_ph = str(getattr(r_ph, "recording_id", "")).strip()
                        uk_ph = str(getattr(r_ph, "unit_key", "")).strip()
                        if rid_ph and uk_ph:
                            pheno_valid_units_by_rec.setdefault(rid_ph, set()).add(uk_ph)
            if stem_low_rec == "recording_sua_coverage":
                target_recs = expected_recordings
            elif is_pheno_react_rec_tbl:
                pheno_recs = {r for r, us in pheno_valid_units_by_rec.items() if us}
                if ("evoked" in stem_low_rec or "reactivity" in stem_low_rec or "delta_rate_hz" in cols) and expected_sua_event_recordings:
                    target_recs = pheno_recs & expected_sua_event_recordings
                else:
                    target_recs = pheno_recs
            elif "phase_evoked" in stem_low_rec and has_ephys_cols_rec:
                target_recs = expected_pe_recordings
            elif is_ppc_rec_tbl:
                target_recs = expected_ppc_recordings
            elif is_event_rec_tbl:
                target_recs = expected_sua_event_recordings if ("unit_key" in cols) else expected_event_recordings
            elif ("sliding" in stem_low_rec or "kinetics" in stem_low_rec) and has_ephys_cols_rec:
                target_recs = expected_sua_sliding_recordings if ("unit_key" in cols) else protocol_sliding_recordings
            elif (
                (tbl.stem in _KNOWN_PHASE_STEMS or ("phase" in stem_low_rec and has_ephys_cols_rec))
                and "lfp" not in stem_low_rec
            ):
                target_recs = expected_sua_epoch_recordings if ("unit_key" in cols) else expected_epoch_recordings
            elif "coupling" in stem_low_rec and has_ephys_cols_rec:
                target_recs = expected_cpl_recordings
            elif "aperiodic" in stem_low_rec and has_ephys_cols_rec:
                target_recs = expected_ap_region_recordings if "region" in stem_low_rec else expected_ap_recordings
            elif "lfp" in stem_low_rec and has_ephys_cols_rec:
                target_recs = expected_lfp_bp_recordings
            elif "unit_key" in cols:
                target_recs = expected_sua_recordings
            else:
                target_recs = expected_recordings

            obs_recs = set(df["recording_id"].astype(str).str.strip()) if not df.empty else set()
            if df.empty and target_recs:
                issues.append(
                    _issue(
                        "EMPTY_REQUIRED_OUTPUT_TABLE",
                        tbl,
                        f"Table {tbl.name!r} has 0 rows even though locked protocol expects {len(target_recs)} recording(s).",
                    )
                )
            missing_recs = sorted(target_recs - obs_recs)
            if missing_recs:
                issues.append(_issue("MISSING_PROTOCOL_RECORDINGS", tbl, f"Missing recording(s): {missing_recs}"))
            if "unit_key" in cols and not df.empty:
                dropped_units_4d: list[str] = []
                unknown_units_4d: list[str] = []
                for rid_u in sorted(target_recs & obs_recs):
                    obs_u_set = set(
                        df.loc[df["recording_id"].astype(str).str.strip() == rid_u, "unit_key"]
                        .astype(str)
                        .str.strip()
                    )
                    if is_ppc_rec_tbl and locked_ppc_unit_v is not None and not locked_ppc_unit_v.empty and "unit_key" in locked_ppc_unit_v.columns:
                        exp_u_set = set(
                            locked_ppc_unit_v.loc[
                                locked_ppc_unit_v["recording_id"].astype(str).str.strip() == rid_u, "unit_key"
                            ]
                            .astype(str)
                            .str.strip()
                        )
                    elif "phase_evoked" in stem_low_rec and has_ephys_cols_rec:
                        exp_u_set = {str(row["unit_key"]) for row in locked_pe_rows if str(row["recording_id"]) == rid_u}
                    elif is_pheno_react_rec_tbl:
                        exp_u_set = pheno_valid_units_by_rec.get(rid_u, set())
                    else:
                        exp_u_set = expected_units_by_rec.get(rid_u, set())
                    miss_u_4d = sorted(exp_u_set - obs_u_set)
                    unk_u_4d = sorted(obs_u_set - exp_u_set)
                    if miss_u_4d and len(dropped_units_4d) < 5:
                        dropped_units_4d.append(f"{rid_u}: missing {miss_u_4d[:4]}")
                    if unk_u_4d and len(unknown_units_4d) < 5:
                        unknown_units_4d.append(f"{rid_u}: unknown {unk_u_4d[:4]}")
                if dropped_units_4d and not (rate_cols and ent_cols and win_cols):
                    issues.append(
                        _issue(
                            "SILENT_UNITS_DROPPED",
                            tbl,
                            "Unit table omitted curated unit(s): " + "; ".join(dropped_units_4d),
                        )
                    )
                if unknown_units_4d:
                    issues.append(
                        _issue(
                            "UNKNOWN_UNIT_KEY",
                            tbl,
                            "Unit table contains uncurated/unknown unit_key(s): " + "; ".join(unknown_units_4d),
                        )
                    )

        # 4d-ii. Authoritative (recording_id, event_id) -> locked bundle.events attribution check!
        if {"recording_id", "event_id"} <= cols and not inf_present and not bundle.events.empty and not df.empty:
            attr_errs: list[str] = []
            for r_row in df.itertuples(index=False):
                rid = str(r_row.recording_id).strip()
                eid = str(r_row.event_id).strip()
                key_ev = (rid, eid)
                if key_ev not in ev_time_by_rec_id:
                    attr_errs.append(f"({rid},{eid}): event_id not found in locked bundle.events")
                else:
                    locked_t0 = ev_time_by_rec_id[key_ev]
                    locked_nm = ev_name_by_rec_id[key_ev]
                    if "event_time_s" in cols:
                        obs_t0 = _safe_float(getattr(r_row, "event_time_s"))
                        if not np.isfinite(obs_t0) or not np.isclose(obs_t0, locked_t0, rtol=0.0, atol=1e-4):
                            attr_errs.append(f"({rid},{eid}): event_time_s={obs_t0:.4f}s != locked {locked_t0:.4f}s")
                    if "event_name" in cols:
                        obs_nm = str(getattr(r_row, "event_name") or "").strip()
                        if obs_nm != locked_nm:
                            attr_errs.append(f"({rid},{eid}): event_name={obs_nm!r} != locked {locked_nm!r}")
                if len(attr_errs) >= 5:
                    break
            if attr_errs:
                issues.append(
                    _issue(
                        "EVENT_ATTRIBUTION_MISMATCH",
                        tbl,
                        "Event rows disagree with locked bundle.events: " + "; ".join(attr_errs),
                    )
                )

        # 4e. Entity x Window rate table invariants + RECOMPUTED valid_duration_s check!
        if "recording_id" in cols and rate_cols and ent_cols and win_cols:
            ent_col, win_col = ent_cols[0], win_cols[0]
            if "valid_duration_s" not in cols:
                issues.append(_issue("MISSING_VALID_DURATION", tbl, f"Rate table lacks 'valid_duration_s' for {rate_cols}."))
            if df.empty:
                if win_col == "event_id" and expected_sua_event_recordings:
                    issues.append(
                        _issue(
                            "MISSING_PROTOCOL_EVENTS",
                            tbl,
                            f"Event trial table {tbl.name!r} is empty; expected retained trials across {sorted(expected_sua_event_recordings)}.",
                        )
                    )
                elif win_col == "window_id" and expected_sua_sliding_recordings:
                    issues.append(
                        _issue(
                            "MISSING_DECLARED_WINDOWS",
                            tbl,
                            f"Sliding-window rate table {tbl.name!r} is empty; expected windows across {sorted(expected_sua_sliding_recordings)}.",
                        )
                    )
        if "recording_id" in cols and rate_cols and ent_cols and win_cols and not df.empty:
            ent_col, win_col = ent_cols[0], win_cols[0]
            if "valid_duration_s" in cols:
                vd = pd.to_numeric(df["valid_duration_s"], errors="coerce")
                zero_vd = vd <= 0.0
                for rc in rate_cols:
                    rv = pd.to_numeric(df[rc], errors="coerce")
                    if (zero_vd & rv.notna()).any():
                        issues.append(
                            _issue("FAKE_ZERO_RATE_ON_UNOBSERVED_WINDOW", tbl, f"{rc!r} has finite values where valid_duration_s <= 0.")
                        )
                # 4e-i: Universal physical duration bound (never exceeds recording duration or negative)
                oob_msgs: list[str] = []
                for r_id, rep_vd in zip(df["recording_id"].astype(str).str.strip(), vd.to_numpy(float)):
                    rec_d = dur_by_rec.get(r_id)
                    if not np.isfinite(rep_vd) or rep_vd < -1e-6 or (rec_d is not None and rec_d > 0 and rep_vd > rec_d + 1e-6):
                        oob_msgs.append(f"{r_id}: valid_duration_s={rep_vd} outside [0, {rec_d}]")
                        if len(oob_msgs) >= 5:
                            break
                if oob_msgs:
                    issues.append(
                        _issue("INVALID_VALID_DURATION_MISMATCH", tbl, "Physically impossible valid_duration_s: " + "; ".join(oob_msgs))
                    )

                # 4e-ii: Recompute valid_duration_s AND firing_rate_hz against locked ExposureClock & spike trains!
                bad_vd_msgs: list[str] = []
                bad_rate_msgs: list[str] = []
                is_event_resp_table = (
                    {"baseline_valid_duration_s", "response_valid_duration_s"} <= cols
                    or (win_col == "event_id" and {"baseline_start_s", "baseline_stop_s", "response_start_s", "response_stop_s"} <= set(manifest_cfg.keys()))
                )

                if {"start_s", "stop_s"} <= cols:
                    has_sliding_win_cfg = bool(
                        not has_invalid_sliding_cfg
                        and win_col == "window_id"
                        and "window_s" in manifest_cfg
                        and manifest_cfg["window_s"] is not None
                    )
                    nom_sliding_win_s = float(manifest_cfg["window_s"]) if has_sliding_win_cfg else 0.0
                    sliding_mvf = safe_manifest_mvf
                    min_req_sliding_vd = nom_sliding_win_s * sliding_mvf if has_sliding_win_cfg else 0.0
                    raw_ep_mvf = manifest_cfg.get("epoch_min_valid_fraction")
                    ep_mvf_from_epoch_key = raw_ep_mvf is not None
                    if not ep_mvf_from_epoch_key:
                        raw_ep_mvf = manifest_cfg.get("min_valid_fraction")
                    has_epoch_mvf_cfg = False
                    epoch_mvf = 0.0
                    if (
                        not has_sliding_win_cfg
                        and win_col in {"epoch_id", "window_id"}
                        and raw_ep_mvf is not None
                        and not (has_invalid_epoch_mvf_cfg if ep_mvf_from_epoch_key else has_invalid_mvf_cfg)
                    ):
                        try:
                            epoch_mvf = validate_min_valid_fraction(raw_ep_mvf)
                            has_epoch_mvf_cfg = True
                        except ValueError:
                            has_epoch_mvf_cfg = False
                    short_win_msgs: list[str] = []
                    nan_obs_win_msgs: list[str] = []
                    for r_row in df.itertuples(index=False):
                        rid = str(r_row.recording_id).strip()
                        if rid not in clocks_by_rec:
                            continue
                        s_val = _safe_float(r_row.start_s)
                        e_val = _safe_float(r_row.stop_s)
                        rep_vd = _safe_float(r_row.valid_duration_s)
                        if not (np.isfinite(s_val) and np.isfinite(e_val) and e_val > s_val):
                            bad_vd_msgs.append(
                                f"{rid}/{getattr(r_row, ent_col)}/{getattr(r_row, win_col)}: "
                                f"invalid non-finite or non-increasing window [{r_row.start_s!r}, {r_row.stop_s!r}]"
                            )
                            continue
                        uk = str(getattr(r_row, ent_col)) if ent_col == "unit_key" else None
                        mk = mask_key_by_rec_unit.get((rid, uk)) if uk is not None else None
                        spans = clocks_by_rec[rid].clean_spans(s_val, e_val, mask_key=mk)
                        exp_vd = total_interval_duration(spans)
                        if not np.isfinite(rep_vd) or abs(rep_vd - exp_vd) > 0.05:
                            bad_vd_msgs.append(
                                f"{rid}/{getattr(r_row, ent_col)}/{getattr(r_row, win_col)}: "
                                f"reported valid_duration_s={rep_vd:.3f}s vs locked expected {exp_vd:.3f}s"
                            )
                        decl_ep_dur = max(0.0, e_val - s_val)
                        if "declared_duration_s" in cols:
                            raw_dd = _safe_float(getattr(r_row, "declared_duration_s"))
                            if np.isfinite(raw_dd) and raw_dd > 0.0:
                                decl_ep_dur = raw_dd
                        if has_sliding_win_cfg:
                            win_is_estimable = has_sufficient_valid_duration(exp_vd, nom_sliding_win_s, sliding_mvf)
                            req_vd_msg = min_req_sliding_vd
                        elif has_epoch_mvf_cfg and decl_ep_dur > 0.0:
                            win_is_estimable = has_sufficient_valid_duration(exp_vd, decl_ep_dur, epoch_mvf)
                            req_vd_msg = decl_ep_dur * epoch_mvf
                        else:
                            win_is_estimable = bool(exp_vd > 0.0)
                            req_vd_msg = 0.0
                        if (has_sliding_win_cfg or (has_epoch_mvf_cfg and decl_ep_dur > 0.0)) and not win_is_estimable:
                            for rc_sw in rate_cols:
                                rep_rc_val = _safe_float(getattr(r_row, rc_sw))
                                if np.isfinite(rep_rc_val):
                                    if len(short_win_msgs) < 5:
                                        short_win_msgs.append(
                                            f"{rid}/{getattr(r_row, ent_col)}/{getattr(r_row, win_col)}: "
                                            f"valid_duration_s={exp_vd:.3f}s < required {req_vd_msg:.3f}s, "
                                            f"but {rc_sw}={rep_rc_val:.4f} is finite"
                                        )
                                    break
                        elif win_is_estimable and "firing_rate_hz" in cols:
                            rep_fr_est = _safe_float(getattr(r_row, "firing_rate_hz"))
                            if not np.isfinite(rep_fr_est) and len(nan_obs_win_msgs) < 5:
                                nan_obs_win_msgs.append(
                                    f"{rid}/{getattr(r_row, ent_col)}/{getattr(r_row, win_col)}: "
                                    f"observable window (valid_duration_s={exp_vd:.3f}s) emitted NaN firing_rate_hz"
                                )
                        # Check arithmetic consistency (n_spikes / valid_duration_s) AND locked spike count!
                        if "firing_rate_hz" in cols:
                            rep_fr = _safe_float(getattr(r_row, "firing_rate_hz"))
                            if np.isfinite(rep_fr) and np.isfinite(rep_vd) and rep_vd > 0.0:
                                if "n_spikes" in cols:
                                    rep_cnt = _safe_float(getattr(r_row, "n_spikes"))
                                    if not np.isfinite(rep_cnt) or not np.isclose(rep_fr, rep_cnt / rep_vd, rtol=1e-4, atol=1e-5):
                                        bad_rate_msgs.append(
                                            f"{rid}/{getattr(r_row, ent_col)}/{getattr(r_row, win_col)}: "
                                            f"firing_rate_hz={rep_fr:.4f} != n_spikes/valid_duration_s={rep_cnt / rep_vd:.4f}"
                                        )
                                if uk is not None and uk in trains_by_rec.get(rid, {}) and exp_vd > 0.0:
                                    sp = trains_by_rec[rid][uk]
                                    exp_cnt = int(np.count_nonzero(mask_times_to_intervals(sp, spans))) if (spans and sp.size) else 0
                                    exp_fr = float(exp_cnt / exp_vd)
                                    if not np.isclose(rep_fr, exp_fr, rtol=1e-3, atol=1e-4):
                                        bad_rate_msgs.append(
                                            f"{rid}/{uk}/{getattr(r_row, win_col)}: "
                                            f"firing_rate_hz={rep_fr:.4f} disagrees with locked spikes ({exp_cnt}/{exp_vd:.3f}s={exp_fr:.4f})"
                                        )
                        if len(bad_vd_msgs) >= 5 and len(bad_rate_msgs) >= 5 and len(short_win_msgs) >= 5:
                            break
                    if short_win_msgs:
                        issues.append(
                            _issue(
                                "UNDEREXPOSED_SLIDING_WINDOW_FINITE_RATE",
                                tbl,
                                "Sliding window(s) shorter than nominal window_s * min_valid_fraction emitted finite rate(s): "
                                + "; ".join(short_win_msgs),
                            )
                        )
                    if nan_obs_win_msgs:
                        issues.append(
                            _issue(
                                "OBSERVABLE_WINDOW_NAN_RATE",
                                tbl,
                                "Observable estimable window(s) emitted NaN firing_rate_hz: " + "; ".join(nan_obs_win_msgs),
                            )
                        )
                elif is_event_resp_table:
                    b0_cfg = _safe_float(manifest_cfg.get("baseline_start_s"))
                    b1_cfg = _safe_float(manifest_cfg.get("baseline_stop_s"))
                    r0_cfg = _safe_float(manifest_cfg.get("response_start_s"))
                    r1_cfg = _safe_float(manifest_cfg.get("response_stop_s"))
                    has_cfg_wins = all(np.isfinite(v) for v in (b0_cfg, b1_cfg, r0_cfg, r1_cfg))
                    win_attr_errs: list[str] = []
                    for r_row in df.itertuples(index=False):
                        rid = str(r_row.recording_id).strip()
                        if rid not in clocks_by_rec:
                            continue
                        uk = str(getattr(r_row, ent_col)) if ent_col == "unit_key" else None
                        mk = mask_key_by_rec_unit.get((rid, uk)) if uk is not None else None
                        eid_cur = str(getattr(r_row, win_col)).strip() if win_col == "event_id" else ""
                        locked_t0 = ev_time_by_rec_id.get((rid, eid_cur)) if eid_cur else None

                        # ALWAYS derive authoritative analysis windows from locked bundle.events t0 + manifest_cfg
                        # (never trusting swapped row-level baseline_start_s / event_time_s!)
                        if locked_t0 is not None and has_cfg_wins:
                            b_s = locked_t0 + b0_cfg
                            b_e = locked_t0 + b1_cfg
                            r_s = locked_t0 + r0_cfg
                            r_e = locked_t0 + r1_cfg
                            for col_w, exp_w in (
                                ("baseline_start_s", b_s),
                                ("baseline_stop_s", b_e),
                                ("response_start_s", r_s),
                                ("response_stop_s", r_e),
                            ):
                                if col_w in cols:
                                    obs_w_val = _safe_float(getattr(r_row, col_w))
                                    if not np.isfinite(obs_w_val) or not np.isclose(obs_w_val, exp_w, rtol=0.0, atol=1e-4):
                                        if len(win_attr_errs) < 5:
                                            win_attr_errs.append(f"({rid},{eid_cur}): {col_w}={obs_w_val:.4f}s != locked {exp_w:.4f}s")
                        else:
                            b_s = _safe_float(getattr(r_row, "baseline_start_s", None))
                            b_e = _safe_float(getattr(r_row, "baseline_stop_s", None))
                            r_s = _safe_float(getattr(r_row, "response_start_s", None))
                            r_e = _safe_float(getattr(r_row, "response_stop_s", None))
                            if any(not np.isfinite(v) for v in (b_s, b_e, r_s, r_e)) and has_cfg_wins:
                                t0_f = locked_t0 if locked_t0 is not None else _safe_float(getattr(r_row, "event_time_s", None))
                                if np.isfinite(t0_f):
                                    b_s, b_e = t0_f + b0_cfg, t0_f + b1_cfg
                                    r_s, r_e = t0_f + r0_cfg, t0_f + r1_cfg
                        if all(np.isfinite(v) for v in (b_s, b_e, r_s, r_e)) and b_e > b_s and r_e > r_s:
                            b_spans = clocks_by_rec[rid].clean_spans(b_s, b_e, mask_key=mk)
                            r_spans = clocks_by_rec[rid].clean_spans(r_s, r_e, mask_key=mk)
                            exp_b = total_interval_duration(b_spans)
                            exp_r = total_interval_duration(r_spans)
                            exp_tot = exp_b + exp_r
                            rep_vd = _safe_float(r_row.valid_duration_s)
                            if not np.isfinite(rep_vd) or abs(rep_vd - exp_r) > 0.05:
                                bad_vd_msgs.append(
                                    f"{rid}/{getattr(r_row, ent_col)}/{getattr(r_row, win_col)}: "
                                    f"reported valid_duration_s={rep_vd:.3f}s vs locked expected response duration {exp_r:.3f}s"
                                )
                            if "total_valid_duration_s" in cols:
                                rep_tot = _safe_float(getattr(r_row, "total_valid_duration_s"))
                                if not np.isfinite(rep_tot) or abs(rep_tot - exp_tot) > 0.05:
                                    bad_vd_msgs.append(f"{rid}/{uk}/{getattr(r_row, win_col)}: total_valid_duration_s={rep_tot:.3f}s vs {exp_tot:.3f}s")
                            if "baseline_valid_duration_s" in cols:
                                rep_b = _safe_float(getattr(r_row, "baseline_valid_duration_s"))
                                if not np.isfinite(rep_b) or abs(rep_b - exp_b) > 0.05:
                                    bad_vd_msgs.append(f"{rid}/{uk}/{getattr(r_row, win_col)}: baseline_valid_duration_s={rep_b:.3f}s vs {exp_b:.3f}s")
                            if "response_valid_duration_s" in cols:
                                rep_r = _safe_float(getattr(r_row, "response_valid_duration_s"))
                                if not np.isfinite(rep_r) or abs(rep_r - exp_r) > 0.05:
                                    bad_vd_msgs.append(f"{rid}/{uk}/{getattr(r_row, win_col)}: response_valid_duration_s={rep_r:.3f}s vs {exp_r:.3f}s")
                            if "n_spikes" in cols and "firing_rate_hz" in cols and exp_r > 0.0:
                                rep_fr_chk = _safe_float(getattr(r_row, "firing_rate_hz"))
                                rep_cnt_chk = _safe_float(getattr(r_row, "n_spikes"))
                                if np.isfinite(rep_fr_chk) and np.isfinite(rep_vd) and rep_vd > 0.0:
                                    if not np.isfinite(rep_cnt_chk) or not np.isclose(rep_fr_chk, rep_cnt_chk / rep_vd, rtol=1e-4, atol=1e-5):
                                        bad_rate_msgs.append(
                                            f"{rid}/{uk}/{getattr(r_row, win_col)}: firing_rate_hz={rep_fr_chk:.4f} != n_spikes/valid_duration_s={rep_cnt_chk / rep_vd:.4f}"
                                        )
                            if uk is not None and uk in trains_by_rec.get(rid, {}):
                                sp = trains_by_rec[rid][uk]
                                if "response_rate_hz" in cols and exp_r > 0.0:
                                    rep_rr = _safe_float(getattr(r_row, "response_rate_hz"))
                                    if np.isfinite(rep_rr):
                                        ec = int(np.count_nonzero(mask_times_to_intervals(sp, r_spans))) if (r_spans and sp.size) else 0
                                        if not np.isclose(rep_rr, ec / exp_r, rtol=1e-3, atol=1e-4):
                                            bad_rate_msgs.append(f"{rid}/{uk}/{getattr(r_row, win_col)}: response_rate_hz={rep_rr:.4f} vs locked {ec / exp_r:.4f}")
                                if "baseline_rate_hz" in cols and exp_b > 0.0:
                                    rep_br = _safe_float(getattr(r_row, "baseline_rate_hz"))
                                    if np.isfinite(rep_br):
                                        ec = int(np.count_nonzero(mask_times_to_intervals(sp, b_spans))) if (b_spans and sp.size) else 0
                                        if not np.isclose(rep_br, ec / exp_b, rtol=1e-3, atol=1e-4):
                                            bad_rate_msgs.append(f"{rid}/{uk}/{getattr(r_row, win_col)}: baseline_rate_hz={rep_br:.4f} vs locked {ec / exp_b:.4f}")
                                if "firing_rate_hz" in cols and "response_rate_hz" in cols:
                                    rep_fr = _safe_float(getattr(r_row, "firing_rate_hz"))
                                    rep_rr = _safe_float(getattr(r_row, "response_rate_hz"))
                                    if np.isfinite(rep_fr) and np.isfinite(rep_rr) and not np.isclose(rep_fr, rep_rr, rtol=1e-4, atol=1e-5):
                                        bad_rate_msgs.append(f"{rid}/{uk}/{getattr(r_row, win_col)}: firing_rate_hz={rep_fr:.4f} != response_rate_hz={rep_rr:.4f}")
                        elif {"baseline_start_s", "baseline_stop_s", "response_start_s", "response_stop_s"} <= cols:
                            bad_vd_msgs.append(
                                f"{rid}/{getattr(r_row, ent_col)}/{getattr(r_row, win_col)}: "
                                "non-finite or non-increasing baseline/response window bounds"
                            )
                        if len(bad_vd_msgs) >= 5 and len(bad_rate_msgs) >= 5:
                            break
                    if win_attr_errs:
                        issues.append(
                            _issue(
                                "EVENT_ATTRIBUTION_MISMATCH",
                                tbl,
                                "Event analysis windows disagree with locked bundle.events + run_manifest.json: " + "; ".join(win_attr_errs),
                            )
                        )
                else:
                    if "declared_duration_s" in cols:
                        decl = pd.to_numeric(df["declared_duration_s"], errors="coerce")
                        if (vd > decl + 1e-6).any():
                            bad_vd_msgs.append("valid_duration_s exceeds declared_duration_s")
                    if {"n_spikes", "firing_rate_hz"} <= cols:
                        cnts = pd.to_numeric(df["n_spikes"], errors="coerce").to_numpy(float)
                        frs = pd.to_numeric(df["firing_rate_hz"], errors="coerce").to_numpy(float)
                        vds = vd.to_numpy(float)
                        chk = np.isfinite(frs) & np.isfinite(cnts) & (vds > 0.0)
                        if np.any(chk) and not np.allclose(frs[chk], cnts[chk] / vds[chk], rtol=1e-4, atol=1e-5):
                            bad_rate_msgs.append("firing_rate_hz disagrees with n_spikes / valid_duration_s")

                if bad_vd_msgs:
                    issues.append(
                        _issue(
                            "INVALID_VALID_DURATION_MISMATCH",
                            tbl,
                            "Reported valid_duration_s disagrees with locked ExposureClock: " + "; ".join(bad_vd_msgs[:5]),
                        )
                    )
                if bad_rate_msgs:
                    issues.append(
                        _issue(
                            "RATE_ARITHMETIC_MISMATCH",
                            tbl,
                            "Reported firing rate disagrees with spike counts / locked ExposureClock: " + "; ".join(bad_rate_msgs[:5]),
                        )
                    )

            # Derive expected retained event_ids and authoritative trial_index per recording from locked bundle.events + overlap rules
            expected_events_by_rec: dict[str, set[str]] | None = None
            expected_trial_idx_by_rec_ev: dict[tuple[str, str], int] = {}
            if win_col == "event_id" and not bundle.events.empty:
                target_ev_name = manifest_cfg.get("event_name")
                if not target_ev_name and "event_name" in cols:
                    uniq_ev_names = sorted({str(x).strip() for x in df["event_name"].dropna().tolist() if str(x).strip()})
                    if len(uniq_ev_names) == 1:
                        target_ev_name = uniq_ev_names[0]
                b0_c = _safe_float(manifest_cfg.get("baseline_start_s"))
                b1_c = _safe_float(manifest_cfg.get("baseline_stop_s"))
                r0_c = _safe_float(manifest_cfg.get("response_start_s"))
                r1_c = _safe_float(manifest_cfg.get("response_stop_s"))
                if any(not np.isfinite(v) for v in (b0_c, b1_c, r0_c, r1_c)) and {
                    "event_time_s", "baseline_start_s", "baseline_stop_s", "response_start_s", "response_stop_s"
                } <= cols:
                    r0_probe = df.iloc[0]
                    t0_p = _safe_float(r0_probe["event_time_s"])
                    if np.isfinite(t0_p):
                        b0_c = _safe_float(r0_probe["baseline_start_s"]) - t0_p
                        b1_c = _safe_float(r0_probe["baseline_stop_s"]) - t0_p
                        r0_c = _safe_float(r0_probe["response_start_s"]) - t0_p
                        r1_c = _safe_float(r0_probe["response_stop_s"]) - t0_p
                ov_pol = str(manifest_cfg.get("overlap_policy", "exclude"))
                if requested_events and all(v is not None for v in (b0_m,b1_m,r0_m,r1_m)):
                    expected_events_by_rec = {rid:{eid for eid,_ in entries} for rid,entries in protocol_retained_events_by_rec.items()}
                    expected_trial_idx_by_rec_ev = {(rid,eid):ti for rid,entries in protocol_retained_events_by_rec.items() for eid,ti in entries}
                elif target_ev_name and all(np.isfinite(v) for v in (b0_c, b1_c, r0_c, r1_c)):
                    expected_events_by_rec = {}
                    for rid_k, clk_k in clocks_by_rec.items():
                        try:
                            ret_k, _ = EventEpochEngine(clk_k, overlap_policy=ov_pol).audit_event_overlaps(
                                bundle.events,
                                event_name=str(target_ev_name),
                                baseline_start_s=float(b0_c),
                                baseline_stop_s=float(b1_c),
                                response_start_s=float(r0_c),
                                response_stop_s=float(r1_c), check_cross_event_names=cross_events,
                            )
                            expected_events_by_rec[rid_k] = set(ret_k["event_id"].astype(str).str.strip())
                            for er_k in ret_k.itertuples(index=False):
                                expected_trial_idx_by_rec_ev[(rid_k, str(er_k.event_id).strip())] = int(er_k.trial_index)
                        except Exception:
                            pass
                elif target_ev_name and {"recording_id", "event_id", "event_name"} <= set(bundle.events.columns):
                    expected_events_by_rec = {}
                    sub_ev_b = bundle.events.loc[bundle.events["event_name"].astype(str).str.strip() == str(target_ev_name).strip()]
                    for rid_k in clocks_by_rec:
                        rec_sub_ev = sub_ev_b.loc[sub_ev_b["recording_id"].astype(str).str.strip() == rid_k].sort_values("event_time_s")
                        expected_events_by_rec[rid_k] = set(rec_sub_ev["event_id"].astype(str).str.strip())
                        for ti_k, er_k in enumerate(rec_sub_ev.itertuples(index=False)):
                            expected_trial_idx_by_rec_ev[(rid_k, str(er_k.event_id).strip())] = ti_k

            if expected_trial_idx_by_rec_ev and ("trial_index" in cols or "trial_label" in cols):
                ord_errs: list[str] = []
                for r_row in df.itertuples(index=False):
                    key_ev = (str(r_row.recording_id).strip(), str(getattr(r_row, win_col)).strip())
                    if key_ev in expected_trial_idx_by_rec_ev:
                        exp_ti = expected_trial_idx_by_rec_ev[key_ev]
                        if "trial_index" in cols:
                            rep_ti = _coerce_exact_int(getattr(r_row, "trial_index"))
                            if rep_ti is None or rep_ti != exp_ti:
                                ord_errs.append(f"{key_ev}: trial_index={getattr(r_row, 'trial_index')!r} != expected {exp_ti}")
                        elif "trial_label" in cols and str(getattr(r_row, "trial_label")).strip() != f"trial_{exp_ti + 1:02d}":
                            ord_errs.append(f"{key_ev}: trial_label={getattr(r_row, 'trial_label')!r} != expected 'trial_{exp_ti + 1:02d}'")
                        if len(ord_errs) >= 5:
                            break
                if ord_errs:
                    issues.append(
                        _issue("EVENT_ATTRIBUTION_MISMATCH", tbl, "Trial ordering disagrees with locked bundle.events: " + "; ".join(ord_errs))
                    )

            if expected_events_by_rec is not None:
                obs_recs_ev = set(df["recording_id"].astype(str).str.strip())
                for rid_k, exp_eids in expected_events_by_rec.items():
                    if exp_eids and expected_units_by_rec.get(rid_k) and rid_k not in obs_recs_ev:
                        issues.append(
                            _issue(
                                "MISSING_PROTOCOL_EVENTS",
                                tbl,
                                f"Recording {rid_k!r} omitted all {len(exp_eids)} expected retained trial(s): {sorted(exp_eids)[:6]}",
                            )
                        )

            for rid, rgrp in df.groupby(df["recording_id"].astype(str), sort=False):
                obs_e = set(rgrp[ent_col].astype(str))
                obs_w = set(rgrp[win_col].astype(str))
                exp_n = len(obs_e) * len(obs_w)
                if len(rgrp) != exp_n or rgrp.duplicated([ent_col, win_col]).any():
                    issues.append(
                        _issue(
                            "INCOMPLETE_ENTITY_WINDOW_GRID",
                            tbl,
                            f"Recording {rid!r} has {len(rgrp)} rows for {len(obs_e)} {ent_col} x {len(obs_w)} {win_col} (expected {exp_n}).",
                        )
                    )
                if ent_col == "unit_key" and rid in expected_units_by_rec:
                    missing_u = sorted(expected_units_by_rec[rid] - obs_e)
                    if missing_u:
                        issues.append(
                            _issue(
                                "SILENT_UNITS_DROPPED",
                                tbl,
                                f"Recording {rid!r} dropped curated unit(s) {missing_u[:8]} (silent 0-Hz units must be retained).",
                            )
                        )
                if win_col == "window_id" and declared_sliding is not None and rid in declared_sliding:
                    miss_w = sorted(set(map(str, declared_sliding[rid])) - obs_w)
                    if miss_w:
                        issues.append(
                            _issue("MISSING_DECLARED_WINDOWS", tbl, f"Recording {rid!r} missing declared window(s): {miss_w[:6]}")
                        )
                if win_col == "event_id" and expected_events_by_rec is not None and rid in expected_events_by_rec:
                    exp_eids = expected_events_by_rec[rid]
                    miss_ev = sorted(exp_eids - obs_w)
                    extra_ev = sorted(obs_w - exp_eids)
                    if miss_ev or extra_ev:
                        issues.append(
                            _issue(
                                "MISSING_PROTOCOL_EVENTS",
                                tbl,
                                f"Recording {rid!r} event trial set mismatch vs locked bundle.events: "
                                f"missing={miss_ev[:6]}, unexpected={extra_ev[:6]}",
                            )
                        )

    # 5. Figures paired with non-empty CSV source data
    fig_dir = out / "figures"
    figs = (
        sorted(p for p in fig_dir.iterdir() if p.is_file() and p.suffix.lower() in {".png", ".svg", ".pdf"})
        if fig_dir.is_dir()
        else []
    )
    for fp in figs:
        if fp.stat().st_size == 0:
            issues.append(_issue("EMPTY_FIGURE_FILE", fp, f"Empty 0-byte figure: {fp.name}"))
    if figs and not any(p.stat().st_size > 0 for p in csv_files):
        issues.append(_issue("MISSING_SOURCE_DATA_CSV", out, "Figures exist but no non-empty .csv source tables found."))

    advanced_markers = {
        "profile_roster", "unit_profiles", "animal_group_profiles", "pair_synchrony",
        "prediction_scores", "laminar_csd", "regional_prediction", "population_path",
    }
    stems = {t.stem for t in tables}
    if manifest and (
        manifest_cmd in {"playbook:advanced_analysis", "analyze:advanced"}
        or advanced_markers.intersection(stems)
        or {"analysis_status", "session_coverage"} <= stems
        or (eff_script_path is not None and eff_script_path.name == "advanced_analysis.py")
    ):
        from .advanced import check_advanced

        try:
            check_advanced(out, bundle, manifest)
        except (ValueError, TypeError, KeyError, IndexError, OSError, AttributeError, OverflowError) as exc:
            issues.append(_issue("ADVANCED_CONTRACT", out, str(exc)))

    blocking_issues = [i for i in issues if i.get("severity", "error") != "warning"]
    return len(blocking_issues) == 0, issues


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate scientific & provenance exit contracts on custom EphysFlow outputs.")
    parser.add_argument("output_dir", help="Custom downstream output directory to validate")
    parser.add_argument("--bundle", required=True, help="Path to locked project derivatives/ directory")
    parser.add_argument("--script", default=None, help="Optional Python script path for static Zero-Fork AST audit")
    parser.add_argument(
        "--require-script",
        action="store_true",
        default=False,
        help="Fail closed if a non-builtin analysis omits --script and run_manifest.json extra['script_path'].",
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON report")
    args = parser.parse_args(argv)

    ok, all_findings = validate_custom_analysis_dir(
        args.output_dir, args.bundle, script_path=args.script, require_script=args.require_script
    )
    errors = [i for i in all_findings if i.get("severity", "error") != "warning"]
    warnings_list = [i for i in all_findings if i.get("severity") == "warning"]
    payload = {
        "valid": ok,
        "output_dir": str(Path(args.output_dir).expanduser().resolve()),
        "bundle_derivatives": str(Path(args.bundle).expanduser().resolve()),
        "n_issues": len(errors),
        "n_warnings": len(warnings_list),
        "issues": errors,
        "warnings": warnings_list,
    }
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        if ok and not warnings_list:
            print(f"[PASS] Custom analysis passed all exit contracts: {payload['output_dir']}")
        elif ok:
            print(
                f"[PASS WITH CAUTION] Custom analysis passed exit contracts with {len(warnings_list)} caution warning(s): "
                f"{payload['output_dir']}"
            )
            for item in warnings_list:
                print(f"  - [CAUTION/{item['code']}] {item['path']}: {item['message']}")
        else:
            print(f"[FAIL] Custom analysis failed {len(errors)} exit contract(s): {payload['output_dir']}")
            for item in errors:
                print(f"  - [{item['code']}] {item['path']}: {item['message']}")
            for item in warnings_list:
                print(f"  - [CAUTION/{item['code']}] {item['path']}: {item['message']}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
