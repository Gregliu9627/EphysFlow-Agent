"""Read-only Neuropixels audit of locked SUA rosters. Prints a JSON report to stdout."""

import argparse
import json

from ephysflow.downstream import load_canonical_bundle
from ephysflow.downstream.quality import reviewed_overlaps


def audit(bundle):
    records = []
    for rid in bundle.recording_ids:
        entry = bundle.entry(rid)
        policy = entry.get("quality_policy") or {}
        if policy.get("profile") != "neuropixels":
            continue
        units = bundle.curated_units(rid)
        pairs = reviewed_overlaps(bundle, rid)
        screen = entry.get("split_screen") or {}
        records.append(
            dict(
                recording_id=rid,
                scope=entry.get("unit_scope"),
                policy=policy,
                n_retained=len(units),
                grades=units.quality_grade.value_counts().to_dict()
                if "quality_grade" in units
                else None,
                n_overlap_pairs=len(pairs),
                split_screen_status=(
                    "reviewed"
                    if screen.get("rounds")
                    else "screened"
                    if screen
                    else "unavailable"
                ),
                n_split_candidates=screen.get("n_candidates"),
                pair_review_rounds=screen.get("rounds"),
                n_merged_pairs=screen.get("n_merge"),
                n_separate_pairs=screen.get("n_separate"),
                pairs=pairs.to_dict("records"),
            )
        )
    return dict(
        coverage="Overlap checks use retained units only. Split counts cover pre-scope review rounds. "
        "For unavailable counts, run ephys split-review on the source project.",
        recordings=records,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--derivatives", required=True)
    args = parser.parse_args()
    result = audit(load_canonical_bundle(args.derivatives, verify_hashes=True))
    if not result["recordings"]:
        parser.error("No locked Neuropixels recording found")
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
