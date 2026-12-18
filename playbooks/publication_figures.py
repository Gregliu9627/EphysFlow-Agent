"""Draw prespecified single-unit examples and aligned event populations from a verified bundle."""

from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd
from ephysflow.downstream import (
    CustomAnalysisWriter,
    EventEpochEngine,
    ExposureClock,
    SubjectInferenceEngine,
    load_canonical_bundle,
    publication,
)


def run(
    derivatives,
    output_dir,
    *,
    event_name,
    compare_event=None,
    preset="all",
    example_unit=(),
    pre_s=0.25,
    post_s=0.35,
    baseline_start_s=-0.2,
    baseline_stop_s=0.0,
    response_start_s=0.0,
    response_stop_s=0.2,
    bin_s=0.025,
):
    bundle = load_canonical_bundle(derivatives, verify_hashes=True)
    events = [event_name] + ([compare_event] if compare_event else [])
    if len(set(events)) != len(events) or not set(events) <= set(
        bundle.events.event_name
    ):
        raise ValueError(
            "Choose distinct event names present in the locked event table."
        )
    if preset not in ("all", "examples", "population"):
        raise ValueError("Invalid event preset")
    if example_unit and preset == "population":
        raise ValueError("Example keys require the examples preset.")
    win = (baseline_start_s, baseline_stop_s, response_start_s, response_stop_s)
    cfg = dict(
        pre_s=pre_s,
        post_s=post_s,
        baseline_start_s=baseline_start_s,
        baseline_stop_s=baseline_stop_s,
        response_start_s=response_start_s,
        response_stop_s=response_stop_s,
        bin_s=bin_s,
    )
    pieces = []
    for rid in bundle.recording_ids:
        trains = bundle.unit_spike_trains(rid)
        if not trains:
            continue
        units = bundle.curated_units(rid)
        masks = dict(zip(units.unit_key, units.mask_key))
        engine = EventEpochEngine(
            ExposureClock.from_bundle(bundle, rid, domain="WBC"),
            overlap_policy="exclude",
        )
        for event in events:
            measured = engine.measure_event_responses(
                trains,
                bundle.events,
                event_name=event,
                **cfg,
                mask_key_by_entity=masks,
                check_cross_event_names=True,
            )
            if not measured[0].empty:
                pieces.append(measured)
    if not pieces:
        raise ValueError("No events with locked SUA.")
    trials, summary, psth = [
        pd.concat(frames, ignore_index=True) for frames in zip(*pieces)
    ]
    if not set(events) == set(summary.event_name):
        raise ValueError("Unavailable event for this SUA cohort.")
    inf = SubjectInferenceEngine(
        bundle.recordings,
        experimental_design=bundle.experimental_design,
        minimum_n_for_test=6,
        random_seed=1729,
    )
    animals = inf.aggregate_to_inference_units(summary, label_column="event_name")
    cfg.update(
        preset=preset,
        events=events,
        example_unit=list(example_unit),
        check_cross_event_names=True,
        overlap_policy="exclude",
        scope={
            rid: bundle.entry(rid).get("unit_scope", "legacy")
            for rid in bundle.recording_ids
        },
    )
    files = []
    with CustomAnalysisWriter(
        bundle,
        output_dir,
        command="playbook:publication_figures",
        config=cfg,
        script_path=Path(__file__).resolve(),
    ) as writer:
        writer.write_table("event_trials", trials)
        writer.write_table("event_effects", summary)
        writer.write_table("event_curves", psth)
        writer.write_table("animal_effects", animals)
        writer.write_table(
            "figure_subjects", bundle.recordings[["recording_id", "animal_id", "group"]]
        )
        if preset in ("all", "examples"):
            example = publication.example_tables(
                bundle, trials, events, pre_s, post_s, example_unit
            )
            if example is None:
                raise ValueError(
                    "No locked examples covering the requested conditions."
                )
            raster, waves, selection = example
            writer.write_table("example_selection", selection)
            # Link plotted samples to the full, audited roster by a stable panel number.
            sample_keys = ["unit_key", "unit_id", "recording_id"]
            writer.write_table(
                "raster_observations", raster.drop(columns=sample_keys + ["animal_id"])
            )
            sources = [
                "example_selection",
                "raster_observations",
                "event_curves",
                "event_trials",
            ]
            if not waves.empty:
                writer.write_table(
                    "example_templates",
                    waves.drop(columns=sample_keys, errors="ignore"),
                )
                sources.append("example_templates")
            writer.set_extra(
                "example_unit_keys", list(raster.unit_key.drop_duplicates())
            )
            files += publication.save(
                writer,
                "examples",
                publication.examples,
                raster,
                waves,
                psth,
                events,
                win,
                explicit=bool(example_unit),
                sources=sources,
            )
        if preset in ("all", "population"):
            files += publication.save(
                writer,
                "population",
                publication.population,
                psth,
                summary,
                animals,
                bundle.recordings,
                events,
                win,
                sources=[
                    "event_curves",
                    "event_effects",
                    "animal_effects",
                    "figure_subjects",
                ],
            )
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("derivatives", "output-dir", "event-name"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--compare-event")
    parser.add_argument(
        "--preset", choices=["all", "population", "examples"], default="all"
    )
    parser.add_argument(
        "--example-unit",
        action="append",
        default=[],
        help="Full locked unit key, repeat at most twice",
    )
    for key, default in (
        ("pre", 0.25),
        ("post", 0.35),
        ("baseline-start", -0.2),
        ("baseline-stop", 0.0),
        ("response-start", 0.0),
        ("response-stop", 0.2),
        ("bin", 0.025),
    ):
        parser.add_argument(
            "--" + key + "-sec",
            dest=key.replace("-", "_") + "_s",
            type=float,
            default=default,
        )
    print(*run(**vars(parser.parse_args())), sep="\n")


if __name__ == "__main__":
    main()
