"""Run advanced analyses against one reviewed, locked EphysFlow bundle."""

import argparse
import json
from pathlib import Path

from ephysflow.downstream.advanced import run_advanced


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["derivatives", "output-dir"]:
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--tier", choices=["all", "p0", "p1", "p2"], default="all")
    for name in ["event-name", "compare-event", "activity-phase", "targets"]:
        parser.add_argument("--" + name)
    for key, value in [("baseline-start", -0.2), ("baseline-stop", 0.0), ("post", 0.2), ("bin", 0.025)]:
        parser.add_argument("--" + key + "-sec", dest=key.replace("-", "_") + "_s", type=float, default=value)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument(
        "--min-spikes", type=int, default=50, help="Minimum per recording half for activity clustering"
    )
    parser.add_argument(
        "--min-trials", type=int, default=4, help="Minimum per odd/even split for response clustering"
    )
    parser.add_argument(
        "--csd-axis",
        choices=["x_um", "y_um"],
        help="Enable relative CSD only after confirming physical laminar orientation",
    )
    parser.add_argument("--continuous", action="store_true", help="Regress numeric target labels")
    parser.add_argument("--umap", action="store_true", help="Optional visualization only")
    print(json.dumps(run_advanced(**vars(parser.parse_args()), script_path=Path(__file__)), indent=2))


if __name__ == "__main__":
    main()
