import argparse
import json
import logging
import sys
from pathlib import Path

import polars as pl

from experiment_log import write_json
from transition_eval.comparison import BASE_RUN, compare_runs, read_run_scores, summarize_cells
from transition_eval.config import load_transition_eval_config

logger = logging.getLogger(__name__)


def main() -> None:
    """Compare the E1-SFT cells with E1 and with each other on the same items."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
        stream=sys.stdout,
        force=True,
    )
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("config/transition-quality-sft-t2.toml")
    )
    parser.add_argument("--base", type=Path, required=True, help="Finished E1 run directory.")
    parser.add_argument("--cell", action="append", required=True, metavar="ARM=RUN_DIR")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    config = load_transition_eval_config(args.config)
    runs = {BASE_RUN: read_run_scores(args.base)} | {
        name: read_run_scores(Path(path))
        for name, _, path in (entry.partition("=") for entry in args.cell)
    }
    comparisons = compare_runs(
        runs, config.bootstrap_resamples, config.seed, config.late_step_threshold
    )
    cells = summarize_cells(
        runs, config.bootstrap_resamples, config.seed, config.late_step_threshold
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(comparisons).write_csv(args.output_dir / "compare.csv")
    pl.DataFrame(cells).write_csv(args.output_dir / "cells.csv")
    write_json(
        args.output_dir / "compare.json",
        {
            "bootstrap": {
                "resamples": config.bootstrap_resamples,
                "seed": config.seed,
                "cluster": "trajectory_id",
            },
            "runs": sorted(runs),
            "cells": cells,
            "comparisons": comparisons,
        },
    )
    logger.info("Comparisons: %s", json.dumps(comparisons, indent=2))


if __name__ == "__main__":
    main()
