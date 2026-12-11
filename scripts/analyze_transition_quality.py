import argparse
import json
import logging
import sys
from pathlib import Path

from transition_eval.analysis import analyze_judgments
from transition_eval.config import load_transition_eval_config
from transition_eval.endpoint import read_jsonl
from transition_eval.stages import (
    BELIEFS_FILE,
    JUDGMENTS_FILE,
    PREDICTIONS_FILE,
    build_run_name,
    load_items,
)

logger = logging.getLogger(__name__)


def main() -> None:
    """Score the E1 conditions with clustered bootstrap intervals, paired tests and controls."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
        stream=sys.stdout,
        force=True,
    )
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/transition-quality.toml"))
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--limit", type=int, help="Analyze only this many seeded items.")
    parser.add_argument("--run-dir", type=Path, help="Directory holding the stage outputs.")
    parser.add_argument("--output-dir", type=Path, help="Directory receiving the analysis.")
    args = parser.parse_args()
    config = load_transition_eval_config(args.config)
    run_dir = args.run_dir or config.output_dir / build_run_name(args.split, args.limit)
    items, _, _, _ = load_items(config, args.split, args.limit)
    summary = analyze_judgments(
        items,
        read_jsonl(run_dir / PREDICTIONS_FILE),
        read_jsonl(run_dir / JUDGMENTS_FILE),
        read_jsonl(run_dir / BELIEFS_FILE),
        config.bootstrap_resamples,
        config.seed,
        config.late_step_threshold,
        args.output_dir or run_dir / "analysis",
    )
    logger.info("Paired differences: %s", json.dumps(summary["paired_differences"], indent=2))


if __name__ == "__main__":
    main()
