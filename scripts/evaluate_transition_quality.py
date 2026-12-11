import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path

from experiment_log import write_json
from transition_eval.config import load_transition_eval_config
from transition_eval.stages import (
    MODEL_STAGES,
    build_run_name,
    count_requests,
    load_items,
    run_stage,
)

logger = logging.getLogger(__name__)


def main() -> None:
    """Run one stage of the E1 transition-quality evaluation of pi_theta with and without b_t."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
        stream=sys.stdout,
        force=True,
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("stage", choices=["count", *MODEL_STAGES])
    parser.add_argument("--config", type=Path, default=Path("config/transition-quality.toml"))
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--limit", type=int, help="Evaluate only this many seeded items.")
    parser.add_argument("--run-dir", type=Path, help="Stage output directory.")
    args = parser.parse_args()
    config = load_transition_eval_config(args.config)
    run_dir = args.run_dir or config.output_dir / build_run_name(args.split, args.limit)
    items, trajectories, frames, selection = load_items(config, args.split, args.limit)
    logger.info("Selected %d items of %s: %s", len(items), args.split, json.dumps(selection))
    if args.stage == "count":
        counts = count_requests(config, items, trajectories) | {"selection": selection}
        run_dir.mkdir(parents=True, exist_ok=True)
        write_json(run_dir / "requests.json", counts)
        logger.info("Requests: %s", json.dumps(counts, indent=2))
    else:
        asyncio.run(run_stage(args.stage, config, items, trajectories, frames, run_dir))


if __name__ == "__main__":
    main()
