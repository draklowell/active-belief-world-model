import argparse
import json
import logging
import sys
from pathlib import Path

from training.config import load_visual_config
from training.visual import evaluate_visual_model

logger = logging.getLogger(__name__)


def main() -> None:
    """Render a fixed validation subset with a FLUX.2-klein adapter."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
        stream=sys.stdout,
        force=True,
    )
    parser = argparse.ArgumentParser(description="Evaluate the CUWM visual realization model.")
    parser.add_argument("--config", type=Path, default=Path("config/training/visual.toml"))
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--compare-frozen",
        action="store_true",
        help="Repeat the first validation edit with LoRA disabled at the same seed.",
    )
    args = parser.parse_args()
    config = load_visual_config(args.config)
    summary = evaluate_visual_model(config, args.adapter, args.output_dir, args.compare_frozen)
    logger.info("Summary: %s", json.dumps(summary["metrics"]))


if __name__ == "__main__":
    main()
