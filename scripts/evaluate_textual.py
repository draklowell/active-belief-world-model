import argparse
import json
import logging
import sys
from pathlib import Path

from training.config import load_textual_config
from training.textual import evaluate_textual_model

logger = logging.getLogger(__name__)


def main() -> None:
    """Generate and score transitions of a fixed subset with a trained adapter or the base model."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
        stream=sys.stdout,
        force=True,
    )
    parser = argparse.ArgumentParser(description="Evaluate the CUWM textual transition model.")
    parser.add_argument("--config", type=Path, default=Path("config/training/textual.toml"))
    parser.add_argument(
        "--adapter", type=Path, help="Adapter directory; omit to evaluate the base model."
    )
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--with-belief",
        action="store_true",
        help="Include b_t from the configured belief export in every prompt.",
    )
    args = parser.parse_args()
    summary = evaluate_textual_model(
        load_textual_config(args.config),
        args.adapter,
        args.split,
        args.output_dir,
        args.with_belief,
    )
    logger.info("Summary: %s", json.dumps(summary["metrics"]))


if __name__ == "__main__":
    main()
