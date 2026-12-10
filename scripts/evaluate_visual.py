import argparse
import json
import logging
import sys
from pathlib import Path

from training.config import load_visual_config
from training.visual import evaluate_visual_model

logger = logging.getLogger(__name__)


def main() -> None:
    """Render and score transitions of a fixed subset with a trained adapter or the base model."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
        stream=sys.stdout,
        force=True,
    )
    parser = argparse.ArgumentParser(description="Evaluate the CUWM visual realization model.")
    parser.add_argument("--config", type=Path, default=Path("config/training/visual.toml"))
    parser.add_argument(
        "--adapter", type=Path, help="Adapter directory; omit to evaluate the base model."
    )
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--model-id", help="Checkpoint to apply the adapter to, such as a Turbo repository."
    )
    parser.add_argument("--revision", help="Revision of --model-id.")
    parser.add_argument("--steps", type=int, help="Denoising steps; defaults to the config.")
    parser.add_argument("--cfg", type=float, help="Guidance scale; defaults to the config.")
    args = parser.parse_args()
    if (args.model_id is None) != (args.revision is None):
        parser.error("--model-id and --revision must be given together.")
    config = load_visual_config(args.config)
    model_settings = (
        config.model.model_copy(update={"model_id": args.model_id, "revision": args.revision})
        if args.model_id is not None
        else config.model
    )
    summary = evaluate_visual_model(
        config,
        args.adapter,
        args.split,
        args.output_dir,
        model_settings,
        args.steps if args.steps is not None else config.evaluation.sampling_steps,
        args.cfg if args.cfg is not None else config.evaluation.guidance_scale,
    )
    logger.info("Summary: %s", json.dumps(summary["metrics"]))


if __name__ == "__main__":
    main()
