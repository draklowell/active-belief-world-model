import argparse
import json
import logging
import sys
from pathlib import Path

from experiment_log import write_json
from training.config import load_visual_config
from training.visual import check_visual_split, evaluate_visual_model

logger = logging.getLogger(__name__)


def main() -> None:
    """Render a deterministic split subset with the base FLUX.2-klein model or an adapter."""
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
        "--adapter", type=Path, help="LoRA directory; omit to render the base checkpoint."
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", default="validation")
    parser.add_argument(
        "--limit", type=int, help="Items to render; defaults to evaluation.generation_samples."
    )
    parser.add_argument(
        "--compare-frozen",
        action="store_true",
        help="Repeat the first edit with LoRA disabled at the same seed.",
    )
    parser.add_argument(
        "--no-cpu-offload",
        action="store_true",
        help="Keep the whole pipeline on the GPU instead of offloading idle components.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip items already recorded in the output directory by the same evaluation.",
    )
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="Only check on CPU that every selected item of the split can be rendered.",
    )
    parser.add_argument("--expected-items", type=int, help="Required preflight item count.")
    args = parser.parse_args()
    if args.compare_frozen and args.adapter is None:
        parser.error("--compare-frozen requires --adapter.")
    config = load_visual_config(args.config)
    if args.preflight:
        report = check_visual_split(config, args.split, args.expected_items)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        write_json(args.output_dir / "preflight.json", report)
        logger.info("Preflight: %s", json.dumps(report))
        return
    summary = evaluate_visual_model(
        config,
        args.adapter,
        args.output_dir,
        should_compare_frozen=args.compare_frozen,
        split=args.split,
        limit=args.limit if args.limit is not None else config.evaluation.generation_samples,
        should_offload=not args.no_cpu_offload,
        should_resume=args.resume,
    )
    logger.info("Summary: %s", json.dumps(summary["metrics"]))


if __name__ == "__main__":
    main()
