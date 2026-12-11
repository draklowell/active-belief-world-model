import argparse
import logging
import sys
from pathlib import Path

from training.handoff import export_stage, prepare_handoff

logger = logging.getLogger(__name__)


def main() -> None:
    """Export inference artifacts without starting training or loading a model."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
        stream=sys.stdout,
        force=True,
    )
    parser = argparse.ArgumentParser(description="Export CUWM adapters for inference.")
    stages = parser.add_subparsers(dest="stage", required=True)
    for stage in ("textual", "visual"):
        export = stages.add_parser(stage)
        export.add_argument("--run-dir", type=Path, required=True)
        export.add_argument("--output-dir", type=Path, required=True)
    handoff = stages.add_parser("handoff")
    handoff.add_argument("--textual", type=Path, required=True)
    handoff.add_argument("--visual", type=Path, required=True)
    handoff.add_argument("--output-dir", type=Path, required=True)
    handoff.add_argument("--serving-root", type=Path, required=True)
    handoff.add_argument("--final", action="store_true", help="Select final adapters for serving.")
    merge = stages.add_parser("merge-textual", help="Write an optional merged Qwen3-VL model.")
    merge.add_argument("--config", type=Path, default=Path("config/training/textual.toml"))
    merge.add_argument("--adapter", type=Path, required=True)
    merge.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.stage == "handoff":
        prepare_handoff(
            args.textual, args.visual, args.output_dir, args.serving_root, not args.final
        )
    elif args.stage == "merge-textual":
        from training.config import load_textual_config
        from training.textual import merge_textual_adapter

        merge_textual_adapter(load_textual_config(args.config), args.adapter, args.output_dir)
    else:
        export_stage(args.run_dir, args.output_dir, args.stage)
    logger.info("Wrote inference artifacts to %s", args.output_dir)


if __name__ == "__main__":
    main()
