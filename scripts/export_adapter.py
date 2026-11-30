import argparse
import logging
import sys
from pathlib import Path

from training.config import load_textual_config, load_visual_config

logger = logging.getLogger(__name__)


def main() -> None:
    """Export a trained CUWM adapter for inference as an explicit, separate operation.

    Each stage imports only its own training dependencies, so the textual and visual
    environments stay independent.
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
        stream=sys.stdout,
        force=True,
    )
    parser = argparse.ArgumentParser(description="Export trained CUWM LoRA adapters.")
    stages = parser.add_subparsers(dest="stage", required=True)
    textual = stages.add_parser("textual", help="Merge a Qwen3-VL adapter into the base model.")
    textual.add_argument("--config", type=Path, default=Path("config/training/textual.toml"))
    textual.add_argument("--adapter", type=Path, required=True)
    textual.add_argument("--merged-dir", type=Path, required=True)
    visual = stages.add_parser("visual", help="Convert or merge a Mage-Flow-Edit adapter.")
    visual.add_argument("--config", type=Path, default=Path("config/training/visual.toml"))
    visual.add_argument("--adapter", type=Path, required=True)
    visual.add_argument("--sdcpp-lora", type=Path, help="stable-diffusion.cpp LoRA file to write.")
    visual.add_argument("--merged-dir", type=Path, help="Merged Mage-Flow repository to write.")
    args = parser.parse_args()
    if args.stage == "textual":
        from training.textual import merge_textual_adapter

        merge_textual_adapter(load_textual_config(args.config), args.adapter, args.merged_dir)
        logger.info("Wrote the merged textual model to %s", args.merged_dir)
        return
    if args.sdcpp_lora is None and args.merged_dir is None:
        visual.error("Pass --sdcpp-lora, --merged-dir, or both.")
    from training.visual import export_sdcpp_lora, merge_visual_adapter

    if args.sdcpp_lora is not None:
        modules = export_sdcpp_lora(args.adapter, args.sdcpp_lora)
        logger.info("Wrote %d adapted modules to %s", modules, args.sdcpp_lora)
    if args.merged_dir is not None:
        merge_visual_adapter(load_visual_config(args.config), args.adapter, args.merged_dir)
        logger.info("Wrote the merged visual model to %s", args.merged_dir)


if __name__ == "__main__":
    main()
