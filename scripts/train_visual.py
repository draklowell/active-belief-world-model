import argparse
import logging
import sys
from pathlib import Path

from training.config import VisualTrainingConfig, load_visual_config
from training.images import load_rgb_image, prepare_edit_pair
from training.selection import select_visual_split
from world_models.cuwm import render_image_edit_prompt

logger = logging.getLogger(__name__)


def check_visual_config(config: VisualTrainingConfig) -> None:
    """Validate data selection, screenshot geometry, and prompts without model weights or CUDA.

    Args:
        config: Visual training configuration.
    """
    samples = {}
    for split in ("train", "validation"):
        samples[split], counts = select_visual_split(config, split)
        logger.info("Selected %s transitions: %s", split, counts)
        if samples[split].is_empty():
            raise ValueError(f"The {split} selection is empty.")
    record = samples["train"].row(0, named=True)
    current, _, content_size = prepare_edit_pair(
        load_rgb_image(config.data.image_root / record["current_screenshot"]),
        load_rgb_image(config.data.image_root / record["next_screenshot"]),
        config.model.max_size,
        config.model.padding_multiple,
    )
    logger.info(
        "Sample %s: content %s padded to %s; instruction:\n%s",
        record["sample_id"],
        content_size,
        current.size,
        render_image_edit_prompt(config.model.prompt_set, record["text_description"]),
    )


def main() -> None:
    """Fine-tune the CUWM visual realization model with LoRA, or check its inputs."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
        stream=sys.stdout,
        force=True,
    )
    parser = argparse.ArgumentParser(description="Train Mage-Flow-Edit LoRA adapters for CUWM.")
    parser.add_argument("--config", type=Path, default=Path("config/training/visual.toml"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check-config",
        action="store_true",
        help="Validate configuration, data selection, and prompts without loading the model.",
    )
    mode.add_argument(
        "--resume", action="store_true", help="Continue the configured run from its checkpoint."
    )
    args = parser.parse_args()
    config = load_visual_config(args.config)
    check_visual_config(config)
    if args.check_config:
        return
    from training.visual import train_visual_model

    adapter_dir = train_visual_model(config, args.resume)
    logger.info("Saved the final adapter to %s", adapter_dir)


if __name__ == "__main__":
    main()
