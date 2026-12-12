import argparse
import logging
import sys
from pathlib import Path

from training.beliefs import condition_on_beliefs
from training.config import TextualTrainingConfig, load_textual_config
from training.selection import select_textual_split
from training.transition_text import build_transition_messages

logger = logging.getLogger(__name__)


def check_textual_config(config: TextualTrainingConfig) -> None:
    """Validate data selection and prompt rendering without model weights or CUDA.

    With belief conditioning, every selected sample must have a belief record, and the logged
    prompt includes b_t when a training sample keeps a nonempty one.

    Args:
        config: Textual training configuration.
    """
    samples = {}
    for split in ("train", "validation"):
        samples[split], counts = select_textual_split(config, split)
        logger.info("Selected %s transitions: %s", split, counts)
        if samples[split].is_empty():
            raise ValueError(f"The {split} selection is empty.")
    if config.belief is not None:
        samples["train"], samples["validation"], belief_metadata = condition_on_beliefs(
            config.belief, samples["train"], samples["validation"], config.runtime.seed
        )
        logger.info("Belief conditioning: %s", belief_metadata)
    record = next(
        (row for row in samples["train"].iter_rows(named=True) if row.get("belief")),
        samples["train"].row(0, named=True),
    )
    screenshot = config.data.image_root / record["current_screenshot"]
    if not screenshot.is_file():
        raise FileNotFoundError(f"Screenshot {screenshot} does not exist; check image_root.")
    prompt = build_transition_messages(record, config.model.prompt_set)[1]["content"][1]["text"]
    logger.info("Rendered prompt of %s:\n%s", record["sample_id"], prompt)


def main() -> None:
    """Fine-tune the CUWM textual transition model with LoRA, or check its inputs."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
        stream=sys.stdout,
        force=True,
    )
    parser = argparse.ArgumentParser(description="Train Qwen3-VL LoRA adapters for CUWM.")
    parser.add_argument("--config", type=Path, default=Path("config/training/textual.toml"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check-config",
        action="store_true",
        help="Validate configuration, data selection, and prompts without loading the model.",
    )
    mode.add_argument(
        "--check-data",
        action="store_true",
        help="Measure token lengths of all selected examples with the processor only.",
    )
    mode.add_argument(
        "--resume", action="store_true", help="Continue the configured run from its checkpoint."
    )
    mode.add_argument("--smoke", action="store_true", help="Run a bounded LoRA and export test.")
    mode.add_argument("--profile", action="store_true", help="Profile five optimizer updates.")
    mode.add_argument(
        "--overfit", action="store_true", help="Check learning on four train samples."
    )
    parser.add_argument(
        "--resume-smoke", action="store_true", help="Resume a previously interrupted smoke run."
    )
    parser.add_argument(
        "--stop-after-step", type=int, choices=[1, 2, 3], help="Interrupt a smoke run at this step."
    )
    args = parser.parse_args()
    config = load_textual_config(args.config)
    check_textual_config(config)
    if args.check_config:
        return
    from training.textual import (
        build_textual_probe_config,
        scan_sequence_lengths,
        train_textual_model,
    )

    if args.check_data:
        lengths = scan_sequence_lengths(config)
        path = config.output.output_dir / f"{config.output.run_name}_sequence_lengths.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        lengths.write_parquet(path)
        too_long = lengths.filter(lengths["tokens"] > config.model.max_sequence_length)
        logger.info(
            "Token lengths%s: max %d, 99th percentile %d, %d examples above %d; saved to %s",
            " with b_t on every example" if config.belief is not None else "",
            lengths["tokens"].max(),
            lengths["tokens"].quantile(0.99),
            too_long.height,
            config.model.max_sequence_length,
            path,
        )
        if not too_long.is_empty():
            logger.warning(
                "Training fails on these %d examples longer than max_sequence_length %d; b_t "
                "is never truncated, so raise the limit, lower max_pixels, or shorten the "
                "beliefs: %s",
                too_long.height,
                config.model.max_sequence_length,
                ", ".join(f"{row['split']}:{row['sample_id']}" for row in too_long.to_dicts()),
            )
        return
    run_mode = next(
        (name for name in ("smoke", "profile", "overfit") if getattr(args, name)), "train"
    )
    if (args.resume_smoke or args.stop_after_step is not None) and run_mode != "smoke":
        parser.error("--resume-smoke and --stop-after-step require --smoke.")
    if run_mode != "train":
        config = build_textual_probe_config(config, run_mode)
    adapter_dir = train_textual_model(
        config, args.resume or args.resume_smoke, run_mode, args.stop_after_step
    )
    logger.info("Saved the final adapter to %s", adapter_dir)


if __name__ == "__main__":
    main()
