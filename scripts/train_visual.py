import argparse
import json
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
    parser = argparse.ArgumentParser(description="Train FLUX.2-klein paired edit LoRA for CUWM.")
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
    mode.add_argument(
        "--preflight", action="store_true", help="Verify CUDA and persistent storage."
    )
    mode.add_argument(
        "--smoke", action="store_true", help="Run two updates and reload the adapter."
    )
    mode.add_argument(
        "--profile", action="store_true", help="Profile a bounded run at full training settings."
    )
    parser.add_argument(
        "--profile-steps", type=int, default=5, help="Optimizer updates for a profiling run."
    )
    parser.add_argument(
        "--stop-after-step", type=int, choices=(1,), help="Stop the two-step smoke run early."
    )
    parser.add_argument("--resume-smoke", action="store_true", help="Resume a stopped smoke run.")
    args = parser.parse_args()
    if (args.resume_smoke or args.stop_after_step is not None) and not args.smoke:
        parser.error("--stop-after-step and --resume-smoke require --smoke.")
    config = load_visual_config(args.config)
    check_visual_config(config)
    if args.check_config:
        return
    if args.preflight:
        from training.runtime import check_persistent_storage, require_cuda

        logger.info(
            "Visual preflight: %s",
            json.dumps(
                require_cuda(config.runtime.precision)
                | {"storage": check_persistent_storage(config.output.persistent_dir)}
            ),
        )
        return
    from training.visual import evaluate_visual_model, train_visual_model

    run_mode = "train"
    if args.smoke or args.profile:
        run_mode = "smoke" if args.smoke else "profile"
        if args.profile and args.profile_steps <= config.runtime.profile_warmup_steps:
            parser.error("--profile-steps must exceed runtime.profile_warmup_steps.")
        maximum_steps = 2 if args.smoke else args.profile_steps
        settings = config.model_dump(mode="python")
        settings["output"].update(
            run_name=f"{config.output.run_name}-{run_mode}",
            logging_steps=1,
            save_steps=maximum_steps,
        )
        settings["optimization"].update(max_steps=maximum_steps, epochs=1)
        if args.smoke:
            settings["optimization"]["gradient_accumulation_steps"] = 1
            settings["evaluation"]["validation_sigmas"] = [0.5]
        settings["evaluation"].update(
            eval_steps=maximum_steps,
            max_eval_samples=min(config.evaluation.max_eval_samples or 4, 4),
            generation_samples=1,
        )
        config = VisualTrainingConfig.model_validate(settings)

    adapter_dir = train_visual_model(
        config, args.resume or args.resume_smoke, run_mode, args.stop_after_step
    )
    if not args.profile and args.stop_after_step is None and config.evaluation.generation_samples:
        from training.persistence import publish_run_artifacts

        run_dir = adapter_dir.parent
        evaluate_visual_model(
            config,
            adapter_dir,
            run_dir / "validation",
            should_compare_frozen=args.smoke,
            limit=config.evaluation.generation_samples,
        )
        publish_run_artifacts(run_dir, config.output)
    logger.info("Saved the final adapter to %s", adapter_dir)


if __name__ == "__main__":
    main()
