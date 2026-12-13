import json
import logging
import math
import shutil
import time
from importlib import metadata
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl
import torch
from accelerate import Accelerator, DataLoaderConfiguration
from accelerate.tracking import GeneralTracker
from accelerate.utils import LoggerType, set_seed
from diffusers.models.transformers.transformer_flux2 import Flux2Transformer2DModel
from diffusers.optimization import get_scheduler
from diffusers.pipelines.flux2.pipeline_flux2_klein import Flux2KleinPipeline
from diffusers.schedulers.scheduling_flow_match_euler_discrete import (
    FlowMatchEulerDiscreteScheduler,
)
from peft import LoraConfig, get_peft_model_state_dict, set_peft_model_state_dict
from PIL import Image, ImageChops
from safetensors.torch import load_file, save_file
from torch import nn
from torch.utils.data import DataLoader, Dataset

from experiment_log import write_json
from training.config import LoraSettings, VisualModelSettings, VisualTrainingConfig
from training.flow_matching import flux2_edit_loss, sample_flux2_timestep
from training.images import load_rgb_image, pad_to_multiple, prepare_edit_pair, resize_within
from training.latent_cache import cache_entry_path, fingerprint_values, transition_cache_key
from training.metrics import aggregate_metrics, realization_metrics
from training.persistence import publish_checkpoint, publish_run_artifacts, restore_run
from training.runs import (
    ADAPTER_DIR,
    CHECKPOINT_PREFIX,
    CHECKPOINTS_DIR,
    METRICS_FILE,
    append_metrics,
    check_resume_compatibility,
    check_run_directory,
    describe_run,
    latest_checkpoint,
    prepare_run_directory,
    record_run_metadata,
)
from training.runtime import RunMonitor, check_persistent_storage, require_cuda
from training.selection import select_visual_split
from training.splits import order_deterministically
from world_models.cuwm import render_image_edit_prompt

logger = logging.getLogger(__name__)

ADAPTER_WEIGHTS_FILE = "adapter_model.safetensors"
DIFFUSERS_WEIGHTS_FILE = "pytorch_lora_weights.safetensors"
TRAINING_STATE_FILE = "checkpoint_complete.json"
TRAINING_METADATA_FILE = "training_metadata.json"
BEST_ADAPTER_DIR = "best_adapter"
CACHE_FORMAT = "flux2-klein-normalized-mode-bf16-v1"
REFERENCE_AREA_LIMIT = 1024 * 1024
SCREENSHOT_COLUMNS = ("current_screenshot", "next_screenshot")


def encoder_fingerprint(settings: VisualModelSettings) -> str:
    """Identify the immutable FLUX encoder, screenshot geometry, and cache representation."""
    return fingerprint_values(
        {
            "cache_format": CACHE_FORMAT,
            "checkpoint": settings.model_id,
            "vae_revision": settings.revision,
            "text_encoder_revision": settings.revision,
            "tokenizer_revision": settings.revision,
            "max_size": settings.max_size,
            "padding_multiple": settings.padding_multiple,
            "max_sequence_length": settings.max_sequence_length,
            "packages": {
                name: metadata.version(name)
                for name in ("diffusers", "transformers", "torch", "pillow")
            },
        }
    )


class EditTransitionDataset(Dataset):
    """Aligned source and target screenshots and their CUWM editing instruction."""

    def __init__(
        self,
        samples: pl.DataFrame,
        image_root: Path,
        settings: VisualModelSettings,
        cache_directory: Path | None = None,
    ) -> None:
        self.records = samples.to_dicts()
        self.image_root = image_root
        self.settings = settings
        self.cache_directory = cache_directory
        self.fingerprint = encoder_fingerprint(settings) if cache_directory is not None else None

    def __len__(self) -> int:
        return len(self.records)

    def cache_path(self, record: dict, instruction: str) -> Path | None:
        """Return the path identified by the frozen encoders, image digests, and instruction."""
        if self.cache_directory is None or self.fingerprint is None:
            return None
        return cache_entry_path(
            self.cache_directory, transition_cache_key(self.fingerprint, record, instruction)
        )

    def instruction(self, record: dict) -> str:
        """Render the same editing instruction sent by the CUWM image client."""
        return render_image_edit_prompt(self.settings.prompt_set, record["text_description"])

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        instruction = self.instruction(record)
        path = self.cache_path(record, instruction)
        item = {
            "sample_id": record["sample_id"],
            "trajectory_id": record["trajectory_id"],
            "instruction": instruction,
            "cache_path": path,
        }
        if path is not None and path.is_file():
            return item | {"encodings": load_file(path)}
        current, target, content_size = prepare_edit_pair(
            load_rgb_image(self.image_root / record["current_screenshot"]),
            load_rgb_image(self.image_root / record["next_screenshot"]),
            self.settings.max_size,
            self.settings.padding_multiple,
        )
        if current.width * current.height > REFERENCE_AREA_LIMIT:
            raise ValueError(
                f"{item['sample_id']} exceeds the FLUX.2 reference area limit after padding. "
                "Set a smaller model.max_size to preserve matching source and target geometry."
            )
        return item | {"reference": current, "target": target, "content_size": content_size}


def unwrap_single_item(items: list[dict]) -> dict:
    """Return the only transition in a micro-batch of variable-sized screenshots."""
    return items[0]


@torch.no_grad()
def encode_transition(
    pipeline: Flux2KleinPipeline, item: dict, max_sequence_length: int, device: torch.device
) -> dict[str, torch.Tensor]:
    """Encode both images with the frozen FLUX.2 VAE and the instruction with Qwen3."""
    images = [item["reference"], item["target"]]
    image_pixels = pipeline.image_processor.preprocess(
        images, height=images[0].height, width=images[0].width
    ).to(device=device, dtype=pipeline.vae.dtype)
    latent_modes = pipeline.vae.encode(image_pixels).latent_dist.mode()
    latents = pipeline._patchify_latents(latent_modes)
    mean = pipeline.vae.bn.running_mean.view(1, -1, 1, 1).float()
    variance = pipeline.vae.bn.running_var.view(1, -1, 1, 1).float()
    latents = (latents.float() - mean) / (variance + pipeline.vae.config.batch_norm_eps).sqrt()
    text, _ = pipeline.encode_prompt(
        item["instruction"], device=device, max_sequence_length=max_sequence_length
    )
    reference, target = latents.to(pipeline.vae.dtype).split(1)
    return {"reference": reference, "target": target, "text": text}


def load_encoders(settings: VisualModelSettings, device: torch.device) -> Flux2KleinPipeline:
    """Load only the frozen encoder components at the exact training revision."""
    pipeline = Flux2KleinPipeline.from_pretrained(
        settings.model_id, revision=settings.revision, transformer=None, torch_dtype=torch.bfloat16
    ).to(device)
    pipeline.vae.eval().requires_grad_(False)
    pipeline.text_encoder.eval().requires_grad_(False)
    return pipeline


def fill_latent_cache(
    datasets: list[EditTransitionDataset], settings: VisualModelSettings, device: torch.device
) -> int:
    """Resume precomputing encodings from entries whose atomic write has completed."""
    pending = []
    required_bytes = 0
    for dataset in datasets:
        for index, record in enumerate(dataset.records):
            path = dataset.cache_path(record, dataset.instruction(record))
            if path is None:
                raise ValueError("Cannot populate a visual dataset with no cache directory.")
            if path.is_file():
                continue
            pending.append((dataset, index, path))
            required_bytes += cache_sample_bytes(record, settings)
    if not pending:
        return 0
    cache_directory = pending[0][2].parent.parent
    cache_directory.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(cache_directory).free < required_bytes:
        raise OSError(
            f"FLUX.2 cache needs at least {required_bytes / 2**30:.1f} GiB of free disk space."
        )
    model = load_encoders(settings, device)
    for written, (dataset, index, path) in enumerate(pending, start=1):
        encodings = encode_transition(model, dataset[index], settings.max_sequence_length, device)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".partial")
        save_file({name: value.cpu().contiguous() for name, value in encodings.items()}, temporary)
        temporary.replace(path)
        if written % 100 == 0:
            logger.info("Cached %d FLUX.2 transitions", written)
    return len(pending)


def cache_sample_bytes(record: dict, settings: VisualModelSettings) -> int:
    """Estimate cached BF16 tensors for one Klein-4B edit pair, including file overhead."""
    width, height = record["current_width"], record["current_height"]
    scale = min(1, (settings.max_size or max(width, height)) / max(width, height))
    align = settings.padding_multiple
    padded_width = math.ceil(width * scale / align) * align
    padded_height = math.ceil(height * scale / align) * align
    latent_tokens = (padded_width // 16) * (padded_height // 16)
    return 2 * (2 * latent_tokens * 128 + settings.max_sequence_length * 7680) + 4096


def load_encodings(
    pipeline: Flux2KleinPipeline | None,
    item: dict,
    settings: VisualModelSettings,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Move a cached encoding to CUDA or encode the transition with the loaded components."""
    if "encodings" in item:
        return {name: value.to(device) for name, value in item["encodings"].items()}
    if pipeline is None:
        raise FileNotFoundError(f"Missing visual cache entry for {item['sample_id']}.")
    return encode_transition(pipeline, item, settings.max_sequence_length, device)


def add_visual_lora(transformer: Flux2Transformer2DModel, settings: LoraSettings) -> LoraConfig:
    """Attach Gaussian-initialized float32 LoRA weights to the FLUX.2 attention projections."""
    transformer.requires_grad_(False)
    lora_config = LoraConfig(
        r=settings.rank,
        lora_alpha=settings.alpha,
        lora_dropout=settings.dropout,
        target_modules=settings.target_modules,
        init_lora_weights="gaussian",
        bias="none",
    )
    transformer.add_adapter(lora_config)
    for parameter in transformer.parameters():
        if parameter.requires_grad:
            parameter.data = parameter.data.float()
    return lora_config


def save_visual_adapter(
    transformer: nn.Module,
    lora_config: LoraConfig,
    directory: Path,
    should_save_native: bool = True,
) -> None:
    """Save the PEFT checkpoint and, for exports, the native FLUX Diffusers adapter."""
    directory.mkdir(parents=True, exist_ok=True)
    weights = {
        name: tensor.detach().cpu().contiguous()
        for name, tensor in get_peft_model_state_dict(transformer).items()
    }
    save_file(weights, directory / ADAPTER_WEIGHTS_FILE)
    lora_config.save_pretrained(str(directory))
    if should_save_native:
        Flux2KleinPipeline.save_lora_weights(
            directory,
            transformer_lora_layers=weights,
            transformer_lora_adapter_metadata=lora_config.to_dict(),
        )


def load_adapter_weights(transformer: nn.Module, directory: Path) -> None:
    """Restore the LoRA weights into the transformer configured for training."""
    state = load_file(directory / ADAPTER_WEIGHTS_FILE)
    if state.keys() != get_peft_model_state_dict(transformer).keys():
        raise ValueError(f"LoRA checkpoint keys do not match the transformer in {directory}.")
    result = set_peft_model_state_dict(transformer, state)
    if result.unexpected_keys:
        raise ValueError(f"Unexpected LoRA checkpoint keys: {result.unexpected_keys}.")


def register_adapter_state_hooks(accelerator: Accelerator, lora_config: LoraConfig) -> None:
    """Store only adapter parameters with optimizer, scheduler, and random states."""

    def save_adapter_state(models: list[nn.Module], weights: list, output_dir: str) -> None:
        save_visual_adapter(
            accelerator.unwrap_model(models[0]),
            lora_config,
            Path(output_dir),
            should_save_native=False,
        )
        weights.clear()

    def load_adapter_state(models: list[nn.Module], input_dir: str) -> None:
        load_adapter_weights(accelerator.unwrap_model(models.pop()), Path(input_dir))

    accelerator.register_save_state_pre_hook(save_adapter_state)
    accelerator.register_load_state_pre_hook(load_adapter_state)


@torch.no_grad()
def compute_validation_loss(
    transformer: nn.Module,
    pipeline: Flux2KleinPipeline | None,
    dataset: EditTransitionDataset,
    sigmas: list[float],
    seed: int,
    device: torch.device,
) -> float:
    """Measure target-only loss on the fixed validation set at seeded noise levels."""
    was_training = transformer.training
    transformer.eval()
    losses = []
    try:
        for index in range(len(dataset)):
            encodings = load_encodings(pipeline, dataset[index], dataset.settings, device)
            for sigma_index, sigma in enumerate(sigmas):
                level = torch.tensor([sigma], device=device)
                generator = torch.Generator(device=device).manual_seed(
                    seed + index * len(sigmas) + sigma_index
                )
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                    loss = flux2_edit_loss(transformer, encodings, level, level * 1000, generator)
                losses.append(loss.item())
    finally:
        transformer.train(was_training)
    return sum(losses) / len(losses)


def save_training_checkpoint(
    accelerator: Accelerator, run_dir: Path, config: VisualTrainingConfig, state: dict
) -> tuple[float, float]:
    """Persist adapter, optimizer, scheduler, RNG, and data progress in a complete checkpoint."""
    directory = run_dir / CHECKPOINTS_DIR
    checkpoint = directory / f"{CHECKPOINT_PREFIX}{state['global_step']}"
    if checkpoint.is_dir():
        if (checkpoint / TRAINING_STATE_FILE).is_file():
            raise FileExistsError(f"Complete checkpoint already exists: {checkpoint}.")
        shutil.rmtree(checkpoint)
    start = time.monotonic()
    with TemporaryDirectory(prefix=".checkpoint-", dir=directory) as temporary:
        staging = Path(temporary) / "payload"
        accelerator.save_state(str(staging))
        shutil.copy2(run_dir / "run.json", staging / "run.json")
        write_json(staging / TRAINING_STATE_FILE, state)
        staging.rename(checkpoint)
    local_seconds = time.monotonic() - start
    start = time.monotonic()
    publish_checkpoint(run_dir, checkpoint, config.output)
    sync_seconds = time.monotonic() - start
    complete = sorted(
        (
            path
            for path in directory.glob(f"{CHECKPOINT_PREFIX}*")
            if path.name.removeprefix(CHECKPOINT_PREFIX).isdigit()
            and (path / TRAINING_STATE_FILE).is_file()
        ),
        key=lambda path: int(path.name.removeprefix(CHECKPOINT_PREFIX)),
        reverse=True,
    )
    if config.output.save_total_limit is not None:
        for stale in complete[config.output.save_total_limit :]:
            shutil.rmtree(stale)
    return local_seconds, sync_seconds


def train_visual_model(
    config: VisualTrainingConfig,
    should_resume: bool,
    mode: str = "train",
    stop_after_step: int | None = None,
) -> Path:
    """Train FLUX.2-klein LoRA on prepared screenshot pairs with optional disk caching.

    The exact original environment and data selection are recorded before setup. After each
    completed optimizer update, the loop can save recovery state, validate the adapter, or
    stop at the configured runtime or update limit. Smoke mode tests real adapter updates
    and reloads the result on the distilled inference checkpoint.

    Args:
        config: The resolved visual training configuration.
        should_resume: Restore the most recent complete compatible checkpoint.
        mode: Train, smoke, or profile. Bounded modes use separate run names from the CLI.
        stop_after_step: Stop a bounded smoke run after this optimizer update.

    Returns:
        Directory of the final saved LoRA adapter.
    """
    capabilities = require_cuda(config.runtime.precision)
    storage = check_persistent_storage(config.output.persistent_dir)
    log_with: list[str | LoggerType | GeneralTracker] = [*config.runtime.report_to]
    accelerator = Accelerator(
        mixed_precision="bf16",
        gradient_accumulation_steps=config.optimization.gradient_accumulation_steps,
        log_with=log_with or None,
        dataloader_config=DataLoaderConfiguration(
            use_seedable_sampler=True, data_seed=config.runtime.seed
        ),
    )
    if accelerator.num_processes != 1:
        raise ValueError("FLUX.2 visual training currently uses one CUDA GPU per run.")
    if should_resume:
        restore_run(config.output)
    set_seed(config.runtime.seed)
    train_samples, train_counts = select_visual_split(config, "train")
    validation_samples, validation_counts = select_visual_split(config, "validation")
    validation_samples = order_deterministically(
        validation_samples, config.runtime.seed, config.evaluation.max_eval_samples
    )
    if mode == "smoke":
        train_samples = order_deterministically(train_samples, config.runtime.seed, 4)
        validation_samples = validation_samples.head(2)
    elif mode == "profile":
        limit = (
            config.optimization.max_steps or 5
        ) * config.optimization.gradient_accumulation_steps
        train_samples = order_deterministically(train_samples, config.runtime.seed, limit)
    if train_samples.is_empty() or validation_samples.is_empty():
        raise ValueError("Visual training requires nonempty train and validation splits.")
    run_metadata = describe_run(
        "visual",
        config,
        {
            "train": (train_samples, train_counts),
            "validation": (validation_samples, validation_counts),
        },
        f"{config.model.prompt_set}/image_preservation.j2",
    ) | {"cuda": capabilities, "persistent_storage": storage, "mode": mode}
    run_dir = check_run_directory(config.output.output_dir, config.output.run_name, should_resume)
    check_resume_compatibility(run_dir, run_metadata)
    checkpoint = (
        latest_checkpoint(run_dir / CHECKPOINTS_DIR, TRAINING_STATE_FILE) if should_resume else None
    )
    if should_resume and checkpoint is None:
        raise FileNotFoundError(f"No complete visual training checkpoint in {run_dir}.")
    if checkpoint is not None:
        checkpoint_run = json.loads((checkpoint / "run.json").read_text())
        if checkpoint_run["dataset"] != run_metadata["dataset"]:
            raise ValueError("Checkpoint and requested dataset fingerprints differ.")
    prepare_run_directory(config.output.output_dir, config.output.run_name, should_resume)
    record_run_metadata(run_dir, run_metadata, checkpoint)
    monitor = RunMonitor(run_dir, config)
    cache_directory = config.cache.directory if config.cache.enabled else None
    datasets = [
        EditTransitionDataset(samples, config.data.image_root, config.model, cache_directory)
        for samples in (train_samples, validation_samples)
    ]
    device = accelerator.device
    started = time.monotonic()
    pipeline = None
    if cache_directory is not None:
        written = fill_latent_cache(datasets, config.model, device)
        torch.cuda.empty_cache()
        monitor.record_event("cache", time.monotonic() - started)
        logger.info("Wrote %d new FLUX.2 cache entries", written)
    else:
        pipeline = load_encoders(config.model, device)
    started = time.monotonic()
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
        config.model.model_id, subfolder="scheduler", revision=config.model.revision
    )
    if not isinstance(scheduler, FlowMatchEulerDiscreteScheduler):
        raise TypeError("The visual checkpoint must provide a FLUX flow-matching scheduler.")
    transformer = Flux2Transformer2DModel.from_pretrained(
        config.model.model_id,
        subfolder="transformer",
        revision=config.model.revision,
        torch_dtype=torch.bfloat16,
    ).to(device)
    if transformer.config.guidance_embeds:
        raise ValueError(
            "This visual trainer expects the Klein transformer without guidance embedding."
        )
    lora_config = add_visual_lora(transformer, config.lora)
    lora_config.base_model_name_or_path = config.model.model_id
    lora_config.revision = config.model.revision
    if config.runtime.gradient_checkpointing:
        transformer.enable_gradient_checkpointing()
    transformer.train()
    trainable = [parameter for parameter in transformer.parameters() if parameter.requires_grad]
    frozen = [parameter for parameter in transformer.parameters() if not parameter.requires_grad]
    monitor.record_event("model_load", time.monotonic() - started)
    trainable_count = sum(parameter.numel() for parameter in trainable)
    total_count = trainable_count + sum(parameter.numel() for parameter in frozen)
    logger.info("Training %d of %d FLUX.2 transformer parameters", trainable_count, total_count)
    optimizer = torch.optim.AdamW(
        trainable,
        lr=config.optimization.learning_rate,
        weight_decay=config.optimization.weight_decay,
    )
    loader = DataLoader(
        datasets[0],
        batch_size=1,
        shuffle=True,
        num_workers=config.runtime.dataloader_workers,
        pin_memory=config.runtime.pin_memory,
        persistent_workers=config.runtime.dataloader_workers > 0,
        collate_fn=unwrap_single_item,
    )
    transformer, optimizer, loader = accelerator.prepare(transformer, optimizer, loader)
    updates_per_epoch = math.ceil(len(loader) / config.optimization.gradient_accumulation_steps)
    total_steps = math.ceil(config.optimization.epochs * updates_per_epoch)
    if config.optimization.max_steps is not None:
        total_steps = min(total_steps, config.optimization.max_steps)
    lr_scheduler = accelerator.prepare(
        get_scheduler(
            config.optimization.scheduler,
            optimizer=optimizer,
            num_warmup_steps=round(config.optimization.warmup_ratio * total_steps),
            num_training_steps=total_steps,
        )
    )
    register_adapter_state_hooks(accelerator, lora_config)
    state: dict = {"global_step": 0, "epoch": 0, "next_batch": 0, "best_loss": None}
    if checkpoint is not None:
        accelerator.load_state(str(checkpoint))
        state = json.loads((checkpoint / TRAINING_STATE_FILE).read_text())
    accelerator.init_trackers(config.output.run_name)
    initial_lora = [p.detach().clone() for p in trainable] if mode == "smoke" else []
    frozen_versions = [p._version for p in frozen] if mode == "smoke" else []
    unwrapped = accelerator.unwrap_model(transformer)
    metrics_path = run_dir / METRICS_FILE
    first_epoch, first_batch = state["epoch"], state["next_batch"]
    is_done = state["global_step"] >= total_steps
    losses = []
    for epoch in range(first_epoch, math.ceil(total_steps / updates_per_epoch)):
        if is_done:
            break
        loader.set_epoch(epoch)
        skipped = first_batch if epoch == first_epoch else 0
        batches = accelerator.skip_first_batches(loader, skipped) if skipped else loader
        for batch, item in enumerate(batches, start=skipped):
            monitor.start_microstep()
            with accelerator.accumulate(transformer):
                encodings = load_encodings(pipeline, item, config.model, device)
                sigma, timestep = sample_flux2_timestep(scheduler, config.flow_matching, device)
                loss = flux2_edit_loss(transformer, encodings, sigma, timestep)
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError(f"Nonfinite visual loss for {item['sample_id']}.")
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    gradient_norm = accelerator.clip_grad_norm_(
                        trainable, config.optimization.max_grad_norm
                    )
                    if not bool(torch.isfinite(gradient_norm)):
                        raise FloatingPointError("Nonfinite FLUX.2 LoRA gradient norm.")
                    if mode == "smoke" and (
                        not bool(gradient_norm) or any(p.grad is not None for p in frozen)
                    ):
                        raise RuntimeError(
                            "Smoke test requires nonzero LoRA and absent frozen gradients."
                        )
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            monitor.finish_microstep(1)
            losses.append(loss.detach())
            if not accelerator.sync_gradients:
                continue
            step = state["global_step"] + 1
            next_batch = (batch + 1) % len(loader)
            state.update(
                global_step=step, epoch=epoch + int(next_batch == 0), next_batch=next_batch
            )
            values = {
                "loss": torch.stack(losses).mean().item(),
                "learning_rate": lr_scheduler.get_last_lr()[0],
                "grad_norm": float(gradient_norm),
                "epoch": epoch + (batch + 1) / len(loader),
            }
            monitor.finish_step(step, values)
            losses.clear()
            if step % config.output.logging_steps == 0 or step == total_steps:
                append_metrics(metrics_path, {"step": step} | values)
                accelerator.log(values, step=step)
            is_done = (
                step >= total_steps
                or monitor.should_stop()
                or (stop_after_step is not None and step >= stop_after_step)
            )
            if step % config.evaluation.eval_steps == 0 or is_done:
                started = time.monotonic()
                validation_loss = compute_validation_loss(
                    unwrapped,
                    pipeline,
                    datasets[1],
                    config.evaluation.validation_sigmas,
                    config.runtime.seed,
                    device,
                )
                monitor.record_event("validation", time.monotonic() - started)
                append_metrics(metrics_path, {"step": step, "validation_loss": validation_loss})
                accelerator.log({"validation_loss": validation_loss}, step=step)
                if not math.isfinite(validation_loss):
                    raise FloatingPointError("Nonfinite validation loss for the FLUX.2 adapter.")
                if state["best_loss"] is None or validation_loss < state["best_loss"]:
                    state.update(best_loss=validation_loss, best_step=step)
                    save_visual_adapter(unwrapped, lora_config, run_dir / BEST_ADAPTER_DIR)
            if step % config.output.save_steps == 0 or monitor.should_checkpoint() or is_done:
                local_seconds, sync_seconds = save_training_checkpoint(
                    accelerator, run_dir, config, state
                )
                monitor.record_event("checkpoint", local_seconds)
                monitor.record_event("checkpoint_sync", sync_seconds)
                monitor.mark_checkpoint()
            if is_done:
                break
    if mode == "smoke":
        if not any(not torch.equal(a, b) for a, b in zip(initial_lora, trainable, strict=True)):
            raise RuntimeError("Smoke optimizer steps did not change LoRA weights.")
        if any(p._version != version for p, version in zip(frozen, frozen_versions, strict=True)):
            raise RuntimeError("Smoke optimizer steps changed a frozen FLUX.2 parameter.")
    adapter_dir = run_dir / ADAPTER_DIR
    save_visual_adapter(unwrapped, lora_config, adapter_dir)
    summary = {
        "stage": "visual",
        "architecture": "Flux2Transformer2DModel",
        "base_model": run_metadata["base_model"],
        "inference_model": {
            "model_id": config.model.inference_model_id,
            "revision": config.model.inference_revision,
        },
        "dataset": run_metadata["dataset"],
        "config": run_metadata["config"],
        "environment": run_metadata["environment"],
        "trainable_parameters": trainable_count,
        "transformer_parameters": total_count,
        "global_step": state["global_step"],
        "planned_steps": total_steps,
        "best_validation_loss": state["best_loss"],
        "best_step": state.get("best_step"),
        "runtime_seconds": time.monotonic() - monitor.started,
    }
    for directory in (adapter_dir, run_dir / BEST_ADAPTER_DIR):
        if directory.is_dir():
            write_json(
                directory / TRAINING_METADATA_FILE,
                summary
                | {
                    "adapter_step": (
                        state.get("best_step")
                        if directory.name == BEST_ADAPTER_DIR
                        else state["global_step"]
                    ),
                },
            )
    write_json(run_dir / "summary.json", summary)
    publish_run_artifacts(run_dir, config.output)
    accelerator.end_training()
    return adapter_dir


def check_visual_split(
    config: VisualTrainingConfig, split: str, expected_items: int | None = None
) -> dict:
    """Check on CPU that every selected transition of a split can be rendered by FLUX.2.

    Reads only image headers, applies the evaluation geometry, and fails with the offending
    sample identifiers when the item count differs from `expected_items`, a screenshot is
    missing, the two screenshots differ in size, the label is empty, or the padded source
    exceeds the FLUX.2 reference area limit.

    Args:
        config: Visual configuration whose data paths and geometry the evaluation uses.
        split: Split name, such as `test`.
        expected_items: Required number of selected transitions, or None to skip the check.

    Returns:
        Split name, selection counts, item and trajectory counts, the largest padded area,
        and the padded sizes with their item counts.
    """
    samples, counts = select_visual_split(config, split)
    problems: dict[str, list[str]] = {
        "missing_screenshot": [],
        "size_mismatch": [],
        "empty_text_description": [],
        "area_limit": [],
    }
    padded_sizes: dict[str, int] = {}
    largest_area = 0
    for record in samples.iter_rows(named=True):
        sample_id = record["sample_id"]
        if not (record["text_description"] or "").strip():
            problems["empty_text_description"].append(sample_id)
        paths = [config.data.image_root / record[name] for name in SCREENSHOT_COLUMNS]
        if not all(screenshot.is_file() for screenshot in paths):
            problems["missing_screenshot"].append(sample_id)
            continue
        sizes = set()
        for screenshot in paths:
            with Image.open(screenshot) as image:
                sizes.add(image.size)
        if len(sizes) != 1:
            problems["size_mismatch"].append(sample_id)
            continue
        padded = pad_to_multiple(
            resize_within(Image.new("L", sizes.pop()), config.model.max_size),
            config.model.padding_multiple,
        )
        area = padded.width * padded.height
        largest_area = max(largest_area, area)
        label = f"{padded.width}x{padded.height}"
        padded_sizes[label] = padded_sizes.get(label, 0) + 1
        if area > REFERENCE_AREA_LIMIT:
            problems["area_limit"].append(sample_id)
    failures = {name: sample_ids for name, sample_ids in problems.items() if sample_ids}
    if expected_items is not None and samples.height != expected_items:
        failures["item_count"] = [f"selected {samples.height}, expected {expected_items}"]
    if failures:
        raise ValueError(f"Visual {split} split fails the evaluation preflight: {failures}")
    return {
        "split": split,
        "selection": counts,
        "item_count": samples.height,
        "trajectories": samples["trajectory_id"].n_unique(),
        "max_size": config.model.max_size,
        "largest_padded_area": largest_area,
        "area_limit": REFERENCE_AREA_LIMIT,
        "padded_sizes": padded_sizes,
    }


def read_completed_records(results_path: Path) -> list[dict]:
    """Read the per-item records of an interrupted evaluation, ignoring a partial last line.

    Args:
        results_path: `samples.jsonl` of the evaluation, which may not exist yet.

    Returns:
        Complete records in their original order.
    """
    if not results_path.is_file():
        return []
    lines = results_path.read_text().splitlines(keepends=True)
    return [json.loads(line) for line in lines if line.endswith("\n")]


@torch.no_grad()
def evaluate_visual_model(
    config: VisualTrainingConfig,
    adapter_dir: Path | None,
    output_dir: Path,
    should_compare_frozen: bool = False,
    split: str = "validation",
    limit: int | None = None,
    should_offload: bool = True,
    should_resume: bool = False,
) -> dict:
    """Generate a deterministic subset of a split on the production Klein checkpoint.

    Without an adapter the distilled checkpoint renders unchanged, which is the base
    condition. Each item record is appended to `samples.jsonl` as soon as it is rendered. A
    resumed run skips the recorded `sample_id`s and raises a ValueError when the directory
    holds an evaluation with other settings; otherwise earlier records are discarded. The
    smoke comparison disables the LoRA and repeats the first edit and seed; its output
    difference is evidence that the adapter affected generation.

    Args:
        config: Visual configuration with the inference checkpoint and evaluation settings.
        adapter_dir: Directory with the diffusers LoRA weights, or None for the base model.
        output_dir: Directory for rendered images, `samples.jsonl`, and `summary.json`.
        should_compare_frozen: Repeat the first item with the LoRA disabled.
        split: Split to render, such as `validation` or `test`.
        limit: Number of deterministically ordered items to render, or None for all.
        should_offload: Keep idle pipeline components in CPU memory between calls.
        should_resume: Keep the complete records of an earlier run with the same settings.

    Returns:
        Evaluation provenance, timing, and the aggregated metrics of all recorded items.
    """
    require_cuda(config.runtime.precision)
    samples, counts = select_visual_split(config, split)
    subset = order_deterministically(samples, config.runtime.seed, limit)
    if subset.is_empty():
        raise ValueError(f"Visual inference evaluation requires a nonempty {split} subset.")
    output_dir.mkdir(parents=True, exist_ok=True)
    identity = {
        "condition": "base" if adapter_dir is None else "lora",
        "adapter": None if adapter_dir is None else str(adapter_dir),
        "checkpoint": config.model.inference_model_id,
        "revision": config.model.inference_revision,
        "split": split,
        "item_count": subset.height,
        "max_size": config.model.max_size,
        "sampling_steps": config.evaluation.sampling_steps,
        "guidance_scale": config.evaluation.guidance_scale,
        "generation_seed": config.evaluation.generation_seed,
    }
    identity_path = output_dir / "evaluation.json"
    if (
        should_resume
        and identity_path.is_file()
        and json.loads(identity_path.read_text()) != identity
    ):
        raise ValueError(f"{output_dir} holds an evaluation with other settings.")
    write_json(identity_path, identity)
    results_path = output_dir / "samples.jsonl"
    records = read_completed_records(results_path) if should_resume else []
    results_path.write_text("".join(json.dumps(record) + "\n" for record in records))
    completed = {record["sample_id"] for record in records}
    started = time.monotonic()
    pipeline = Flux2KleinPipeline.from_pretrained(
        config.model.inference_model_id,
        revision=config.model.inference_revision,
        torch_dtype=torch.bfloat16,
    )
    if not pipeline.config["is_distilled"]:
        raise ValueError("Visual handoff validation requires the configured distilled checkpoint.")
    if adapter_dir is not None:
        pipeline.load_lora_weights(
            str(adapter_dir), weight_name=DIFFUSERS_WEIGHTS_FILE, use_safetensors=True
        )
    if should_offload:
        pipeline.enable_model_cpu_offload()
    else:
        pipeline.to("cuda")
    dataset = EditTransitionDataset(subset, config.data.image_root, config.model)
    adapted_change = None
    for index in range(len(dataset)):
        if dataset.records[index]["sample_id"] in completed:
            continue
        item_started = time.monotonic()
        item = dataset[index]
        current, target = item["reference"], item["target"]
        crop_box = (0, 0, *item["content_size"])
        seed = config.evaluation.generation_seed + index
        inputs = {
            "image": current,
            "prompt": item["instruction"],
            "width": current.width,
            "height": current.height,
            "num_inference_steps": config.evaluation.sampling_steps,
            "guidance_scale": config.evaluation.guidance_scale,
            "max_sequence_length": config.model.max_sequence_length,
        }
        generated = pipeline(**inputs, generator=torch.Generator().manual_seed(seed)).images[0]
        if generated.size != current.size:
            raise ValueError(f"FLUX returned {generated.size}, expected {current.size}.")
        images = {
            "source": current.crop(crop_box),
            "target": target.crop(crop_box),
            "prediction": generated.crop(crop_box),
        }
        if should_compare_frozen and index == 0:
            pipeline.disable_lora()
            try:
                frozen = pipeline(**inputs, generator=torch.Generator().manual_seed(seed)).images[0]
            finally:
                pipeline.enable_lora()
            images["frozen"] = frozen.crop(crop_box)
            adapted_change = ImageChops.difference(images["prediction"], images["frozen"]).getbbox()
            if adapted_change is None:
                raise RuntimeError("Distilled FLUX generated the same image with and without LoRA.")
        files = {}
        for role, image in images.items():
            filename = f"{index:03d}-{role}.png"
            image.save(output_dir / filename)
            files[role] = filename
        record = {
            "sample_id": item["sample_id"],
            "trajectory_id": item["trajectory_id"],
            "instruction": item["instruction"],
            "seed": seed,
            "files": files,
            "render_seconds": time.monotonic() - item_started,
            "metrics": realization_metrics(
                images["prediction"],
                images["target"],
                images["source"],
                config.evaluation.change_threshold,
            ),
        }
        with results_path.open("a") as results_file:
            results_file.write(json.dumps(record) + "\n")
        records.append(record)
        logger.info("Rendered %s sample %d of %d for FLUX.2", split, index + 1, len(dataset))
    summary = identity | {
        "cpu_offload": should_offload,
        "selection": counts,
        "resumed_items": len(completed),
        "seconds": time.monotonic() - started,
        "different_with_adapter": adapted_change is not None if should_compare_frozen else None,
        "metrics": aggregate_metrics([record["metrics"] for record in records]),
    }
    write_json(output_dir / "summary.json", summary)
    return summary
