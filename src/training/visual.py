import json
import logging
import math
import shutil
import time
from importlib import metadata
from pathlib import Path

import polars as pl
import torch
from accelerate import Accelerator, DataLoaderConfiguration, DistributedDataParallelKwargs
from accelerate.tracking import GeneralTracker
from accelerate.utils import LoggerType, set_seed
from diffusers.optimization import get_scheduler
from einops import rearrange
from huggingface_hub import snapshot_download
from mage_flow.models.mage_flow import MageFlowModel
from mage_flow.models.utils import PROMPT_TEMPLATE
from mage_flow.pipeline import (
    _encode_edits_packed,
    _preprocess_ref_image,
    _resize_long_edge,
    generate_edits,
    load_from_repo,
)
from peft import (
    LoraConfig,
    get_peft_model_state_dict,
    inject_adapter_in_model,
    set_peft_model_state_dict,
)
from safetensors.torch import load_file, save_file
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset

from experiment_log import write_json
from training.config import LoraSettings, VisualModelSettings, VisualTrainingConfig
from training.flow_matching import sample_noise_level
from training.images import load_rgb_image, prepare_edit_pair
from training.latent_cache import cache_entry_path, fingerprint_values, transition_cache_key
from training.metrics import aggregate_metrics, realization_metrics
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
from training.selection import select_visual_split
from training.splits import order_deterministically
from world_models.cuwm import render_image_edit_prompt

logger = logging.getLogger(__name__)

EDIT_TEMPLATE = PROMPT_TEMPLATE["mage-flow-edit"]
ADAPTER_WEIGHTS_FILE = "adapter_model.safetensors"
TRAINING_STATE_FILE = "training_state.json"
TRAINING_METADATA_FILE = "training_metadata.json"
TRANSFORMER_WEIGHTS = Path("transformer") / "diffusion_pytorch_model.safetensors"
SDCPP_PREFIX = "diffusion_model."
ENCODER_PACKAGES = ("mage-flow", "transformers", "torch")
CACHE_PROGRESS_INTERVAL = 100


def resolve_checkpoint_directory(settings: VisualModelSettings) -> Path:
    """Return a local Mage-Flow repository, downloading the pinned revision when needed.

    Args:
        settings: Visual model settings with a local directory or Hugging Face repository.

    Returns:
        Directory containing `model_index.json` and the model components.
    """
    local_directory = Path(settings.model_id)
    if local_directory.is_dir():
        return local_directory
    return Path(snapshot_download(settings.model_id, revision=settings.revision))


def encoder_fingerprint(settings: VisualModelSettings) -> str:
    """Fingerprint everything besides the sample that determines its frozen encodings.

    Args:
        settings: Visual model settings.

    Returns:
        Digest of the checkpoint, screenshot geometry, editing template, and package versions.
    """
    return fingerprint_values(
        {
            "model_id": settings.model_id,
            "revision": settings.revision,
            "max_size": settings.max_size,
            "padding_multiple": settings.padding_multiple,
            "vl_condition_long_edge": settings.vl_condition_long_edge,
            "edit_template": EDIT_TEMPLATE,
            "packages": {package: metadata.version(package) for package in ENCODER_PACKAGES},
        }
    )


class EditTransitionDataset(Dataset):
    """Screenshot pairs and editing instructions loaded lazily for flow-matching training.

    Both screenshots receive the geometry of the image client, and the editing instruction is
    the CUWM image prompt rendered with the annotated transition. An item contains cached
    frozen encodings when the latent cache holds them, and prepared images otherwise.

    Args:
        samples: Selected manifest records.
        image_root: Directory against which relative screenshot paths are resolved.
        settings: Visual model settings with prompt set and geometry.
        cache_directory: Latent cache root, or None without caching.
        cache_fingerprint: Encoder fingerprint used in cache keys, or None without caching.
    """

    def __init__(
        self,
        samples: pl.DataFrame,
        image_root: Path,
        settings: VisualModelSettings,
        cache_directory: Path | None,
        cache_fingerprint: str | None,
    ) -> None:
        self.records = samples.to_dicts()
        self.image_root = image_root
        self.settings = settings
        self.cache_directory = cache_directory
        self.cache_fingerprint = cache_fingerprint

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        instruction = render_image_edit_prompt(self.settings.prompt_set, record["text_description"])
        item = {"sample_id": record["sample_id"], "instruction": instruction}
        if self.cache_directory is not None and self.cache_fingerprint is not None:
            path = cache_entry_path(
                self.cache_directory,
                transition_cache_key(self.cache_fingerprint, record, instruction),
            )
            item["cache_path"] = path
            if path.is_file():
                return item | {"encodings": load_file(path)}
        current, target, content_size = prepare_edit_pair(
            load_rgb_image(self.image_root / record["current_screenshot"]),
            load_rgb_image(self.image_root / record["next_screenshot"]),
            self.settings.max_size,
            self.settings.padding_multiple,
        )
        width, height = current.size
        return item | {
            "reference": _preprocess_ref_image(current, height, width, "cpu"),
            "target": _preprocess_ref_image(target, height, width, "cpu"),
            "condition_image": _resize_long_edge(current, self.settings.vl_condition_long_edge),
            "content_size": content_size,
        }


def unwrap_single_item(items: list[dict]) -> dict:
    """Return the only item of a batch, because every forward pass holds one transition.

    Args:
        items: Batch of one dataset item.

    Returns:
        The dataset item.
    """
    return items[0]


@torch.no_grad()
def encode_transition(
    model: MageFlowModel, item: dict, device: torch.device
) -> dict[str, torch.Tensor]:
    """Encode the frozen inputs of one transition with the official Mage-Flow modules.

    The VAE returns posterior moments of the source and target screenshots, so posterior
    samples can be drawn per step. The Qwen3-VL condition encoder embeds the editing
    instruction together with the downscaled source screenshot using the official editing
    template, dropping its system prompt.

    Args:
        model: Loaded Mage-Flow model with VAE and condition encoder.
        item: Dataset item with prepared images and the instruction.
        device: Accelerator device.

    Returns:
        Source and target latent means and log-variances of shape (128, H/16, W/16), and text
        embeddings of shape (tokens, 2560).
    """
    pixels = torch.stack([item["reference"], item["target"]]).to(
        device, dtype=model.vae.dtype, memory_format=torch.contiguous_format
    )
    mean, logvar = model.vae._encode_moments(pixels)
    text, _, _ = _encode_edits_packed(
        model,
        [[item["condition_image"]]],
        [item["instruction"]],
        EDIT_TEMPLATE["template"],
        int(EDIT_TEMPLATE["start_idx"]),
        device,
    )
    return {
        "reference_mean": mean[0],
        "reference_logvar": logvar[0],
        "target_mean": mean[1],
        "target_logvar": logvar[1],
        "text": text,
    }


def flow_matching_loss(
    transformer: nn.Module,
    encodings: dict[str, torch.Tensor],
    sigma: float,
    should_sample_posterior: bool,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Compute the rectified-flow velocity loss on the target tokens of one transition.

    The target latent x0 is interpolated with Gaussian noise as x_sigma = (1 - sigma) * x0 +
    sigma * noise, and the transformer predicts the velocity noise - x0, matching the Euler
    update of the released sampler. Clean source tokens follow the target tokens in one
    packed sequence with RoPE frames 0 and 1, as in single-image editing. Only target
    tokens enter the mean squared error.

    Args:
        transformer: Mage-Flow transformer with LoRA adapters.
        encodings: Output of encode_transition on the transformer's device.
        sigma: Noise level in (0, 1); the transformer receives it unscaled.
        should_sample_posterior: Draw VAE posterior samples, as the official encoder does,
            instead of using posterior means.
        generator: Noise generator for reproducible evaluation, or None for the global one.

    Returns:
        Scalar float32 loss.
    """
    target = encodings["target_mean"].float()
    reference = encodings["reference_mean"].float()
    if should_sample_posterior:
        target = target + torch.exp(0.5 * encodings["target_logvar"].float()) * torch.randn_like(
            target
        )
        reference = reference + torch.exp(
            0.5 * encodings["reference_logvar"].float()
        ) * torch.randn_like(reference)
    _, height, width = target.shape
    clean = rearrange(target, "c h w -> 1 (h w) c")
    noise = torch.randn(clean.shape, generator=generator, device=clean.device, dtype=clean.dtype)
    noisy = (1 - sigma) * clean + sigma * noise
    image_tokens = torch.cat([noisy, rearrange(reference, "c h w -> 1 (h w) c")], dim=1)
    text = encodings["text"].unsqueeze(0).to(torch.bfloat16)
    device = image_tokens.device
    prediction = transformer(
        img=image_tokens.to(torch.bfloat16),
        txt=text,
        timesteps=torch.full((1,), sigma, device=device, dtype=torch.bfloat16),
        img_shapes=[[(1, height, width), (1, height, width)]],
        img_cu_seqlens=torch.tensor([0, image_tokens.shape[1]], device=device, dtype=torch.int32),
        txt_cu_seqlens=torch.tensor([0, text.shape[1]], device=device, dtype=torch.int32),
    )
    return nn.functional.mse_loss(prediction[:, : clean.shape[1]].float(), noise - clean)


def add_visual_lora(transformer: nn.Module, settings: LoraSettings) -> LoraConfig:
    """Freeze the transformer and inject float32 LoRA adapters into the target modules.

    Args:
        transformer: Mage-Flow transformer.
        settings: LoRA hyperparameters and target modules.

    Returns:
        Adapter configuration saved with the adapter.
    """
    lora_config = LoraConfig(
        r=settings.rank,
        lora_alpha=settings.alpha,
        lora_dropout=settings.dropout,
        target_modules=settings.target_modules,
        bias="none",
    )
    inject_adapter_in_model(lora_config, transformer)
    for name, parameter in transformer.named_parameters():
        parameter.requires_grad_("lora_" in name)
        if parameter.requires_grad:
            parameter.data = parameter.data.float()
    return lora_config


def save_visual_adapter(transformer: nn.Module, lora_config: LoraConfig, directory: Path) -> None:
    """Save only the adapter weights and configuration of the transformer.

    Args:
        transformer: Unwrapped Mage-Flow transformer with adapters.
        lora_config: Adapter configuration.
        directory: Directory receiving `adapter_model.safetensors` and `adapter_config.json`.
    """
    directory.mkdir(parents=True, exist_ok=True)
    state = {
        name: tensor.detach().cpu().contiguous()
        for name, tensor in get_peft_model_state_dict(transformer).items()
    }
    save_file(state, directory / ADAPTER_WEIGHTS_FILE)
    lora_config.save_pretrained(str(directory))


def load_adapter_weights(transformer: nn.Module, directory: Path) -> None:
    """Load saved adapter weights into a transformer that already has the adapters.

    Args:
        transformer: Unwrapped Mage-Flow transformer with injected adapters.
        directory: Directory containing `adapter_model.safetensors`.
    """
    result = set_peft_model_state_dict(transformer, load_file(directory / ADAPTER_WEIGHTS_FILE))
    if result.unexpected_keys:
        raise ValueError(f"Adapter keys do not match the transformer: {result.unexpected_keys}.")


def load_visual_adapter(transformer: nn.Module, directory: Path) -> None:
    """Inject the saved adapter configuration into a transformer and load its weights.

    Args:
        transformer: Mage-Flow transformer without adapters.
        directory: Adapter directory written by save_visual_adapter.
    """
    inject_adapter_in_model(LoraConfig.from_pretrained(str(directory)), transformer)
    load_adapter_weights(transformer, directory)


def register_adapter_state_hooks(accelerator: Accelerator, lora_config: LoraConfig) -> None:
    """Make resumable checkpoints store adapter weights instead of the full transformer.

    Args:
        accelerator: Accelerator that saves and loads training state.
        lora_config: Adapter configuration.
    """

    def save_adapter_state(models: list[nn.Module], weights: list, output_dir: str) -> None:
        if accelerator.is_main_process:
            for model in models:
                save_visual_adapter(accelerator.unwrap_model(model), lora_config, Path(output_dir))
        weights.clear()

    def load_adapter_state(models: list[nn.Module], input_dir: str) -> None:
        while models:
            load_adapter_weights(accelerator.unwrap_model(models.pop()), Path(input_dir))

    accelerator.register_save_state_pre_hook(save_adapter_state)
    accelerator.register_load_state_pre_hook(load_adapter_state)


def move_encodings(encodings: dict[str, torch.Tensor], device: torch.device) -> dict:
    """Move frozen encodings to the accelerator.

    Args:
        encodings: Cached or freshly computed encodings.
        device: Accelerator device.

    Returns:
        Encodings on the device.
    """
    return {name: tensor.to(device, non_blocking=True) for name, tensor in encodings.items()}


def fill_latent_cache(
    model: MageFlowModel,
    datasets: list[EditTransitionDataset],
    accelerator: Accelerator,
    workers: int,
) -> int:
    """Encode every uncached transition once and store the result atomically on disk.

    Processes share the work by index, and all wait until the cache is complete.

    Args:
        model: Loaded Mage-Flow model with VAE and condition encoder.
        datasets: Datasets whose transitions are cached.
        accelerator: Accelerator providing the process layout and device.
        workers: Data loading processes.

    Returns:
        Number of entries written by this process.
    """
    written = 0
    for dataset in datasets:
        indices = range(accelerator.process_index, len(dataset), accelerator.num_processes)
        loader = DataLoader(
            Subset(dataset, list(indices)),
            batch_size=1,
            num_workers=workers,
            collate_fn=unwrap_single_item,
        )
        for item in loader:
            if "encodings" in item:
                continue
            encodings = encode_transition(model, item, accelerator.device)
            path = item["cache_path"]
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary_path = path.with_name(f"{path.name}.{accelerator.process_index}.partial")
            save_file(
                {name: tensor.contiguous().cpu() for name, tensor in encodings.items()},
                temporary_path,
            )
            temporary_path.replace(path)
            written += 1
            if written % CACHE_PROGRESS_INTERVAL == 0:
                logger.info(
                    "Cached %d transitions on process %d", written, accelerator.process_index
                )
    accelerator.wait_for_everyone()
    return written


@torch.no_grad()
def compute_validation_loss(
    transformer: nn.Module,
    model: MageFlowModel,
    dataset: EditTransitionDataset,
    sigmas: list[float],
    seed: int,
    device: torch.device,
) -> float:
    """Average the flow-matching loss over fixed noise levels, noise, and validation samples.

    Posterior means and seeded noise make the value comparable across evaluations.

    Args:
        transformer: Unwrapped transformer with adapters.
        model: Mage-Flow model providing encoders for uncached samples.
        dataset: Validation dataset.
        sigmas: Fixed noise levels.
        seed: Seed of the evaluation noise.
        device: Accelerator device.

    Returns:
        Mean validation loss.
    """
    is_training_mode = transformer.training
    transformer.eval()
    losses = []
    for index in range(len(dataset)):
        item = dataset[index]
        encodings = item.get("encodings") or encode_transition(model, item, device)
        encodings = move_encodings(encodings, device)
        for sigma_index, sigma in enumerate(sigmas):
            generator = torch.Generator(device=device).manual_seed(
                seed + index * len(sigmas) + sigma_index
            )
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                loss = flow_matching_loss(transformer, encodings, sigma, False, generator)
            losses.append(loss.item())
    transformer.train(is_training_mode)
    return sum(losses) / len(losses)


def save_training_checkpoint(
    accelerator: Accelerator, checkpoints_dir: Path, global_step: int, limit: int | None
) -> None:
    """Save a resumable checkpoint and remove the oldest ones beyond the limit.

    Args:
        accelerator: Accelerator holding adapter, optimizer, scheduler, and random states.
        checkpoints_dir: Directory of resumable checkpoints.
        global_step: Completed optimizer steps.
        limit: Number of checkpoints kept, or all when None.
    """
    checkpoint_dir = checkpoints_dir / f"{CHECKPOINT_PREFIX}{global_step}"
    accelerator.save_state(str(checkpoint_dir))
    if not accelerator.is_main_process:
        return
    write_json(checkpoint_dir / TRAINING_STATE_FILE, {"global_step": global_step})
    checkpoints = sorted(
        checkpoints_dir.glob(f"{CHECKPOINT_PREFIX}*"),
        key=lambda path: int(path.name.removeprefix(CHECKPOINT_PREFIX)),
    )
    for stale_checkpoint in checkpoints[: -limit if limit is not None else 0]:
        shutil.rmtree(stale_checkpoint)


def train_visual_model(config: VisualTrainingConfig, should_resume: bool) -> Path:
    """Fine-tune Mage-Flow-Edit transformer LoRA adapters with the rectified-flow objective.

    Each optimizer step accumulates single-transition forward passes. A pass encodes the
    source and target screenshots with the frozen VAE and the instruction with the frozen
    condition encoder (or reads them from the latent cache), draws a noise level from the
    configured shifted distribution, and regresses the transformer output on noise - x0 for
    the target tokens. Accelerate provides bfloat16 autocast, gradient accumulation,
    distributed data parallelism, and resumable state; checkpoints hold only adapter
    weights besides optimizer, scheduler, and random states. Validation uses fixed noise
    levels and seeds. Distributed training tolerates unused adapters, because the text-stream
    output of the last transformer block does not reach the image prediction.

    Args:
        config: Visual training configuration.
        should_resume: Continue the run named in the configuration from its latest checkpoint.

    Returns:
        Directory of the final LoRA adapter.
    """
    run_dir = config.output.output_dir / config.output.run_name
    log_with: list[str | LoggerType | GeneralTracker] = [*config.runtime.report_to]
    accelerator = Accelerator(
        mixed_precision="bf16",
        gradient_accumulation_steps=config.optimization.gradient_accumulation_steps,
        log_with=log_with or None,
        project_dir=str(run_dir),
        dataloader_config=DataLoaderConfiguration(
            use_seedable_sampler=True, data_seed=config.runtime.seed
        ),
        kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)],
    )
    set_seed(config.runtime.seed, device_specific=True)
    train_samples, train_counts = select_visual_split(config, "train")
    validation_samples, validation_counts = select_visual_split(config, "validation")
    validation_samples = order_deterministically(
        validation_samples, config.runtime.seed, config.evaluation.max_eval_samples
    )
    if train_samples.is_empty() or validation_samples.is_empty():
        raise ValueError(
            f"Training needs nonempty splits; train {train_counts}, "
            f"validation {validation_counts}."
        )
    template = f"{config.model.prompt_set}/image_preservation.j2"
    run_metadata = describe_run(
        "visual",
        config,
        {
            "train": (train_samples, train_counts),
            "validation": (validation_samples, validation_counts),
        },
        template,
    )
    check_run_directory(config.output.output_dir, config.output.run_name, should_resume)
    check_resume_compatibility(run_dir, run_metadata)
    checkpoint = (
        latest_checkpoint(run_dir / CHECKPOINTS_DIR, TRAINING_STATE_FILE) if should_resume else None
    )
    if should_resume and checkpoint is None:
        logger.warning("No complete checkpoint in %s; restarting the run from step 0", run_dir)
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        prepare_run_directory(config.output.output_dir, config.output.run_name, should_resume)
        record_run_metadata(run_dir, run_metadata, checkpoint)
    accelerator.wait_for_everyone()
    with accelerator.main_process_first():
        model_directory = resolve_checkpoint_directory(config.model)
    model = load_from_repo(str(model_directory), device=str(accelerator.device))
    transformer = model.transformer
    lora_config = add_visual_lora(transformer, config.lora)
    transformer.checkpoint = config.runtime.gradient_checkpointing
    transformer.train()
    cache_directory = config.cache.directory if config.cache.enabled else None
    cache_fingerprint = encoder_fingerprint(config.model) if config.cache.enabled else None
    datasets = [
        EditTransitionDataset(
            samples, config.data.image_root, config.model, cache_directory, cache_fingerprint
        )
        for samples in (train_samples, validation_samples)
    ]
    if config.cache.enabled:
        written = fill_latent_cache(model, datasets, accelerator, config.runtime.dataloader_workers)
        logger.info("Wrote %d latent cache entries; releasing frozen encoders", written)
        model.txt_enc = None
        model.vae = None
        torch.cuda.empty_cache()
    trainable_parameters = [
        parameter for parameter in transformer.parameters() if parameter.requires_grad
    ]
    optimizer = torch.optim.AdamW(
        trainable_parameters,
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
    accumulation = config.optimization.gradient_accumulation_steps
    updates_per_epoch = math.ceil(len(loader) / accumulation)
    total_updates = config.optimization.max_steps or math.ceil(
        config.optimization.epochs * updates_per_epoch
    )
    lr_scheduler = accelerator.prepare(
        get_scheduler(
            config.optimization.scheduler,
            optimizer=optimizer,
            num_warmup_steps=round(config.optimization.warmup_ratio * total_updates)
            * accelerator.num_processes,
            num_training_steps=total_updates * accelerator.num_processes,
        )
    )
    register_adapter_state_hooks(accelerator, lora_config)
    global_step = 0
    if checkpoint is not None:
        accelerator.load_state(str(checkpoint))
        global_step = json.loads((checkpoint / TRAINING_STATE_FILE).read_text())["global_step"]
    accelerator.init_trackers(config.output.run_name)
    total_parameters = sum(parameter.numel() for parameter in transformer.parameters())
    logger.info(
        "Training %d of %d transformer parameters with effective batch size %d for %d steps",
        sum(parameter.numel() for parameter in trainable_parameters),
        total_parameters,
        accumulation * accelerator.num_processes,
        total_updates,
    )
    metrics_path = run_dir / METRICS_FILE
    unwrapped = accelerator.unwrap_model(transformer)
    first_epoch = global_step // updates_per_epoch
    skipped_batches = (global_step % updates_per_epoch) * accumulation
    window_loss = torch.zeros((), device=accelerator.device)
    window_passes = 0
    window_start = time.monotonic()
    gradient_norm = torch.tensor(0.0)
    for epoch in range(first_epoch, math.ceil(total_updates / updates_per_epoch)):
        loader.set_epoch(epoch)
        batches = (
            accelerator.skip_first_batches(loader, skipped_batches)
            if epoch == first_epoch and skipped_batches
            else loader
        )
        for item in batches:
            with accelerator.accumulate(transformer):
                encodings = item.get("encodings") or encode_transition(
                    model, item, accelerator.device
                )
                loss = flow_matching_loss(
                    transformer,
                    move_encodings(encodings, accelerator.device),
                    sample_noise_level(config.flow_matching),
                    True,
                )
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    gradient_norm = accelerator.clip_grad_norm_(
                        trainable_parameters, config.optimization.max_grad_norm
                    )
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            window_loss += loss.detach()
            window_passes += 1
            if not accelerator.sync_gradients:
                continue
            global_step += 1
            if global_step % config.output.logging_steps == 0:
                elapsed = time.monotonic() - window_start
                record = {
                    "step": global_step,
                    "epoch": epoch,
                    "loss": accelerator.gather(window_loss / window_passes).mean().item(),
                    "learning_rate": lr_scheduler.get_last_lr()[0],
                    "grad_norm": float(gradient_norm),
                    "transitions_per_second": window_passes * accelerator.num_processes / elapsed,
                    "max_memory_allocated_gib": (
                        torch.cuda.max_memory_allocated() / 2**30
                        if torch.cuda.is_available()
                        else None
                    ),
                }
                accelerator.log(record, step=global_step)
                if accelerator.is_main_process:
                    append_metrics(metrics_path, record)
                window_loss = torch.zeros((), device=accelerator.device)
                window_passes = 0
                window_start = time.monotonic()
            if global_step % config.evaluation.eval_steps == 0 or global_step == total_updates:
                if accelerator.is_main_process:
                    validation_loss = compute_validation_loss(
                        unwrapped,
                        model,
                        datasets[1],
                        config.evaluation.validation_sigmas,
                        config.runtime.seed,
                        accelerator.device,
                    )
                    accelerator.log({"validation_loss": validation_loss}, step=global_step)
                    append_metrics(
                        metrics_path, {"step": global_step, "validation_loss": validation_loss}
                    )
                accelerator.wait_for_everyone()
            if global_step % config.output.save_steps == 0:
                save_training_checkpoint(
                    accelerator,
                    run_dir / CHECKPOINTS_DIR,
                    global_step,
                    config.output.save_total_limit,
                )
            if global_step >= total_updates:
                break
        if global_step >= total_updates:
            break
    adapter_dir = run_dir / ADAPTER_DIR
    if accelerator.is_main_process:
        save_visual_adapter(unwrapped, lora_config, adapter_dir)
        write_json(
            adapter_dir / TRAINING_METADATA_FILE,
            {
                "stage": "visual",
                "base_model": {
                    "model_id": config.model.model_id,
                    "revision": config.model.revision,
                },
                "prompt_set": config.model.prompt_set,
                "max_size": config.model.max_size,
                "padding_multiple": config.model.padding_multiple,
                "global_step": global_step,
            },
        )
    accelerator.wait_for_everyone()
    accelerator.end_training()
    return adapter_dir


@torch.no_grad()
def evaluate_visual_model(
    config: VisualTrainingConfig,
    adapter_dir: Path | None,
    split: str,
    output_dir: Path,
    model_settings: VisualModelSettings,
    sampling_steps: int,
    guidance_scale: float,
) -> dict:
    """Render fixed validation transitions with the official sampler and measure them.

    Samples are chosen by a seeded hash of their identifiers, and each uses a fixed seed. The
    current, expected, and generated screenshots are saved without padding, and every record
    compares the generation and the unchanged-input baseline with the expected screenshot
    globally and on changed and unchanged pixels. Generation passes through the official
    content gate, which may replace a refused sample with a placeholder image.

    Args:
        config: Visual training configuration with data, geometry, and evaluation settings.
        adapter_dir: Adapter to evaluate, or None to evaluate the base checkpoint.
        split: Split to sample from, usually `validation` or `test`.
        output_dir: Directory receiving images, `samples.jsonl`, and `summary.json`.
        model_settings: Checkpoint to evaluate, which may differ from the training checkpoint,
            for example the four-step Turbo model.
        sampling_steps: Denoising steps.
        guidance_scale: Classifier-free guidance scale.

    Returns:
        Summary with generation settings and averaged metrics.
    """
    samples, counts = select_visual_split(config, split)
    subset = order_deterministically(
        samples, config.runtime.seed, config.evaluation.generation_samples
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_from_repo(str(resolve_checkpoint_directory(model_settings)), device=str(device))
    if adapter_dir is not None:
        load_visual_adapter(model.transformer, adapter_dir)
        model.transformer.to(device, dtype=torch.bfloat16)
    model.eval()
    image_dir = output_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    for index, record in enumerate(subset.iter_rows(named=True)):
        current, expected, content_size = prepare_edit_pair(
            load_rgb_image(config.data.image_root / record["current_screenshot"]),
            load_rgb_image(config.data.image_root / record["next_screenshot"]),
            config.model.max_size,
            config.model.padding_multiple,
        )
        instruction = render_image_edit_prompt(config.model.prompt_set, record["text_description"])
        seed = config.evaluation.generation_seed + index
        generated = generate_edits(
            model,
            [instruction],
            [current],
            seeds=[seed],
            steps=sampling_steps,
            cfg=guidance_scale,
            heights=[current.height],
            widths=[current.width],
            device=str(device),
            vl_cond_long_edge=config.model.vl_condition_long_edge,
        )[0]
        content_box = (0, 0, *content_size)
        images = {
            "current": current.crop(content_box),
            "expected": expected.crop(content_box),
            "generated": generated.crop(content_box),
        }
        for name, image in images.items():
            image.save(image_dir / f"{index:04d}_{name}.png")
        records.append(
            {
                "index": index,
                "sample_id": record["sample_id"],
                "seed": seed,
                "instruction": instruction,
                "content_width": content_size[0],
                "content_height": content_size[1],
                "metrics": realization_metrics(
                    images["generated"],
                    images["expected"],
                    images["current"],
                    config.evaluation.change_threshold,
                ),
            }
        )
        logger.info("Rendered %d of %d samples", index + 1, subset.height)
    with (output_dir / "samples.jsonl").open("w", encoding="utf-8") as samples_file:
        for record in records:
            samples_file.write(json.dumps(record) + "\n")
    summary = {
        "adapter": str(adapter_dir) if adapter_dir is not None else None,
        "base_model": {"model_id": model_settings.model_id, "revision": model_settings.revision},
        "split": split,
        "selection": counts,
        "sampling_steps": sampling_steps,
        "guidance_scale": guidance_scale,
        "change_threshold": config.evaluation.change_threshold,
        "metrics": aggregate_metrics([record["metrics"] for record in records]),
    }
    write_json(output_dir / "summary.json", summary)
    return summary


def export_sdcpp_lora(adapter_dir: Path, output_path: Path) -> int:
    """Write a stable-diffusion.cpp LoRA file with explicit per-module alpha tensors.

    stable-diffusion.cpp applies plain PEFT tensors with scale 1, so each module receives an
    `alpha` scalar that restores the trained scale alpha / rank. Module names receive the
    `diffusion_model.` prefix that its Mage-Flow loader maps to the transformer.

    Args:
        adapter_dir: Adapter directory written by save_visual_adapter.
        output_path: Destination `.safetensors` file.

    Returns:
        Number of adapted modules.
    """
    lora_config = LoraConfig.from_pretrained(str(adapter_dir))
    state = load_file(adapter_dir / ADAPTER_WEIGHTS_FILE)
    modules = [
        name.removesuffix(".lora_A.weight") for name in state if name.endswith(".lora_A.weight")
    ]
    exported = {f"{SDCPP_PREFIX}{name}": tensor.contiguous() for name, tensor in state.items()}
    exported |= {
        f"{SDCPP_PREFIX}{module}.alpha": torch.tensor(float(lora_config.lora_alpha))
        for module in modules
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(exported, output_path)
    return len(modules)


def merge_visual_adapter(config: VisualTrainingConfig, adapter_dir: Path, output_dir: Path) -> None:
    """Merge LoRA updates into the transformer weights of a copy of the base repository.

    Each adapted weight becomes W + (alpha / rank) * B A, computed in float32 and stored in
    the original dtype. All other repository files are copied unchanged, and the base
    checkpoint is never modified. A nonempty output directory is refused.

    Args:
        config: Visual training configuration naming the base checkpoint.
        adapter_dir: Adapter directory written by save_visual_adapter.
        output_dir: Directory receiving the merged repository.
    """
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"{output_dir} is not empty.")
    source_dir = resolve_checkpoint_directory(config.model)
    lora_config = LoraConfig.from_pretrained(str(adapter_dir))
    if lora_config.use_rslora or lora_config.rank_pattern or lora_config.alpha_pattern:
        raise ValueError("Merging supports a single LoRA rank and alpha without rsLoRA.")
    adapter = load_file(adapter_dir / ADAPTER_WEIGHTS_FILE)
    weights = load_file(source_dir / TRANSFORMER_WEIGHTS)
    scale = lora_config.lora_alpha / lora_config.r
    for name in adapter:
        if not name.endswith(".lora_A.weight"):
            continue
        module = name.removesuffix(".lora_A.weight")
        weight_name = f"{module}.weight"
        if weight_name not in weights:
            raise ValueError(f"The base transformer has no weight {weight_name}.")
        update = adapter[f"{module}.lora_B.weight"].float() @ adapter[name].float()
        weights[weight_name] = (weights[weight_name].float() + scale * update).to(
            weights[weight_name].dtype
        )
    shutil.copytree(
        source_dir,
        output_dir,
        dirs_exist_ok=True,
        ignore=lambda directory, names: [
            name for name in names if Path(directory) / name == source_dir / TRANSFORMER_WEIGHTS
        ],
    )
    save_file(weights, output_dir / TRANSFORMER_WEIGHTS, metadata={"format": "pt"})
