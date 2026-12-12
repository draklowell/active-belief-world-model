import logging
import math
import shutil
import time
from collections.abc import Callable, Iterator
from functools import partial
from pathlib import Path

import polars as pl
import torch
from accelerate import PartialState
from peft import LoraConfig, PeftModel, get_peft_model, get_peft_model_state_dict
from torch import nn
from torch.nn import functional
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoProcessor,
    AutoTokenizer,
    BitsAndBytesConfig,
    PreTrainedTokenizerBase,
    ProcessorMixin,
    Qwen3VLForConditionalGeneration,
    Trainer,
    TrainerCallback,
    TrainerControl,
    TrainerState,
    TrainingArguments,
    set_seed,
)
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLCausalLMOutputWithPast

from experiment_log import write_json
from training.beliefs import (
    attach_beliefs,
    condition_on_beliefs,
    count_belief_states,
    fingerprint_file,
    load_belief_export,
)
from training.config import LoraSettings, TextualModelSettings, TextualTrainingConfig
from training.images import load_rgb_image
from training.metrics import aggregate_metrics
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
from training.selection import select_textual_split
from training.sequences import IGNORE_INDEX, build_completion_labels, pad_right
from training.splits import order_deterministically
from training.transition_text import build_target_message, build_transition_messages

logger = logging.getLogger(__name__)

DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
END_OF_TURN_TOKEN = "<|im_end|>"
VISION_TOKENS = ("<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>")
SEQUENCE_KEYS = ("input_ids", "attention_mask", "mm_token_type_ids")
QUANTIZATION_SKIPPED_MODULES = ["visual", "lm_head"]
TRAINING_METADATA_FILE = "training_metadata.json"
CHECKPOINT_COMPLETE = "checkpoint_complete.json"
BEST_ADAPTER_DIRECTORY = "best_adapter"
VALIDATION_WITH_BELIEF = "with_belief"
VALIDATION_WITHOUT_BELIEF = "without_belief"
EVALUATION_METRICS = (
    "supervised_loss",
    "reached_token_limit",
    "prediction_tokens",
    "reference_characters",
    "prediction_characters",
    "reference_words",
    "prediction_words",
)


def load_text_processors(
    settings: TextualModelSettings,
) -> tuple[ProcessorMixin, PreTrainedTokenizerBase]:
    """Load the Qwen3-VL processor and tokenizer of the pinned checkpoint.

    Args:
        settings: Textual model settings with the checkpoint and revision.

    Returns:
        Processor for chat templates and multimodal encoding, and the matching tokenizer.
    """
    processor = AutoProcessor.from_pretrained(settings.model_id, revision=settings.revision)
    tokenizer = AutoTokenizer.from_pretrained(settings.model_id, revision=settings.revision)
    if tokenizer is None:
        raise ValueError(f"{settings.model_id} provides no loadable tokenizer.")
    return processor, tokenizer


def build_image_kwargs(settings: TextualModelSettings) -> dict:
    """Build processor keyword arguments that bound the resized screenshot area.

    Args:
        settings: Textual model settings with optional `min_pixels` and `max_pixels`, which
            are configured together.

    Returns:
        Empty mapping for the processor defaults, which the vLLM server also uses, or a
        `size` mapping with `shortest_edge` and `longest_edge` pixel bounds.
    """
    if settings.min_pixels is None or settings.max_pixels is None:
        return {}
    return {"size": {"shortest_edge": settings.min_pixels, "longest_edge": settings.max_pixels}}


class TransitionTextDataset(Dataset):
    """Textual transition examples encoded lazily for completion-only fine-tuning.

    Each example renders the inference prompt, attaches the current screenshot, appends the
    annotated transition as the assistant turn, and supervises only that turn up to its end
    token. Screenshots are read from disk when an example is requested.

    Args:
        samples: Selected manifest records.
        image_root: Directory against which relative screenshot paths are resolved.
        processor: Qwen3-VL processor with its chat template.
        tokenizer: Tokenizer of the same checkpoint.
        prompt_set: CUWM prompt template directory.
        image_kwargs: Processor keyword arguments from build_image_kwargs.
        max_sequence_length: Longest accepted example; longer examples fail when
            `should_enforce_max_length` is set.
        should_enforce_max_length: Fail on examples longer than `max_sequence_length` instead of
            returning them for length analysis.
    """

    def __init__(
        self,
        samples: pl.DataFrame,
        image_root: Path,
        processor: ProcessorMixin,
        tokenizer: PreTrainedTokenizerBase,
        prompt_set: str,
        image_kwargs: dict,
        max_sequence_length: int,
        should_enforce_max_length: bool = True,
    ) -> None:
        self.records = samples.to_dicts()
        self.image_root = image_root
        self.processor = processor
        self.tokenizer = tokenizer
        self.prompt_set = prompt_set
        self.image_kwargs = image_kwargs
        self.max_sequence_length = max_sequence_length
        self.should_enforce_max_length = should_enforce_max_length
        vocabulary = tokenizer.get_vocab()
        self.end_token_id = vocabulary[END_OF_TURN_TOKEN]
        self.excluded_token_ids = {vocabulary[token] for token in VISION_TOKENS}

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        messages = build_transition_messages(record, self.prompt_set)
        target = build_target_message(record["text_description"])
        prompt_text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        full_text = self.processor.apply_chat_template([*messages, target], tokenize=False)
        completion_text = full_text[len(prompt_text) :]
        if not full_text.startswith(prompt_text) or not completion_text.startswith(
            target["content"][0]["text"]
        ):
            raise ValueError(
                "The chat template does not place the target directly after the generation prompt."
            )
        image = load_rgb_image(self.image_root / record["current_screenshot"])
        encoding = self.processor(
            text=[full_text], images=[image], return_tensors="pt", **self.image_kwargs
        )
        input_ids = encoding["input_ids"][0].tolist()
        if self.should_enforce_max_length and len(input_ids) > self.max_sequence_length:
            raise ValueError(
                f"Sample {record['sample_id']} has {len(input_ids)} tokens, more than "
                f"max_sequence_length {self.max_sequence_length}; raise the limit or lower "
                "max_pixels instead of truncating the target."
            )
        completion_ids = self.tokenizer(completion_text, add_special_tokens=False)["input_ids"]
        labels = build_completion_labels(
            input_ids, completion_ids, self.end_token_id, self.excluded_token_ids
        )
        sequences = {key: encoding[key][0].tolist() for key in SEQUENCE_KEYS if key in encoding}
        return sequences | {
            "sample_id": record["sample_id"],
            "labels": labels,
            "pixel_values": encoding["pixel_values"],
            "image_grid_thw": encoding["image_grid_thw"],
        }


def collate_transition_batch(examples: list[dict], pad_token_id: int) -> dict[str, torch.Tensor]:
    """Pad token sequences on the right and concatenate image patches of a batch.

    Args:
        examples: Encoded examples from TransitionTextDataset.
        pad_token_id: Tokenizer padding token.

    Returns:
        Model inputs and preceding positions that predict supervised tokens.
    """
    padding_values = {
        "input_ids": pad_token_id,
        "attention_mask": 0,
        "mm_token_type_ids": 0,
        "labels": IGNORE_INDEX,
    }
    batch = {
        key: torch.tensor(pad_right([example[key] for example in examples], value))
        for key, value in padding_values.items()
        if key in examples[0]
    }
    batch["pixel_values"] = torch.cat([example["pixel_values"] for example in examples])
    batch["image_grid_thw"] = torch.cat([example["image_grid_thw"] for example in examples])
    batch["completion_positions"] = (
        batch["labels"][:, 1:].ne(IGNORE_INDEX).any(dim=0).nonzero(as_tuple=True)[0]
    )
    return batch


def completion_loss(
    model: nn.Module,
    inputs: dict[str, torch.Tensor],
    num_items_in_batch: torch.Tensor | int | None = None,
) -> tuple[torch.Tensor, Qwen3VLCausalLMOutputWithPast]:
    """Compute causal cross-entropy without projecting masked prompt positions into vocabulary.

    Args:
        model: Qwen3-VL with `logits_to_keep` support.
        inputs: Collated image, token, label, and supervision position tensors.
        num_items_in_batch: Supervised token count over an accumulation window, when training.

    Returns:
        Completion loss and model output with logits only at supervised prediction positions.
    """
    positions = inputs["completion_positions"]
    labels = inputs["labels"][:, positions + 1]
    model_inputs = {
        key: value for key, value in inputs.items() if key not in {"labels", "completion_positions"}
    }
    outputs = model(**model_inputs, logits_to_keep=positions, use_cache=False)
    logits = outputs.logits.float()
    loss = functional.cross_entropy(
        logits.flatten(end_dim=1),
        labels.flatten().to(logits.device),
        ignore_index=IGNORE_INDEX,
        reduction="mean" if num_items_in_batch is None else "sum",
    )
    if num_items_in_batch is not None:
        loss = loss / torch.as_tensor(num_items_in_batch, device=loss.device)
    return loss, outputs


def summarize_example_lengths(examples: list[dict]) -> list[dict]:
    """Reduce encoded examples to their total and supervised token counts.

    Args:
        examples: Encoded examples from TransitionTextDataset.

    Returns:
        One record per example with `sample_id`, `tokens`, and `supervised_tokens`.
    """
    return [
        {
            "sample_id": example["sample_id"],
            "tokens": len(example["input_ids"]),
            "supervised_tokens": sum(label != IGNORE_INDEX for label in example["labels"]),
        }
        for example in examples
    ]


def load_textual_model(
    settings: TextualModelSettings, precision: str, device_map: str | dict | None
) -> Qwen3VLForConditionalGeneration:
    """Load the pretrained Qwen3-VL checkpoint, optionally quantized for QLoRA.

    Args:
        settings: Textual model settings.
        precision: Computation precision name.
        device_map: Device placement passed to transformers, or None to load on the CPU.

    Returns:
        Pretrained model in evaluation mode.
    """
    dtype = DTYPES[precision]
    quantization_config = (
        BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
            llm_int8_skip_modules=QUANTIZATION_SKIPPED_MODULES,
        )
        if settings.quantization == "nf4"
        else None
    )
    return Qwen3VLForConditionalGeneration.from_pretrained(
        settings.model_id,
        revision=settings.revision,
        dtype=dtype,
        attn_implementation=settings.attention_implementation,
        quantization_config=quantization_config,
        device_map=device_map,
    )


def add_textual_lora(
    model: Qwen3VLForConditionalGeneration,
    settings: LoraSettings,
    is_quantized: bool,
    should_checkpoint_gradients: bool,
    revision: str | None = None,
) -> PeftModel:
    """Freeze the pretrained model and attach trainable LoRA adapters to the target modules.

    The vision encoder and multimodal mergers stay frozen unless the target modules select
    them explicitly.

    Args:
        model: Pretrained Qwen3-VL model.
        settings: LoRA hyperparameters and target modules.
        is_quantized: Prepare 4-bit base weights for adapter training.
        should_checkpoint_gradients: Make embedding outputs require gradients for checkpointing.
        revision: Pinned base revision stored in the adapter configuration.

    Returns:
        PEFT model whose only trainable parameters are the adapters.
    """
    model.requires_grad_(False)
    if is_quantized and not getattr(model, "is_loaded_in_4bit", False):
        raise ValueError("QLoRA requires a loaded 4-bit base model.")
    model.config.use_cache = False
    if should_checkpoint_gradients:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    lora_config = LoraConfig(
        r=settings.rank,
        lora_alpha=settings.alpha,
        lora_dropout=settings.dropout,
        target_modules=settings.target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    adapted = get_peft_model(model, lora_config, revision=revision)
    trainable = [name for name, parameter in adapted.named_parameters() if parameter.requires_grad]
    if not trainable or any(
        ".language_model." not in name or ".lora_" not in name for name in trainable
    ):
        raise ValueError("Textual fine-tuning must train only language-model LoRA projections.")
    return adapted


class RunMetricsRecorder(TrainerCallback):
    """Trainer callback that appends logs, peak GPU memory, and throughput to the run.

    Args:
        run_dir: Local run and checkpoint directory.
        config: Resolved training settings.
        monitor: Per-run timing and checkpoint cadence.
        stop_at_step: Optional absolute step used to interrupt a resume smoke test.
    """

    def __init__(
        self,
        run_dir: Path,
        config: TextualTrainingConfig,
        monitor: RunMonitor,
        stop_at_step: int | None,
    ) -> None:
        self.run_dir = run_dir
        self.config = config
        self.monitor = monitor
        self.stop_at_step = stop_at_step
        self.previous_time: float | None = None
        self.previous_tokens = 0

    def on_log(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        logs: dict | None = None,
        **kwargs: object,
    ) -> None:
        """Append the latest Trainer log record with resource metrics.

        Args:
            args: Training arguments.
            state: Trainer state with the global step and token count.
            control: Trainer control flags.
            logs: Metrics logged by the Trainer.
            kwargs: Remaining callback arguments.
        """
        if not state.is_world_process_zero:
            return
        now = time.monotonic()
        record = {"step": state.global_step, "epoch": state.epoch} | (logs or {})
        if torch.cuda.is_available():
            record["max_memory_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
        tokens = state.num_input_tokens_seen
        if self.previous_time is not None and now > self.previous_time:
            record["input_tokens_per_second"] = (tokens - self.previous_tokens) / (
                now - self.previous_time
            )
        self.previous_time = now
        self.previous_tokens = tokens
        append_metrics(self.run_dir / METRICS_FILE, record)
        if any(
            not math.isfinite(float(record[key]))
            for key in ("loss", "eval_loss", "grad_norm")
            if key in record
        ):
            raise RuntimeError(f"Nonfinite textual training metric at step {state.global_step}.")

    def on_step_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: object,
    ) -> TrainerControl:
        """Record timing and request checkpoints at validation or a run boundary."""
        if state.is_world_process_zero:
            self.monitor.finish_step(state.global_step, {"epoch": state.epoch})
        has_budget_expired = self.monitor.should_stop() or (
            self.stop_at_step is not None and state.global_step >= self.stop_at_step
        )
        if state.global_step >= state.max_steps or has_budget_expired:
            control.should_evaluate = True
            control.should_training_stop = True
        control.should_save |= control.should_evaluate or self.monitor.should_checkpoint()
        return control

    def on_save(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: object,
    ) -> None:
        """Mark a complete Trainer checkpoint and publish it with the best inference adapter."""
        if not state.is_world_process_zero:
            return
        started = time.monotonic()
        checkpoint = self.run_dir / CHECKPOINTS_DIR / f"{CHECKPOINT_PREFIX}{state.global_step}"
        if state.best_global_step == state.global_step:
            best = self.run_dir / BEST_ADAPTER_DIRECTORY
            best.mkdir(exist_ok=True)
            for name in ("adapter_config.json", "adapter_model.safetensors"):
                shutil.copy2(checkpoint / name, best / name)
            write_json(
                best / TRAINING_METADATA_FILE,
                {"global_step": state.global_step, "validation_loss": state.best_metric},
            )
        write_json(checkpoint / CHECKPOINT_COMPLETE, {"step": state.global_step})
        publish_checkpoint(self.run_dir, checkpoint, self.config.output)
        self.monitor.record_event("checkpoint", time.monotonic() - started)
        self.monitor.mark_checkpoint()


class CompletionTrainer(Trainer):
    """Hugging Face Trainer with sparse completion loss and stage timing."""

    def __init__(
        self,
        monitor: RunMonitor,
        model: PeftModel,
        args: TrainingArguments,
        data_collator: Callable[[list[dict]], dict[str, torch.Tensor]],
        train_dataset: Dataset,
        eval_dataset: Dataset | dict[str, Dataset],
        processing_class: ProcessorMixin,
        callbacks: list[TrainerCallback],
    ) -> None:
        super().__init__(
            model=model,
            args=args,
            data_collator=data_collator,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processing_class,
            callbacks=callbacks,
        )
        self.monitor = monitor
        self.model_accepts_loss_kwargs = True

    def compute_loss(
        self,
        model: nn.Module,
        inputs: dict[str, torch.Tensor],
        return_outputs: bool = False,
        num_items_in_batch: torch.Tensor | int | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, Qwen3VLCausalLMOutputWithPast]:
        """Normalize completion-token sums over the current accumulation window."""
        loss, outputs = completion_loss(model, inputs, num_items_in_batch)
        if self.args.average_tokens_across_devices and num_items_in_batch is not None:
            loss = loss * self.accelerator.num_processes
        return (loss, outputs) if return_outputs else loss

    def get_batch_samples(
        self, epoch_iterator: Iterator, num_batches: int, device: torch.device
    ) -> tuple[list, torch.Tensor | int | None]:
        """Time retrieval of microbatches and their loss normalization counts."""
        started = time.monotonic()
        batch = super().get_batch_samples(epoch_iterator, num_batches, device)
        if self.is_world_process_zero():
            self.monitor.record_event("dataloader", time.monotonic() - started)
        return batch

    def training_step(
        self,
        model: nn.Module,
        inputs: dict[str, torch.Tensor],
        num_items_in_batch: torch.Tensor | int | None = None,
    ) -> torch.Tensor:
        """Measure a forward and backward pass on the configured hardware."""
        self.monitor.start_microstep()
        loss = super().training_step(model, inputs, num_items_in_batch)
        self.monitor.finish_microstep(inputs["input_ids"].shape[0])
        return loss

    def evaluate(
        self,
        eval_dataset: Dataset | dict[str, Dataset] | None = None,
        ignore_keys: list[str] | None = None,
        metric_key_prefix: str = "eval",
    ) -> dict[str, float]:
        """Measure validation overhead and return the Trainer loss metrics.

        With named validation sets, the Trainer evaluates each set by its name and logs its
        loss under that name, and the mean of these losses is logged as the loss that selects
        the best adapter.
        """
        if isinstance(eval_dataset, str):
            return super().evaluate(eval_dataset, ignore_keys, metric_key_prefix)
        started = time.monotonic()
        metrics = super().evaluate(eval_dataset, ignore_keys, metric_key_prefix)
        datasets = self.eval_dataset if eval_dataset is None else eval_dataset
        if isinstance(datasets, dict):
            losses = [metrics[f"{metric_key_prefix}_{name}_loss"] for name in datasets]
            combined = {f"{metric_key_prefix}_loss": sum(losses) / len(losses)}
            self.log(combined)
            metrics |= combined
        if self.is_world_process_zero():
            self.monitor.record_event("validation", time.monotonic() - started)
        return metrics


class TextualProbeChecks(TrainerCallback):
    """Verify adapter updates and that the smoke optimizer leaves the backbone frozen."""

    def __init__(self, model: PeftModel) -> None:
        self.adapter_before = {
            name: tensor.detach().cpu().clone()
            for name, tensor in get_peft_model_state_dict(model).items()
        }
        self.frozen = {}
        self.has_finite_gradients = False
        self.model = model

    def on_train_begin(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: object,
    ) -> None:
        """Record mutation counters for all frozen tensors once placement is complete."""
        self.frozen = {
            name: (parameter, parameter._version)
            for name, parameter in self.model.named_parameters()
            if not parameter.requires_grad
        }

    def on_pre_optimizer_step(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: object,
    ) -> None:
        """Reject nonfinite adapter gradients or leaked frozen-parameter gradients."""
        gradients = []
        for parameter in self.model.parameters():
            if parameter.requires_grad and parameter.grad is not None:
                gradients.append(parameter.grad)
            elif not parameter.requires_grad and parameter.grad is not None:
                raise RuntimeError("The frozen Qwen3-VL backbone received a gradient.")
        if not gradients or not bool(
            torch.stack([grad.isfinite().all() for grad in gradients]).all()
        ):
            raise RuntimeError("Missing or nonfinite Qwen3-VL LoRA gradients.")
        self.has_finite_gradients |= bool(
            torch.stack([torch.count_nonzero(grad) > 0 for grad in gradients]).any()
        )

    def verify(self) -> None:
        """Require a real adapter update and unchanged frozen parameter tensors."""
        after = get_peft_model_state_dict(self.model)
        if not self.has_finite_gradients or not any(
            not torch.equal(tensor.detach().cpu(), self.adapter_before[name])
            for name, tensor in after.items()
        ):
            raise RuntimeError("The Qwen3-VL LoRA weights did not update.")
        parameters = dict(self.model.named_parameters())
        if any(
            parameters[name] is not parameter or parameter._version != version
            for name, (parameter, version) in self.frozen.items()
        ):
            raise RuntimeError("A frozen Qwen3-VL backbone tensor was modified.")


def build_textual_probe_config(config: TextualTrainingConfig, mode: str) -> TextualTrainingConfig:
    """Derive an independent bounded smoke, profile, or small-subset overfit run."""
    steps, eval_steps, batch_accumulation, eval_samples, generation_samples = {
        "smoke": (4, 2, 1, 1, 1),
        "profile": (5, 5, config.optimization.gradient_accumulation_steps, 1, 1),
        "overfit": (24, 8, 1, 4, 1),
    }[mode]
    return config.model_copy(
        update={
            "optimization": config.optimization.model_copy(
                update={"max_steps": steps, "gradient_accumulation_steps": batch_accumulation}
            ),
            "evaluation": config.evaluation.model_copy(
                update={
                    "eval_steps": eval_steps,
                    "max_eval_samples": eval_samples,
                    "generation_samples": generation_samples,
                    "generation_batch_size": 1,
                    "max_new_tokens": min(config.evaluation.max_new_tokens, 64),
                }
            ),
            "output": config.output.model_copy(
                update={
                    "run_name": f"{config.output.run_name}-{mode}",
                    "logging_steps": 1,
                    "save_steps": eval_steps,
                }
            ),
        }
    )


def build_training_arguments(config: TextualTrainingConfig, run_dir: Path) -> TrainingArguments:
    """Translate the textual training configuration into Trainer arguments.

    Args:
        config: Textual training configuration.
        run_dir: Run directory holding resumable checkpoints.

    Returns:
        Trainer arguments for completion-only LoRA fine-tuning.
    """
    optimization = config.optimization
    runtime = config.runtime
    return TrainingArguments(
        output_dir=str(run_dir / CHECKPOINTS_DIR),
        run_name=config.output.run_name,
        per_device_train_batch_size=optimization.micro_batch_size,
        per_device_eval_batch_size=optimization.micro_batch_size,
        gradient_accumulation_steps=optimization.gradient_accumulation_steps,
        learning_rate=optimization.learning_rate,
        weight_decay=optimization.weight_decay,
        num_train_epochs=optimization.epochs,
        max_steps=optimization.max_steps or -1,
        warmup_steps=optimization.warmup_ratio,
        lr_scheduler_type=optimization.scheduler,
        max_grad_norm=optimization.max_grad_norm,
        bf16=runtime.precision == "bf16",
        fp16=runtime.precision == "fp16",
        gradient_checkpointing=runtime.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        eval_strategy="steps",
        eval_steps=config.evaluation.eval_steps,
        save_strategy="steps",
        save_steps=config.output.save_steps,
        save_total_limit=config.output.save_total_limit,
        logging_steps=config.output.logging_steps,
        logging_first_step=True,
        report_to=runtime.report_to or "none",
        seed=runtime.seed,
        data_seed=runtime.seed,
        dataloader_num_workers=runtime.dataloader_workers,
        dataloader_pin_memory=runtime.pin_memory,
        dataloader_persistent_workers=runtime.dataloader_workers > 0,
        remove_unused_columns=False,
        label_names=["labels"],
        prediction_loss_only=True,
        ddp_find_unused_parameters=False,
        include_num_input_tokens_seen=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_nan_inf_filter=False,
    )


def train_textual_model(
    config: TextualTrainingConfig,
    should_resume: bool,
    mode: str = "train",
    stop_at_step: int | None = None,
) -> Path:
    """Fine-tune Qwen3-VL LoRA adapters on annotated textual transitions.

    Select training and validation transitions, record run metadata with dataset and prompt
    fingerprints, load the frozen base model with adapters, and train with the Hugging Face
    Trainer, which handles mixed precision, gradient accumulation, checkpointing, and
    single-GPU checkpointing. Resuming restores the adapter, optimizer, scheduler, step, and
    random state of the latest checkpoint after verifying that data and model are unchanged.
    With belief conditioning, every selected sample needs a belief record; training samples
    omit b_t by seeded dropout, and validation loss is measured with and without b_t on every
    sample and averaged to select the best adapter. Generated validation samples include b_t.

    Args:
        config: Textual training configuration.
        should_resume: Continue the run named in the configuration from its latest checkpoint.
        mode: Full training, a smoke run, a short profiling run, or a small-subset overfit probe.
        stop_at_step: Optional absolute step at which to simulate an interrupted smoke run.

    Returns:
        Directory of the final LoRA adapter.
    """
    cuda_environment = require_cuda(
        config.runtime.precision, config.model.attention_implementation, config.model.quantization
    )
    check_persistent_storage(config.output.persistent_dir)
    state = PartialState()
    if state.num_processes != 1 or torch.cuda.device_count() != 1:
        raise RuntimeError("Textual training uses one visible CUDA GPU. Set CUDA_VISIBLE_DEVICES.")
    if should_resume:
        restore_run(config.output)
    set_seed(config.runtime.seed)
    train_samples, train_counts = select_textual_split(config, "train")
    validation_samples, validation_counts = select_textual_split(config, "validation")
    validation_samples = order_deterministically(
        validation_samples, config.runtime.seed, config.evaluation.max_eval_samples
    )
    if train_samples.is_empty() or validation_samples.is_empty():
        raise ValueError(
            f"Training needs nonempty splits; train {train_counts}, "
            f"validation {validation_counts}."
        )
    if mode == "overfit":
        train_samples = order_deterministically(train_samples, config.runtime.seed, 4)
        validation_samples = train_samples
        train_counts = {"selected": train_samples.height}
        validation_counts = train_counts
    template = f"{config.model.prompt_set}/textual_state_transition.j2"
    run_metadata = describe_run(
        "textual",
        config,
        {
            "train": (train_samples, train_counts),
            "validation": (validation_samples, validation_counts),
        },
        template,
    )
    run_metadata["environment"]["cuda"] = cuda_environment
    belief_metadata = None
    if config.belief is not None:
        train_samples, validation_samples, belief_metadata = condition_on_beliefs(
            config.belief, train_samples, validation_samples, config.runtime.seed
        )
        run_metadata["belief"] = belief_metadata
        logger.info("Belief conditioning: %s", belief_metadata)
    run_dir = check_run_directory(config.output.output_dir, config.output.run_name, should_resume)
    check_resume_compatibility(run_dir, run_metadata)
    checkpoint = (
        latest_checkpoint(run_dir / CHECKPOINTS_DIR, CHECKPOINT_COMPLETE) if should_resume else None
    )
    if should_resume and checkpoint is None:
        raise FileNotFoundError(f"No complete textual checkpoint to resume in {run_dir}.")
    prepare_run_directory(config.output.output_dir, config.output.run_name, should_resume)
    record_run_metadata(run_dir, run_metadata, checkpoint)
    load_started = time.monotonic()
    processor, tokenizer = load_text_processors(config.model)
    image_kwargs = build_image_kwargs(config.model)
    build_dataset = partial(
        TransitionTextDataset,
        image_root=config.data.image_root,
        processor=processor,
        tokenizer=tokenizer,
        prompt_set=config.model.prompt_set,
        image_kwargs=image_kwargs,
        max_sequence_length=config.model.max_sequence_length,
    )
    train_dataset = build_dataset(train_samples)
    eval_dataset = (
        {
            VALIDATION_WITH_BELIEF: build_dataset(validation_samples),
            VALIDATION_WITHOUT_BELIEF: build_dataset(validation_samples.drop("belief")),
        }
        if belief_metadata is not None
        else build_dataset(validation_samples)
    )
    is_quantized = config.model.quantization == "nf4"
    model = load_textual_model(
        config.model,
        config.runtime.precision,
        {"": state.local_process_index} if is_quantized else None,
    )
    model = add_textual_lora(
        model,
        config.lora,
        is_quantized,
        config.runtime.gradient_checkpointing,
        config.model.revision,
    )
    arguments = build_training_arguments(config, run_dir)
    trainable_parameters, total_parameters = model.get_nb_trainable_parameters()
    logger.info(
        "Training %d of %d parameters with effective batch size %d on %d train and %d "
        "validation samples",
        trainable_parameters,
        total_parameters,
        arguments.per_device_train_batch_size
        * arguments.gradient_accumulation_steps
        * arguments.world_size,
        train_samples.height,
        validation_samples.height,
    )
    monitor = RunMonitor(run_dir, config)
    monitor.record_event("setup", time.monotonic() - load_started)
    probe_checks = TextualProbeChecks(model) if mode in {"smoke", "overfit"} else None
    callbacks: list[TrainerCallback] = [RunMetricsRecorder(run_dir, config, monitor, stop_at_step)]
    if probe_checks is not None:
        callbacks.append(probe_checks)
    trainer = CompletionTrainer(
        monitor=monitor,
        model=model,
        args=arguments,
        data_collator=partial(collate_transition_batch, pad_token_id=tokenizer.pad_token_id),
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=processor,
        callbacks=callbacks,
    )
    initial_loss = trainer.evaluate()["eval_loss"] if mode == "overfit" else None
    result = trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None)
    final_loss = next(
        (
            record["eval_loss"]
            for record in reversed(trainer.state.log_history)
            if "eval_loss" in record and record.get("step") == trainer.state.global_step
        ),
        None,
    )
    if final_loss is None:
        final_loss = trainer.evaluate()["eval_loss"]
    if probe_checks is not None:
        probe_checks.verify()
    adapter_dir = run_dir / ADAPTER_DIR
    model.save_pretrained(str(adapter_dir), safe_serialization=True)
    write_json(
        adapter_dir / TRAINING_METADATA_FILE,
        {
            "stage": "textual",
            "base_model": run_metadata["base_model"],
            "prompt_set": config.model.prompt_set,
            "global_step": trainer.state.global_step,
            "train_metrics": result.metrics,
            "validation_loss": final_loss,
            "best_validation_loss": trainer.state.best_metric,
            "best_step": trainer.state.best_global_step,
            "trainable_parameters": trainable_parameters,
            "total_parameters": total_parameters,
            "verified_adapter_update": probe_checks is not None,
        }
        | ({"belief": belief_metadata} if belief_metadata is not None else {}),
    )
    publish_run_artifacts(run_dir, config.output)
    if initial_loss is not None and final_loss >= initial_loss:
        raise RuntimeError("The bounded textual overfit probe did not reduce training-set loss.")
    if config.evaluation.generation_samples and mode != "profile":
        started = time.monotonic()
        best = run_dir / BEST_ADAPTER_DIRECTORY
        verify_and_select_textual_adapter(
            model, adapter_dir, best if best.is_dir() else adapter_dir
        )
        validation_dir = run_dir / "validation"
        validation_metrics = generate_textual_predictions(
            config, model, processor, tokenizer, validation_samples, validation_dir
        )
        if mode == "smoke" and not validation_metrics.get("nonempty_predictions"):
            raise RuntimeError("Textual smoke adapter did not generate a nonempty completion.")
        monitor.record_event("generation", time.monotonic() - started)
        publish_run_artifacts(run_dir, config.output)
    return adapter_dir


def scan_sequence_lengths(config: TextualTrainingConfig) -> pl.DataFrame:
    """Encode every selected training and validation example to measure its token counts.

    Only the processor is loaded, so this runs on the CPU without model weights. Examples are
    not limited by `max_sequence_length`, which lets the result show how many would fail.
    With belief conditioning, every example includes its b_t, the longest prompt the run can
    see, and a selected sample without a belief record fails.

    Args:
        config: Textual training configuration.

    Returns:
        One row per example with `split`, `sample_id`, `tokens`, and `supervised_tokens`, and
        with belief conditioning the `belief_characters` of its b_t.
    """
    processor, tokenizer = load_text_processors(config.model)
    image_kwargs = build_image_kwargs(config.model)
    beliefs = load_belief_export(config.belief) if config.belief is not None else None
    frames = []
    for split in ("train", "validation"):
        samples, _ = select_textual_split(config, split)
        if beliefs is not None:
            samples = attach_beliefs(samples, beliefs)
        dataset = TransitionTextDataset(
            samples,
            config.data.image_root,
            processor,
            tokenizer,
            config.model.prompt_set,
            image_kwargs,
            config.model.max_sequence_length,
            should_enforce_max_length=False,
        )
        loader = DataLoader(
            dataset,
            batch_size=8,
            num_workers=config.runtime.dataloader_workers,
            collate_fn=summarize_example_lengths,
        )
        rows = [row for batch in loader for row in batch]
        lengths = pl.DataFrame(
            rows,
            schema={"sample_id": pl.String, "tokens": pl.Int64, "supervised_tokens": pl.Int64},
        ).with_columns(pl.lit(split).alias("split"))
        if beliefs is not None:
            lengths = lengths.join(
                samples.select(
                    "sample_id", pl.col("belief").str.len_chars().alias("belief_characters")
                ),
                on="sample_id",
                how="left",
                validate="1:1",
                maintain_order="left",
            )
        frames.append(lengths)
    return pl.concat(frames)


def load_adapted_textual_model(
    config: TextualTrainingConfig, adapter_dir: Path | None
) -> Qwen3VLForConditionalGeneration | PeftModel:
    """Load the base model on the available accelerators with an optional trained adapter.

    Args:
        config: Textual training configuration.
        adapter_dir: Final or checkpoint adapter directory, or None for the base model.

    Returns:
        Model in evaluation mode.
    """
    require_cuda(
        config.runtime.precision, config.model.attention_implementation, config.model.quantization
    )
    model = load_textual_model(
        config.model, config.runtime.precision, {"": torch.cuda.current_device()}
    )
    if adapter_dir is not None:
        model = PeftModel.from_pretrained(model, adapter_dir)
    return model.eval()


def verify_and_select_textual_adapter(
    model: PeftModel, final_adapter: Path, generation_adapter: Path
) -> None:
    """Reload exported LoRA tensors on the resident base and activate the generation adapter."""
    expected = get_peft_model_state_dict(model)
    model.load_adapter(final_adapter, "verify_final", strict_adapter_check="error")
    reloaded = get_peft_model_state_dict(model, adapter_name="verify_final")
    if expected.keys() != reloaded.keys() or any(
        not torch.equal(tensor, reloaded[name]) for name, tensor in expected.items()
    ):
        raise RuntimeError("Reloaded textual adapter does not match the trained adapter.")
    if generation_adapter != final_adapter:
        model.load_adapter(generation_adapter, "verify_best", strict_adapter_check="error")
        model.set_adapter("verify_best")
    else:
        model.set_adapter("verify_final")
    model.eval()


@torch.no_grad()
def evaluate_textual_model(
    config: TextualTrainingConfig,
    adapter_dir: Path | None,
    split: str,
    output_dir: Path,
    should_condition_on_belief: bool = False,
) -> dict:
    """Generate transitions for a fixed subset and record losses, predictions, and references.

    Samples are chosen by a seeded hash of their identifiers, so every evaluation of a run
    and its baseline uses the same subset. Each record holds the supervised loss of the
    reference, the greedy prediction with the inference token limit, both texts, and their
    lengths. Lexical overlap is not computed, because it does not measure whether a
    predicted transition is semantically correct. Conditioning on b_t requires the belief
    table of the configuration and a belief record for every selected sample.

    Args:
        config: Textual training configuration.
        adapter_dir: Adapter to evaluate, or None to evaluate the base model.
        split: Split to sample from, usually `validation` or `test`.
        output_dir: Directory receiving `predictions.jsonl` and `summary.json`.
        should_condition_on_belief: Include the configured b_t in every prompt.

    Returns:
        Summary with averaged loss and length statistics, and the belief export with its
        counts of empty and unparsed beliefs when conditioned on b_t.
    """
    samples, counts = select_textual_split(config, split)
    belief_metadata = None
    if should_condition_on_belief:
        if config.belief is None:
            raise ValueError("Evaluation with b_t needs a [belief] table in the configuration.")
        samples = attach_beliefs(samples, load_belief_export(config.belief))
        belief_metadata = {
            "export_path": str(config.belief.export_path),
            "export_sha256": fingerprint_file(config.belief.export_path),
            "mode": config.belief.mode,
        } | count_belief_states(samples)
    processor, tokenizer = load_text_processors(config.model)
    model = load_adapted_textual_model(config, adapter_dir)
    metrics = generate_textual_predictions(config, model, processor, tokenizer, samples, output_dir)
    summary = {
        "adapter": str(adapter_dir) if adapter_dir is not None else None,
        "base_model": {"model_id": config.model.model_id, "revision": config.model.revision},
        "split": split,
        "selection": counts,
        "belief": belief_metadata,
        "metrics": metrics,
    }
    write_json(output_dir / "summary.json", summary)
    return summary


@torch.no_grad()
def generate_textual_predictions(
    config: TextualTrainingConfig,
    model: Qwen3VLForConditionalGeneration | PeftModel,
    processor: ProcessorMixin,
    tokenizer: PreTrainedTokenizerBase,
    samples: pl.DataFrame,
    output_dir: Path,
) -> dict:
    """Generate from current screenshots and save a deterministic set of predictions.

    Samples with a `belief` column are prompted with their b_t, which each record keeps.
    """
    subset = order_deterministically(
        samples, config.runtime.seed, config.evaluation.generation_samples
    )
    image_kwargs = build_image_kwargs(config.model)
    generate = getattr(model, "generate")
    dataset = TransitionTextDataset(
        subset,
        config.data.image_root,
        processor,
        tokenizer,
        config.model.prompt_set,
        image_kwargs,
        config.model.max_sequence_length,
        should_enforce_max_length=False,
    )
    pad_token_id = tokenizer.pad_token_id
    stop_token_ids = {dataset.end_token_id, pad_token_id}
    records = []
    batch_size = config.evaluation.generation_batch_size
    for start in range(0, subset.height, batch_size):
        batch_records = subset.slice(start, batch_size).to_dicts()
        losses = [
            completion_loss(
                model,
                {
                    key: value.to(model.device)
                    for key, value in collate_transition_batch(
                        [dataset[start + offset]], pad_token_id
                    ).items()
                },
            )[0].item()
            for offset in range(len(batch_records))
        ]
        prompts = [
            processor.apply_chat_template(
                build_transition_messages(record, config.model.prompt_set),
                tokenize=False,
                add_generation_prompt=True,
            )
            for record in batch_records
        ]
        images = [
            load_rgb_image(config.data.image_root / record["current_screenshot"])
            for record in batch_records
        ]
        inputs = processor(
            text=prompts,
            images=images,
            padding=True,
            padding_side="left",
            return_tensors="pt",
            **image_kwargs,
        ).to(model.device)
        generated = generate(
            **inputs,
            max_new_tokens=config.evaluation.max_new_tokens,
            do_sample=False,
            use_cache=True,
        )[:, inputs["input_ids"].shape[1] :]
        predictions = tokenizer.batch_decode(generated, skip_special_tokens=True)
        for record, loss, tokens, decoded in zip(
            batch_records, losses, generated.tolist(), predictions, strict=True
        ):
            prediction = decoded.strip()
            reference = record["text_description"].strip()
            screenshot = Path("screenshots") / f"{len(records):04d}.png"
            (output_dir / screenshot.parent).mkdir(parents=True, exist_ok=True)
            shutil.copy2(
                config.data.image_root / record["current_screenshot"], output_dir / screenshot
            )
            records.append(
                {
                    "sample_id": record["sample_id"],
                    "trajectory_id": record["trajectory_id"],
                    "step_id": record["step_id"],
                    "screenshot": screenshot.as_posix(),
                    "action": record["action"],
                    "gui_description": record["gui_description"],
                    "reference": reference,
                    "prediction": prediction,
                    "supervised_loss": loss,
                    "reached_token_limit": int(
                        not any(token in stop_token_ids for token in tokens)
                    ),
                    "prediction_tokens": sum(token != pad_token_id for token in tokens),
                    "reference_characters": len(reference),
                    "prediction_characters": len(prediction),
                    "reference_words": len(reference.split()),
                    "prediction_words": len(prediction.split()),
                }
                | ({"belief": record["belief"]} if "belief" in record else {})
            )
        logger.info("Evaluated %d of %d samples", len(records), subset.height)
    output_dir.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(records).write_ndjson(output_dir / "predictions.jsonl")
    metrics = {
        "samples": len(records),
        "nonempty_predictions": sum(bool(record["prediction"]) for record in records),
        **aggregate_metrics(
            [{key: record[key] for key in EVALUATION_METRICS} for record in records]
        ),
    }
    write_json(output_dir / "summary.json", metrics)
    return metrics


def merge_textual_adapter(
    config: TextualTrainingConfig, adapter_dir: Path, output_dir: Path
) -> None:
    """Merge a trained adapter into the base weights and save a standalone checkpoint.

    The merged checkpoint can be served by vLLM like the base model. The base checkpoint is
    never modified, and a nonempty output directory is refused.

    Args:
        config: Textual training configuration naming the base checkpoint.
        adapter_dir: Trained adapter directory.
        output_dir: Directory receiving the merged model and processor.
    """
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"{output_dir} is not empty.")
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        config.model.model_id,
        revision=config.model.revision,
        dtype=DTYPES[config.runtime.precision],
    )
    merged = PeftModel.from_pretrained(model, adapter_dir).merge_and_unload()
    merged.save_pretrained(output_dir, safe_serialization=True)
    AutoProcessor.from_pretrained(
        config.model.model_id, revision=config.model.revision
    ).save_pretrained(output_dir)
