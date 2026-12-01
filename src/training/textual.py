import logging
import time
from functools import partial
from pathlib import Path

import polars as pl
import torch
from accelerate import PartialState
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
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
)
from transformers.trainer import TRAINER_STATE_NAME

from experiment_log import write_json
from training.config import LoraSettings, TextualModelSettings, TextualTrainingConfig
from training.images import load_rgb_image
from training.metrics import aggregate_metrics
from training.runs import (
    ADAPTER_DIR,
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
        Model inputs with `input_ids`, `attention_mask`, `labels`, optional
        `mm_token_type_ids`, `pixel_values`, and `image_grid_thw`.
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
    return batch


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
) -> PeftModel:
    """Freeze the pretrained model and attach trainable LoRA adapters to the target modules.

    The vision encoder and multimodal mergers stay frozen unless the target modules select
    them explicitly.

    Args:
        model: Pretrained Qwen3-VL model.
        settings: LoRA hyperparameters and target modules.
        is_quantized: Prepare 4-bit base weights for adapter training.
        should_checkpoint_gradients: Make embedding outputs require gradients for checkpointing.

    Returns:
        PEFT model whose only trainable parameters are the adapters.
    """
    model.requires_grad_(False)
    if is_quantized:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=should_checkpoint_gradients,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
    elif should_checkpoint_gradients:
        model.enable_input_require_grads()
    lora_config = LoraConfig(
        r=settings.rank,
        lora_alpha=settings.alpha,
        lora_dropout=settings.dropout,
        target_modules=settings.target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    return get_peft_model(model, lora_config)


class RunMetricsRecorder(TrainerCallback):
    """Trainer callback that appends logs, peak GPU memory, and throughput to the run.

    Args:
        metrics_path: Metrics JSON Lines file of the run.
    """

    def __init__(self, metrics_path: Path) -> None:
        self.metrics_path = metrics_path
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
        append_metrics(self.metrics_path, record)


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
    )


def train_textual_model(config: TextualTrainingConfig, should_resume: bool) -> Path:
    """Fine-tune Qwen3-VL LoRA adapters on annotated textual transitions.

    Select training and validation transitions, record run metadata with dataset and prompt
    fingerprints, load the frozen base model with adapters, and train with the Hugging Face
    Trainer, which handles mixed precision, gradient accumulation, checkpointing, and
    distributed execution. Resuming restores the adapter, optimizer, scheduler, step, and
    random state of the latest checkpoint after verifying that data and model are unchanged.

    Args:
        config: Textual training configuration.
        should_resume: Continue the run named in the configuration from its latest checkpoint.

    Returns:
        Directory of the final LoRA adapter.
    """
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
    run_dir = check_run_directory(config.output.output_dir, config.output.run_name, should_resume)
    check_resume_compatibility(run_dir, run_metadata)
    checkpoint = (
        latest_checkpoint(run_dir / CHECKPOINTS_DIR, TRAINER_STATE_NAME) if should_resume else None
    )
    if should_resume and checkpoint is None:
        logger.warning("No complete checkpoint in %s; restarting the run from step 0", run_dir)
    state = PartialState()
    state.wait_for_everyone()
    if state.is_main_process:
        prepare_run_directory(config.output.output_dir, config.output.run_name, should_resume)
        record_run_metadata(run_dir, run_metadata, checkpoint)
    state.wait_for_everyone()
    processor, tokenizer = load_text_processors(config.model)
    image_kwargs = build_image_kwargs(config.model)
    datasets = [
        TransitionTextDataset(
            samples,
            config.data.image_root,
            processor,
            tokenizer,
            config.model.prompt_set,
            image_kwargs,
            config.model.max_sequence_length,
        )
        for samples in (train_samples, validation_samples)
    ]
    is_quantized = config.model.quantization == "nf4"
    model = load_textual_model(
        config.model,
        config.runtime.precision,
        {"": state.local_process_index} if is_quantized else None,
    )
    model = add_textual_lora(
        model, config.lora, is_quantized, config.runtime.gradient_checkpointing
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
        len(datasets[0]),
        len(datasets[1]),
    )
    trainer = Trainer(
        model=model,
        args=arguments,
        data_collator=partial(collate_transition_batch, pad_token_id=tokenizer.pad_token_id),
        train_dataset=datasets[0],
        eval_dataset=datasets[1],
        processing_class=processor,
        callbacks=[RunMetricsRecorder(run_dir / METRICS_FILE)],
    )
    result = trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None)
    final_metrics = trainer.evaluate()
    adapter_dir = run_dir / ADAPTER_DIR
    if trainer.is_world_process_zero():
        model.save_pretrained(str(adapter_dir), safe_serialization=True)
        write_json(
            adapter_dir / TRAINING_METADATA_FILE,
            {
                "stage": "textual",
                "base_model": {
                    "model_id": config.model.model_id,
                    "revision": config.model.revision,
                },
                "prompt_set": config.model.prompt_set,
                "global_step": trainer.state.global_step,
                "train_metrics": result.metrics,
                "validation_metrics": final_metrics,
                "trainable_parameters": trainable_parameters,
                "total_parameters": total_parameters,
            },
        )
    return adapter_dir


def scan_sequence_lengths(config: TextualTrainingConfig) -> pl.DataFrame:
    """Encode every selected training and validation example to measure its token counts.

    Only the processor is loaded, so this runs on the CPU without model weights. Examples are
    not limited by `max_sequence_length`, which lets the result show how many would fail.

    Args:
        config: Textual training configuration.

    Returns:
        One row per example with `split`, `sample_id`, `tokens`, and `supervised_tokens`.
    """
    processor, tokenizer = load_text_processors(config.model)
    image_kwargs = build_image_kwargs(config.model)
    frames = []
    for split in ("train", "validation"):
        samples, _ = select_textual_split(config, split)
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
        frames.append(
            pl.DataFrame(
                rows,
                schema={"sample_id": pl.String, "tokens": pl.Int64, "supervised_tokens": pl.Int64},
            ).with_columns(pl.lit(split).alias("split"))
        )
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
    model = load_textual_model(config.model, config.runtime.precision, "auto")
    if adapter_dir is not None:
        model = PeftModel.from_pretrained(model, adapter_dir)
    return model.eval()


@torch.no_grad()
def evaluate_textual_model(
    config: TextualTrainingConfig, adapter_dir: Path | None, split: str, output_dir: Path
) -> dict:
    """Generate transitions for a fixed subset and record losses, predictions, and references.

    Samples are chosen by a seeded hash of their identifiers, so every evaluation of a run
    and its baseline uses the same subset. Each record holds the supervised loss of the
    reference, the greedy prediction with the inference token limit, both texts, and their
    lengths. Lexical overlap is not computed, because it does not measure whether a
    predicted transition is semantically correct.

    Args:
        config: Textual training configuration.
        adapter_dir: Adapter to evaluate, or None to evaluate the base model.
        split: Split to sample from, usually `validation` or `test`.
        output_dir: Directory receiving `predictions.jsonl` and `summary.json`.

    Returns:
        Summary with averaged loss and length statistics.
    """
    samples, counts = select_textual_split(config, split)
    subset = order_deterministically(
        samples, config.runtime.seed, config.evaluation.generation_samples
    )
    processor, tokenizer = load_text_processors(config.model)
    image_kwargs = build_image_kwargs(config.model)
    model = load_adapted_textual_model(config, adapter_dir)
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
            model(
                **{
                    key: value.to(model.device)
                    for key, value in collate_transition_batch(
                        [dataset[start + offset]], pad_token_id
                    ).items()
                }
            ).loss.item()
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
            **inputs, max_new_tokens=config.evaluation.max_new_tokens, do_sample=False
        )[:, inputs["input_ids"].shape[1] :]
        predictions = tokenizer.batch_decode(generated, skip_special_tokens=True)
        for record, loss, tokens, decoded in zip(
            batch_records, losses, generated.tolist(), predictions, strict=True
        ):
            prediction = decoded.strip()
            reference = record["text_description"].strip()
            records.append(
                {
                    "sample_id": record["sample_id"],
                    "trajectory_id": record["trajectory_id"],
                    "step_id": record["step_id"],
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
            )
        logger.info("Evaluated %d of %d samples", len(records), subset.height)
    output_dir.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(records).write_ndjson(output_dir / "predictions.jsonl")
    summary = {
        "adapter": str(adapter_dir) if adapter_dir is not None else None,
        "base_model": {"model_id": config.model.model_id, "revision": config.model.revision},
        "split": split,
        "selection": counts,
        "metrics": aggregate_metrics(
            [{key: record[key] for key in EVALUATION_METRICS} for record in records]
        ),
    }
    write_json(output_dir / "summary.json", summary)
    return summary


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
