import tomllib
from pathlib import Path
from typing import Annotated, Literal

from jinja2 import TemplateNotFound
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from prompts import environment
from training.prompt_templates import template_variables

CANONICAL_COLUMNS = (
    "sample_id",
    "trajectory_id",
    "step_id",
    "current_screenshot",
    "next_screenshot",
    "action",
    "gui_description",
    "text_description",
    "app_name",
    "label_quality",
    "label_verified",
    "label_confidence",
    "source",
    "label_source",
)
LABEL_QUALITY_LEVELS = ("high", "partial", "incorrect")
LabelQuality = Literal["high", "partial", "incorrect"]
RUN_NAME_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]*$"


class ConfigTable(BaseModel):
    """Immutable configuration table that rejects unknown keys."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class QualityFilter(ConfigTable):
    """Label-quality criteria applied to samples of one partition.

    Rows whose metadata is absent pass every criterion that is not configured, so the
    defaults keep all labeled samples except those explicitly marked incorrect.

    Attributes:
        allowed_quality: Keep only these `label_quality` levels when set, dropping unrated rows.
        excluded_quality: Drop rows whose `label_quality` is one of these levels.
        require_verified: Keep only rows whose `label_verified` is true.
        min_confidence: Keep only rows whose `label_confidence` is at least this value when set,
            dropping rows without a confidence.
    """

    allowed_quality: list[LabelQuality] | None = None
    excluded_quality: list[LabelQuality] = ["incorrect"]
    require_verified: bool = False
    min_confidence: float | None = Field(default=None, ge=0.0, le=1.0)


class ManifestSource(ConfigTable):
    """Source of records that already describe complete transitions.

    Attributes:
        format: Source adapter identifier.
        path: JSON Lines or Parquet file with one record per transition.
        columns: Canonical column names mapped to source column names; unmapped canonical
            columns are read under their own names when present.
        source_name: Provenance written to `source` when the records do not provide it.
    """

    format: Literal["manifest"]
    path: Path
    columns: dict[str, str] = {}
    source_name: str | None = None

    @field_validator("columns")
    @classmethod
    def check_canonical_keys(cls, columns: dict[str, str]) -> dict[str, str]:
        """Reject mappings whose keys are not canonical column names.

        Args:
            columns: Canonical column names mapped to source column names.

        Returns:
            The validated mapping.
        """
        unknown = sorted(set(columns) - set(CANONICAL_COLUMNS))
        if unknown:
            raise ValueError(f"Unknown canonical columns in mapping: {unknown}.")
        return columns


class AgentNetSource(ConfigTable):
    """AgentNet trajectories paired into transitions and joined with transition labels.

    Attributes:
        format: Source adapter identifier.
        trajectories: AgentNet JSON Lines file with one task and its `traj` steps per line.
        labels: Optional JSON Lines or Parquet file with one transition label per record.
        label_columns: Canonical column names mapped to label file column names.
        join_on: Canonical columns identifying a transition in both tables.
        source_name: Provenance written to `source`, such as the pinned dataset revision.
        action_format: `qwen3vl_tool_call` converts executable AgentNet actions into the tool
            calls the CUWM agent sends at inference; `agentnet_code` keeps `value.code`.
    """

    format: Literal["agentnet"]
    trajectories: Path
    labels: Path | None = None
    label_columns: dict[str, str] = {}
    join_on: list[str] = ["trajectory_id", "step_id"]
    source_name: str | None = None
    action_format: Literal["qwen3vl_tool_call", "agentnet_code"] = "qwen3vl_tool_call"

    @field_validator("label_columns")
    @classmethod
    def check_canonical_keys(cls, columns: dict[str, str]) -> dict[str, str]:
        """Reject mappings whose keys are not canonical column names.

        Args:
            columns: Canonical column names mapped to label file column names.

        Returns:
            The validated mapping.
        """
        unknown = sorted(set(columns) - set(CANONICAL_COLUMNS))
        if unknown:
            raise ValueError(f"Unknown canonical columns in mapping: {unknown}.")
        return columns

    @field_validator("join_on")
    @classmethod
    def check_join_columns(cls, join_on: list[str]) -> list[str]:
        """Require a nonempty join key made of transition identity columns.

        Args:
            join_on: Canonical columns identifying a transition.

        Returns:
            The validated join key.
        """
        identity_columns = {"sample_id", "trajectory_id", "step_id", "current_screenshot"}
        if not join_on or not set(join_on) <= identity_columns:
            raise ValueError(f"join_on must be a nonempty subset of {sorted(identity_columns)}.")
        return join_on


class CuwmExportSource(ConfigTable):
    """The CUWM annotation export joined against pinned AgentNet trajectory metadata.

    Attributes:
        format: Source adapter identifier.
        export_root: Directory containing the text and image JSONL splits.
        trajectories: Pinned AgentNet Ubuntu trajectories JSONL.
        image_variant: Keep original current images for text or paired edit images for vision.
        source_name: AgentNet revision provenance.
        label_source: Immutable annotation export provenance.
    """

    format: Literal["cuwm_export"]
    export_root: Path
    trajectories: Path
    image_variant: Literal["text", "edit"]
    source_name: str
    label_source: str


class SplitFractions(ConfigTable):
    """Target shares of trajectories assigned to each split.

    Attributes:
        train: Share of trajectories used for training.
        validation: Share of trajectories used for validation.
        test: Share of trajectories held out for testing.
    """

    train: float = Field(default=0.8, ge=0.0, le=1.0)
    validation: float = Field(default=0.1, ge=0.0, le=1.0)
    test: float = Field(default=0.1, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def check_total(self) -> SplitFractions:
        """Require the fractions to sum to one.

        Returns:
            The validated fractions.
        """
        if abs(self.train + self.validation + self.test - 1.0) > 1e-9:
            raise ValueError("Split fractions must sum to 1.")
        return self


class DataPreparationConfig(ConfigTable):
    """Configuration of the canonical transition manifest and its trajectory splits.

    Attributes:
        output_dir: Directory receiving the manifest, splits, report, and dataset metadata.
        image_root: Directory against which relative screenshot paths are resolved.
        seed: Salt of the trajectory split hash.
        decode_images: Fully decode every screenshot instead of reading only its header.
        workers: Number of threads used to inspect screenshots.
        source: Source adapter and its options.
        splits: Target trajectory shares when the source does not specify splits.
    """

    output_dir: Path
    image_root: Path
    seed: int = 2026
    decode_images: bool = True
    workers: int = Field(default=8, gt=0)
    source: Annotated[
        ManifestSource | AgentNetSource | CuwmExportSource, Field(discriminator="format")
    ]
    splits: SplitFractions = SplitFractions()


class DataSettings(ConfigTable):
    """Prepared dataset used by a trainer.

    Attributes:
        dataset_dir: Directory written by the data preparation script.
        image_root: Directory against which relative screenshot paths are resolved.
        train_quality: Label-quality criteria for training samples.
        eval_quality: Label-quality criteria for validation and test samples.
        dataset_version: Version recorded by the staged training archive.
    """

    dataset_dir: Path
    image_root: Path
    train_quality: QualityFilter = QualityFilter()
    eval_quality: QualityFilter = QualityFilter()
    dataset_version: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")


class LoraSettings(ConfigTable):
    """LoRA adapter hyperparameters.

    Attributes:
        rank: Rank of the low-rank update.
        alpha: Scaling numerator; the update is scaled by alpha divided by rank.
        dropout: Dropout probability applied to the adapter input.
        target_modules: Module names or one full-match regular expression selecting the
            linear layers that receive adapters.
    """

    rank: int = Field(gt=0)
    alpha: int = Field(gt=0)
    dropout: float = Field(default=0.0, ge=0.0, lt=1.0)
    target_modules: str | list[str]


class OptimizationSettings(ConfigTable):
    """Optimizer and schedule hyperparameters.

    Attributes:
        learning_rate: Peak AdamW learning rate of the adapter parameters.
        weight_decay: AdamW decoupled weight decay.
        epochs: Number of passes over the training split.
        max_steps: Optimizer steps overriding `epochs` when set.
        micro_batch_size: Samples per device and forward pass.
        gradient_accumulation_steps: Forward passes accumulated per optimizer step.
        warmup_ratio: Share of optimizer steps with linear warmup.
        scheduler: Learning-rate schedule after warmup.
        max_grad_norm: Gradient clipping norm.
    """

    learning_rate: float = Field(gt=0.0)
    weight_decay: float = Field(default=0.0, ge=0.0)
    epochs: float = Field(default=1.0, gt=0.0)
    max_steps: int | None = Field(default=None, gt=0)
    micro_batch_size: int = Field(default=1, gt=0)
    gradient_accumulation_steps: int = Field(default=1, gt=0)
    warmup_ratio: float = Field(default=0.0, ge=0.0, lt=1.0)
    scheduler: Literal["constant", "constant_with_warmup", "linear", "cosine"] = "cosine"
    max_grad_norm: float = Field(default=1.0, gt=0.0)


class RuntimeSettings(ConfigTable):
    """Execution settings independent of the model.

    Attributes:
        precision: Mixed-precision mode of trainable computation.
        gradient_checkpointing: Recompute activations in the backward pass to save memory.
        dataloader_workers: Background processes loading and preprocessing samples.
        pin_memory: Use page-locked host memory for faster host-to-device copies.
        seed: Seed of initialization, data order, dropout, and sampling.
        report_to: Additional tracking integrations, such as `tensorboard`; metrics are always
            written to the run directory.
        max_runtime_seconds: Wall-clock limit before requesting a final checkpoint.
        profile_warmup_steps: Optimizer steps excluded from steady-state estimates.
        colab_units_per_hour: User-supplied consumption rate for the current GPU.
    """

    precision: Literal["bf16", "fp16", "fp32"] = "bf16"
    gradient_checkpointing: bool = True
    dataloader_workers: int = Field(default=4, ge=0)
    pin_memory: bool = True
    seed: int = 2026
    report_to: list[str] = []
    max_runtime_seconds: float | None = Field(default=None, gt=0)
    profile_warmup_steps: int = Field(default=2, ge=0)
    colab_units_per_hour: float | None = Field(default=None, gt=0)


class OutputSettings(ConfigTable):
    """Run directory and checkpoint cadence.

    Attributes:
        output_dir: Parent directory of training runs.
        run_name: Run directory name, reused when resuming.
        logging_steps: Optimizer steps between metric records.
        save_steps: Optimizer steps between resumable checkpoints.
        save_total_limit: Number of most recent resumable checkpoints kept, or all when unset.
        persistent_dir: Optional mounted storage root for complete checkpoints and artifacts.
        checkpoint_interval_seconds: Optional wall-clock checkpoint cadence.
    """

    output_dir: Path
    run_name: str = Field(pattern=RUN_NAME_PATTERN)
    logging_steps: int = Field(default=10, gt=0)
    save_steps: int = Field(default=200, gt=0)
    save_total_limit: int | None = Field(default=3, gt=0)
    persistent_dir: Path | None = None
    checkpoint_interval_seconds: float | None = Field(default=900, gt=0)


class TextualModelSettings(ConfigTable):
    """Qwen3-VL checkpoint, prompt format, and input budget of the textual model.

    Attributes:
        model_id: Hugging Face repository or local directory of the base checkpoint.
        revision: Commit hash or tag of the base checkpoint.
        prompt_set: CUWM prompt template directory used at inference.
        attention_implementation: Attention kernel requested from transformers.
        min_pixels: Lower bound of resized screenshot pixels, set together with `max_pixels`,
            or the processor default when both are omitted.
        max_pixels: Upper bound of resized screenshot pixels, set together with `min_pixels`,
            or the processor default when both are omitted.
        max_sequence_length: Longest accepted tokenized example; longer examples fail.
        quantization: Base weight quantization; `nf4` enables QLoRA through bitsandbytes.
    """

    model_id: str
    revision: str
    prompt_set: str = "cuwm-qwen3vl"
    attention_implementation: Literal["sdpa", "flash_attention_2", "eager"] = "sdpa"
    min_pixels: int | None = Field(default=None, gt=0)
    max_pixels: int | None = Field(default=None, gt=0)
    max_sequence_length: int = Field(gt=0)
    quantization: Literal["none", "nf4"] = "none"

    @field_validator("prompt_set")
    @classmethod
    def check_prompt_set(cls, prompt_set: str) -> str:
        """Require the prompt set to provide the textual transition template.

        Args:
            prompt_set: CUWM prompt template directory.

        Returns:
            The validated prompt set.
        """
        try:
            environment.get_template(f"{prompt_set}/textual_state_transition.j2")
        except TemplateNotFound as error:
            raise ValueError(f"Prompt set {prompt_set!r} has no transition template.") from error
        return prompt_set

    @model_validator(mode="after")
    def check_pixel_bounds(self) -> TextualModelSettings:
        """Require min_pixels and max_pixels together, with min_pixels not above max_pixels.

        Returns:
            The validated settings.
        """
        if (self.min_pixels is None) != (self.max_pixels is None):
            raise ValueError("Set min_pixels and max_pixels together, or omit both.")
        if (
            self.min_pixels is not None
            and self.max_pixels is not None
            and self.min_pixels > self.max_pixels
        ):
            raise ValueError("min_pixels must not exceed max_pixels.")
        return self


class TextualEvaluationSettings(ConfigTable):
    """Validation cadence and generation-based evaluation of the textual model.

    Attributes:
        eval_steps: Optimizer steps between validation-loss evaluations.
        max_eval_samples: Validation samples used for the loss, or all when unset.
        generation_samples: Validation samples whose transitions are generated by the
            evaluation script.
        max_new_tokens: Generation limit, matching the inference client's `max_tokens`.
        generation_batch_size: Samples generated per forward pass.
    """

    eval_steps: int = Field(default=200, gt=0)
    max_eval_samples: int | None = Field(default=None, gt=0)
    generation_samples: int = Field(default=32, ge=0)
    max_new_tokens: int = Field(default=512, gt=0)
    generation_batch_size: int = Field(default=4, gt=0)


class BeliefSettings(ConfigTable):
    """Belief export that conditions the textual model on b_t, and the b_t training dropout.

    Attributes:
        export_path: JSON Lines belief export with one record per sample and tracker mode.
        mode: Belief tracker mode whose records condition the prompts.
        dropout: Probability that a training sample omits b_t, chosen once per sample.
    """

    export_path: Path
    mode: str = Field(default="structured", min_length=1)
    dropout: float = Field(default=0.5, ge=0.0, le=1.0)


class TextualTrainingConfig(ConfigTable):
    """Complete configuration of Qwen3-VL LoRA supervised fine-tuning.

    Attributes:
        model: Base checkpoint, prompt format, and input budget.
        data: Prepared dataset and label-quality filters.
        lora: Adapter hyperparameters.
        optimization: Optimizer and schedule.
        runtime: Precision, memory, data loading, and seed.
        evaluation: Validation and generation evaluation.
        output: Run directory and checkpoints.
        belief: Belief conditioning of the prompts, or None for prompts without b_t.
    """

    model: TextualModelSettings
    data: DataSettings
    lora: LoraSettings
    optimization: OptimizationSettings
    runtime: RuntimeSettings = RuntimeSettings()
    evaluation: TextualEvaluationSettings = TextualEvaluationSettings()
    output: OutputSettings
    belief: BeliefSettings | None = None

    @model_validator(mode="after")
    def check_belief_prompt(self) -> TextualTrainingConfig:
        """Require a transition template with a belief input when belief conditioning is set.

        Returns:
            The validated configuration.
        """
        template = f"{self.model.prompt_set}/textual_state_transition.j2"
        if self.belief is not None and "belief" not in template_variables(template):
            raise ValueError(f"Prompt set {self.model.prompt_set!r} has no belief input.")
        return self


class VisualModelSettings(ConfigTable):
    """FLUX.2-klein training and inference checkpoints and paired screenshot geometry.

    Attributes:
        model_id: Hugging Face repository or local directory of the undistilled checkpoint.
        revision: Commit hash or tag of the repository; ignored for local directories.
        inference_model_id: Distilled inference checkpoint receiving the adapter.
        inference_revision: Exact revision of the distilled checkpoint.
        prompt_set: CUWM prompt template directory providing `image_preservation.j2`.
        max_size: Longest-side cap applied to both screenshots, mirroring the image client's
            `max_size`, or None to keep the source resolution.
        padding_multiple: White right and bottom padding alignment, mirroring the image
            client's `padding_multiple`; a multiple of the 16-pixel VAE downsampling factor.
        max_sequence_length: Token budget of the frozen Qwen3 instruction encoder.
    """

    model_id: str
    revision: str
    inference_model_id: str
    inference_revision: str
    prompt_set: str = "cuwm-qwen3vl"
    max_size: int | None = Field(default=1360, gt=0)
    padding_multiple: int = Field(default=16, gt=0, multiple_of=16)
    max_sequence_length: int = Field(default=512, gt=0, le=512)

    @field_validator("prompt_set")
    @classmethod
    def check_prompt_set(cls, prompt_set: str) -> str:
        """Require the prompt set to provide the image-editing template.

        Args:
            prompt_set: CUWM prompt template directory.

        Returns:
            The validated prompt set.
        """
        try:
            environment.get_template(f"{prompt_set}/image_preservation.j2")
        except TemplateNotFound as error:
            raise ValueError(f"Prompt set {prompt_set!r} has no image-editing template.") from error
        return prompt_set


class FlowMatchingSettings(ConfigTable):
    """Index sampling distribution of the FLUX.2 flow-matching scheduler.

    Attributes:
        timestep_sampling: Distribution of the index before scaling to scheduler length.
        logit_mean: Mean of the normal variable whose sigmoid is u for `logit_normal`.
        logit_std: Standard deviation of that normal variable.
    """

    timestep_sampling: Literal["uniform", "logit_normal"] = "uniform"
    logit_mean: float = 0.0
    logit_std: float = Field(default=1.0, gt=0.0)


class LatentCacheSettings(ConfigTable):
    """Optional disk cache of frozen VAE latent modes and instruction embeddings.

    Attributes:
        enabled: Precompute frozen encodings once and train without loading the encoders on
            the accelerator.
        directory: Cache root; entries are keyed by model, preprocessing, prompt, label, and
            screenshot content, so changed inputs never reuse stale entries.
    """

    enabled: bool = False
    directory: Path | None = None

    @model_validator(mode="after")
    def check_directory(self) -> LatentCacheSettings:
        """Require a directory when the cache is enabled.

        Returns:
            The validated settings.
        """
        if self.enabled and self.directory is None:
            raise ValueError("An enabled latent cache requires a directory.")
        return self


class VisualEvaluationSettings(ConfigTable):
    """Validation loss and generation-based evaluation of the visual model.

    Attributes:
        eval_steps: Optimizer steps between validation-loss evaluations.
        max_eval_samples: Validation samples used for the loss, or all when unset.
        validation_sigmas: Fixed noise levels averaged by the deterministic validation loss.
        generation_samples: Validation samples rendered by the evaluation script.
        sampling_steps: Denoising steps of evaluation sampling.
        guidance_scale: Classifier-free guidance scale of evaluation sampling.
        generation_seed: Seed of evaluation noise.
        change_threshold: Largest per-channel difference in [0, 1] treated as unchanged when
            separating changed and unchanged regions.
    """

    eval_steps: int = Field(default=500, gt=0)
    max_eval_samples: int | None = Field(default=64, gt=0)
    validation_sigmas: list[float] = [0.25, 0.5, 0.75, 0.9]
    generation_samples: int = Field(default=4, ge=0)
    sampling_steps: int = Field(default=4, gt=0)
    guidance_scale: float = Field(default=1.0, ge=1.0)
    generation_seed: int = 2026
    change_threshold: float = Field(default=0.03, ge=0.0, lt=1.0)

    @field_validator("validation_sigmas")
    @classmethod
    def check_sigmas(cls, sigmas: list[float]) -> list[float]:
        """Require at least one noise level strictly between 0 and 1.

        Args:
            sigmas: Validation noise levels.

        Returns:
            The validated noise levels.
        """
        if not sigmas or not all(0.0 < sigma < 1.0 for sigma in sigmas):
            raise ValueError("validation_sigmas must be nonempty values in (0, 1).")
        return sigmas


class VisualTrainingConfig(ConfigTable):
    """Complete configuration of FLUX.2-klein paired editing LoRA fine-tuning.

    Attributes:
        model: Base checkpoint, prompt format, and screenshot geometry.
        data: Prepared dataset and label-quality filters.
        lora: Adapter hyperparameters for transformer modules.
        optimization: Optimizer and schedule; one transition per forward pass.
        flow_matching: Noise-level distribution of the training objective.
        cache: Optional disk cache of frozen encodings.
        runtime: Precision, memory, data loading, and seed.
        evaluation: Validation and generation evaluation.
        output: Run directory and checkpoints.
    """

    model: VisualModelSettings
    data: DataSettings
    lora: LoraSettings
    optimization: OptimizationSettings
    flow_matching: FlowMatchingSettings = FlowMatchingSettings()
    cache: LatentCacheSettings = LatentCacheSettings()
    runtime: RuntimeSettings = RuntimeSettings()
    evaluation: VisualEvaluationSettings = VisualEvaluationSettings()
    output: OutputSettings

    @model_validator(mode="after")
    def check_runtime_support(self) -> VisualTrainingConfig:
        """Require a single variable-size edit pair and the verified precision path.

        Returns:
            The validated configuration.
        """
        if self.optimization.micro_batch_size != 1:
            raise ValueError(
                "The visual trainer packs one transition per forward pass; use "
                "gradient_accumulation_steps to increase the effective batch size."
            )
        if self.runtime.precision != "bf16":
            raise ValueError("The FLUX.2 visual pipeline requires precision = 'bf16' (bfloat16).")
        return self


def load_toml(path: Path) -> dict:
    """Read a TOML configuration file.

    Args:
        path: Configuration file.

    Returns:
        Parsed TOML tables and values.
    """
    with path.open("rb") as config_file:
        return tomllib.load(config_file)


def load_data_preparation_config(path: Path) -> DataPreparationConfig:
    """Load and validate the data preparation configuration.

    Args:
        path: TOML configuration file.

    Returns:
        Validated data preparation configuration.
    """
    return DataPreparationConfig.model_validate(load_toml(path))


def load_textual_config(path: Path) -> TextualTrainingConfig:
    """Load and validate the textual model training configuration.

    Args:
        path: TOML configuration file.

    Returns:
        Validated textual training configuration.
    """
    return TextualTrainingConfig.model_validate(load_toml(path))


def load_visual_config(path: Path) -> VisualTrainingConfig:
    """Load and validate the visual model training configuration.

    Args:
        path: TOML configuration file.

    Returns:
        Validated visual training configuration.
    """
    return VisualTrainingConfig.model_validate(load_toml(path))
