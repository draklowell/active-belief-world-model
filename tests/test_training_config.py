from pathlib import Path

import pytest
from pydantic import ValidationError

from training.config import (
    DataPreparationConfig,
    TextualTrainingConfig,
    VisualTrainingConfig,
    load_data_preparation_config,
    load_textual_config,
    load_toml,
    load_visual_config,
)

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config" / "training"


def test_shipped_configurations_validate() -> None:
    """Load every training configuration in the repository without model dependencies."""
    data = load_data_preparation_config(CONFIG_DIR / "data.toml")
    textual = load_textual_config(CONFIG_DIR / "textual.toml")
    visual = load_visual_config(CONFIG_DIR / "visual.toml")
    assert data.seed == 2026
    inference = load_toml(CONFIG_DIR.parent / "inference-server.toml")
    assert textual.model.model_id == inference["vlm"]["model"]
    assert textual.model.revision == "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
    assert (
        textual.data.dataset_dir
        == load_data_preparation_config(CONFIG_DIR / "cuwm_export_text.toml").output_dir
    )
    assert visual.optimization.micro_batch_size == 1
    assert visual.model.inference_model_id == inference["diffusion"]["model"]
    assert (
        visual.data.dataset_dir
        == load_data_preparation_config(CONFIG_DIR / "cuwm_export_edit.toml").output_dir
    )


def test_unknown_keys_are_rejected() -> None:
    """Reject misspelled options instead of silently using defaults."""
    settings = load_toml(CONFIG_DIR / "textual.toml")
    settings["optimization"]["learning_rat"] = 1e-4
    with pytest.raises(ValidationError, match="learning_rat"):
        TextualTrainingConfig.model_validate(settings)


def test_split_fractions_must_sum_to_one() -> None:
    """Reject trajectory split fractions that do not partition the data."""
    settings = load_toml(CONFIG_DIR / "data.toml")
    settings["splits"] = {"train": 0.8, "validation": 0.1, "test": 0.2}
    with pytest.raises(ValidationError, match="sum to 1"):
        DataPreparationConfig.model_validate(settings)


def test_source_mapping_keys_must_be_canonical() -> None:
    """Reject column mappings that target unknown canonical fields."""
    settings = load_toml(CONFIG_DIR / "data.toml")
    settings["source"]["label_columns"] = {"transition": "description"}
    with pytest.raises(ValidationError, match="transition"):
        DataPreparationConfig.model_validate(settings)


def test_textual_pixel_bounds_and_prompt_set_are_checked() -> None:
    """Reject inverted pixel bounds and prompt sets without a transition template."""
    settings = load_toml(CONFIG_DIR / "textual.toml")
    settings["model"] |= {"min_pixels": 2048, "max_pixels": 1024}
    with pytest.raises(ValidationError, match="min_pixels"):
        TextualTrainingConfig.model_validate(settings)
    settings = load_toml(CONFIG_DIR / "textual.toml")
    settings["model"]["max_pixels"] = 1024 * 1024
    with pytest.raises(ValidationError, match="together"):
        TextualTrainingConfig.model_validate(settings)
    settings = load_toml(CONFIG_DIR / "textual.toml")
    settings["model"]["prompt_set"] = "qwen3vl"
    with pytest.raises(ValidationError, match="transition template"):
        TextualTrainingConfig.model_validate(settings)


@pytest.mark.parametrize(
    ("table", "key", "value", "message"),
    [
        ("optimization", "micro_batch_size", 2, "one transition per forward pass"),
        ("runtime", "precision", "fp16", "bfloat16"),
        ("model", "padding_multiple", 8, "multiple of 16"),
    ],
)
def test_visual_runtime_constraints(table: str, key: str, value: object, message: str) -> None:
    """Reject values outside the supported FLUX.2 paired edit path."""
    settings = load_toml(CONFIG_DIR / "visual.toml")
    settings[table][key] = value
    with pytest.raises(ValidationError, match=message):
        VisualTrainingConfig.model_validate(settings)


def test_enabled_cache_requires_directory() -> None:
    """Require a cache directory whenever latent caching is enabled."""
    settings = load_toml(CONFIG_DIR / "visual.toml")
    settings["cache"] = {"enabled": True}
    with pytest.raises(ValidationError, match="directory"):
        VisualTrainingConfig.model_validate(settings)


def test_quality_filter_defaults_work_without_metadata() -> None:
    """Default to excluding only labels explicitly marked incorrect."""
    settings = load_toml(CONFIG_DIR / "textual.toml")
    del settings["data"]["train_quality"]
    config = TextualTrainingConfig.model_validate(settings)
    assert config.data.train_quality.excluded_quality == ["incorrect"]
    assert config.data.train_quality.allowed_quality is None
    assert config.data.train_quality.min_confidence is None
