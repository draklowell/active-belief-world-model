import polars as pl

from training.config import TextualTrainingConfig, VisualTrainingConfig
from training.manifest import load_manifest, select_samples
from training.transition_text import required_textual_columns

VISUAL_REQUIRED_COLUMNS = ("text_description",)


def select_textual_split(
    config: TextualTrainingConfig, split: str
) -> tuple[pl.DataFrame, dict[str, int]]:
    """Select the prepared transitions of one split that the textual stage can use.

    Args:
        config: Textual training configuration.
        split: Split name; `train` uses the training quality filter and other splits the
            evaluation filter.

    Returns:
        Transitions with the labels the prompt set needs, and their selection counts.
    """
    criteria = config.data.train_quality if split == "train" else config.data.eval_quality
    return select_samples(
        load_manifest(config.data.dataset_dir),
        split,
        criteria,
        required_textual_columns(config.model.prompt_set),
    )


def select_visual_split(
    config: VisualTrainingConfig, split: str
) -> tuple[pl.DataFrame, dict[str, int]]:
    """Select the prepared transitions of one split that the visual stage can use.

    Args:
        config: Visual training configuration.
        split: Split name; `train` uses the training quality filter and other splits the
            evaluation filter.

    Returns:
        Labeled transitions whose screenshots have equal sizes, and their selection counts.
    """
    criteria = config.data.train_quality if split == "train" else config.data.eval_quality
    return select_samples(
        load_manifest(config.data.dataset_dir),
        split,
        criteria,
        VISUAL_REQUIRED_COLUMNS,
        should_require_equal_sizes=True,
    )
