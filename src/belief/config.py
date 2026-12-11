import tomllib
from pathlib import Path
from typing import Any

from belief.tracker import BELIEF_MODES, BeliefTracker
from experiment_log import ModelRole
from world_models.backends.openai_text import OpenAITextModel


def load_belief_config(path: str | Path) -> dict[str, Any]:
    """Load the belief tracker configuration from TOML.

    Args:
        path: Path to the belief configuration file.

    Returns:
        Mapping with the root `mode` and `model` and the other OpenAITextModel options.
    """
    with Path(path).open("rb") as config_file:
        settings = tomllib.load(config_file)
    if settings.get("mode") not in BELIEF_MODES:
        raise ValueError(f"Belief configuration requires a mode among {BELIEF_MODES}.")
    if not isinstance(settings.get("model"), str):
        raise ValueError("Belief configuration requires a model string.")
    return settings


def build_belief_tracker(settings: dict[str, Any]) -> BeliefTracker:
    """Compose a belief tracker with its OpenAI-compatible VLM client.

    Args:
        settings: Mapping of the mode and client options from load_belief_config.

    Returns:
        Belief tracker in the configured mode, requesting the configured served model, which
        may be a base model or the name of a LoRA adapter on the same vLLM server, and
        recording its requests with the `belief` role.
    """
    client_settings = settings.copy()
    mode = client_settings.pop("mode")
    return BeliefTracker(OpenAITextModel(**client_settings, role=ModelRole.BELIEF), mode)
