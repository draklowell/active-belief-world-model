import tomllib
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

CONDITIONS = {
    "no_history": "C0",
    "raw_history": "C1",
    "freeform": "C2",
    "structured": "C3",
    "evu": "C4",
}
BELIEF_CONDITIONS = ("freeform", "structured", "evu")
BASELINE_CONDITIONS = ("no_history", "raw_history")


class ConfigTable(BaseModel):
    """Immutable configuration table that rejects unknown keys."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class EndpointSettings(ConfigTable):
    """Request options of one model served behind an OpenAI-compatible endpoint.

    Attributes:
        model: Served model name.
        max_tokens: Maximum number of generated tokens per request.
        temperature: Sampling temperature.
        repetition_penalty: vLLM repetition penalty, or None to keep the server default.
        chat_template_kwargs: Options for the server's chat template, or None to send none.
        base_url_env: Environment variable holding the endpoint URL.
        api_key_env: Environment variable holding the endpoint API key.
        timeout: Request timeout in seconds.
    """

    model: str
    max_tokens: int = Field(gt=0)
    temperature: float = 0.0
    repetition_penalty: float | None = None
    chat_template_kwargs: dict | None = None
    base_url_env: str = "OPENAI_BASE_URL"
    api_key_env: str = "OPENAI_API_KEY"
    timeout: float = 600.0


class TransitionEvalConfig(ConfigTable):
    """Configuration of the offline transition-quality evaluation (E1).

    Attributes:
        textual_config: Textual training configuration whose sample selection is reused.
        trajectories: AgentNet JSON Lines file with the full trajectories.
        output_dir: Directory receiving one subdirectory of stage outputs per run.
        seed: Seed of the request sampler, the subset order, the control pairing and the
            bootstrap.
        history_steps: Number of earlier steps shown in the raw-history condition.
        concurrency: Maximum number of requests in flight per endpoint.
        bootstrap_resamples: Number of trajectory-clustered bootstrap resamples.
        late_step_threshold: Smallest step index of the late-step subgroup.
        policy_model: Textual world model pi_theta.
        belief_model: Belief tracker pi_lambda.
        judge_model: Judge of the main change.
    """

    textual_config: Path = Path("config/training/textual.toml")
    trajectories: Path = Path("data/raw/agentnet/agentnet_ubuntu_5k.jsonl")
    output_dir: Path = Path(".artifacts/transition-quality")
    seed: int = 2026
    history_steps: int = Field(default=4, ge=1)
    concurrency: int = Field(default=32, ge=1)
    bootstrap_resamples: int = Field(default=10000, ge=1)
    late_step_threshold: int = Field(default=3, ge=0)
    policy_model: EndpointSettings
    belief_model: EndpointSettings
    judge_model: EndpointSettings


def load_transition_eval_config(path: Path) -> TransitionEvalConfig:
    """Load and validate the transition-quality evaluation configuration.

    Args:
        path: TOML configuration file.

    Returns:
        Validated configuration.
    """
    with path.open("rb") as config_file:
        return TransitionEvalConfig.model_validate(tomllib.load(config_file))
