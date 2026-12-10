import shlex
import tomllib
from pathlib import Path
from typing import Any

from decouple import config

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "inference-server.toml"
SERVE_SCRIPT_PATH = REPO_ROOT / "docker" / "inference-server" / "serve.py"
MODEL_NAMES = ("vlm", "diffusion")
BACKENDS = ("kaggle", "colab", "vastai", "modal")
MODEL_PORTS = {"vlm": 8000, "diffusion": 8001}
CLIENT_URL_VARIABLES = {"vlm": "OPENAI_BASE_URL", "diffusion": "IMAGE_BASE_URL"}
ENVIRONMENT_PREFIXES = {"vlm": "VLM", "diffusion": "DIFFUSION"}


def load_server_settings(path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load and validate the inference server configuration from TOML.

    Args:
        path: Path to the inference server configuration file.

    Returns:
        Mapping with the root `image`, model tables `vlm` and `diffusion` of `vllm serve`
        options, and one table of launch options per backend.
    """
    with Path(path).open("rb") as config_file:
        settings = tomllib.load(config_file)
    if not isinstance(settings.get("image"), str):
        raise ValueError("Inference server configuration requires a root image string.")
    for table in (*MODEL_NAMES, *BACKENDS):
        if not isinstance(settings.get(table), dict):
            raise ValueError(f"Inference server configuration requires a [{table}] table.")
    for name in MODEL_NAMES:
        if not isinstance(settings[name].get("model"), str):
            raise ValueError(f"Inference server configuration requires {name}.model.")
    for backend in BACKENDS:
        validate_models(settings[backend].get("models", []))
    return settings


def validate_models(models: list[str]) -> list[str]:
    """Require a nonempty selection of known models without duplicates.

    Args:
        models: Model names selected for a deployment.

    Returns:
        The same model names in canonical order, the VLM first.
    """
    if not models or len(set(models)) != len(models) or not set(models) <= set(MODEL_NAMES):
        raise ValueError(f"models must list {' and/or '.join(MODEL_NAMES)}, not {models}.")
    return [name for name in MODEL_NAMES if name in models]


def format_environment_value(value: Any) -> str:
    """Format a TOML value as an environment variable value read by the server runtime.

    Args:
        value: TOML boolean, number, string, or array of strings.

    Returns:
        Lowercase booleans, shell-quoted joined arrays, and other values as strings.
    """
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, list):
        return shlex.join(value)
    return str(value)


def build_server_environment(
    settings: dict[str, Any], models: list[str], secrets: dict[str, str]
) -> dict[str, str]:
    """Translate the model tables into the environment variables read by `serve.py`.

    Each option `<key>` of the `[vlm]` or `[diffusion]` table becomes `VLM_<KEY>` or
    `DIFFUSION_<KEY>`, so `vlm.max_model_len` becomes `VLM_MAX_MODEL_LEN`.

    Args:
        settings: Configuration from `load_server_settings`.
        models: Models to serve, a subset of `vlm` and `diffusion`.
        secrets: Mapping of `API_KEY` and `HF_TOKEN` to values; empty values are omitted.

    Returns:
        Mapping of environment variable names to values, including `MODELS`.
    """
    environment = {"MODELS": ",".join(models)}
    for name in models:
        prefix = ENVIRONMENT_PREFIXES[name]
        environment |= {
            f"{prefix}_{key.upper()}": format_environment_value(value)
            for key, value in settings[name].items()
        }
    return environment | {name: value for name, value in secrets.items() if value}


def read_secrets() -> dict[str, str]:
    """Read the secrets passed to the inference servers from the environment or `.env`.

    Returns:
        Mapping of `API_KEY` (from `INFERENCE_SERVER_API_KEY`) and `HF_TOKEN` to their values,
        which are empty strings when unset.
    """
    return {
        "API_KEY": config("INFERENCE_SERVER_API_KEY", default=""),
        "HF_TOKEN": config("HF_TOKEN", default=""),
    }


def build_client_environment(base_urls: dict[str, str]) -> dict[str, str]:
    """Map the served models' base URLs to the client variables read by the agents and CUWM.

    Args:
        base_urls: Mapping of served model names to server URLs without the `/v1` suffix.

    Returns:
        Mapping of `OPENAI_BASE_URL` and `IMAGE_BASE_URL` to OpenAI-compatible API base URLs.
    """
    return {CLIENT_URL_VARIABLES[name]: f"{url}/v1" for name, url in base_urls.items()}
