import argparse
import json
import logging
import os
import re
import subprocess
import sys
import time
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

from decouple import config

from inference_server.settings import (
    BACKENDS,
    DEFAULT_CONFIG_PATH,
    MODEL_NAMES,
    MODEL_PORTS,
    SERVE_SCRIPT_PATH,
    build_client_environment,
    build_server_environment,
    load_server_settings,
    read_secrets,
    validate_models,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
    stream=sys.stdout,
    force=True,
)

logger = logging.getLogger("host_inference_server")

KERNEL_DIR = Path(__file__).parent.parent / "src" / "kernels" / "inference-server"
CORE_PATH = KERNEL_DIR / "core.py"
CORE_TEMPLATE_PATH = KERNEL_DIR / "core.template.py"
TEMPLATE_PATH = KERNEL_DIR / "kernel-metadata.template.json"
RUNTIME_METADATA_PATH = KERNEL_DIR / "kernel-metadata.json"
HEALTH_TIMEOUT_SECONDS = 10


def read_kaggle_username() -> str:
    """Read the Kaggle username from the local Kaggle CLI configuration.

    Returns:
        The username string as configured in ~/.kaggle/kaggle.json.
    """
    result = subprocess.run(
        ["kaggle", "config", "view"],
        capture_output=True,
        text=True,
        check=True,
    )
    for line in result.stdout.splitlines():
        match = re.match(r"\s*-\s*username:\s*(\S+)", line)
        if match:
            return match.group(1)
    raise RuntimeError("Could not parse username from `kaggle config view` output.")


def embed_constant(source_code: str, name: str, value: str) -> str:
    """Replace a one-line `NAME: str = ...` definition with a string literal holding a value.

    Args:
        source_code: Python code containing the definition.
        name: Name of the module-level string constant.
        value: Text to embed, serialized as a JSON string literal that Python also parses.

    Returns:
        Updated source code.
    """
    updated_code, count = re.subn(
        rf"^{name}: str = .*$",
        lambda _: f"{name}: str = {json.dumps(value)}",
        source_code,
        flags=re.MULTILINE,
    )
    if count == 0:
        raise RuntimeError(f"{name} definition not found in kernel template code.")
    return updated_code


def read_vllm_version(image: str) -> str:
    """Derive the `vllm` and `vllm-omni` package version from the vLLM-Omni image tag.

    Args:
        image: Registry image such as `vllm/vllm-omni:v0.30.0`.

    Returns:
        Package version such as `0.30.0`.
    """
    return image.rpartition(":")[2].removeprefix("v")


def write_kernel_core(
    settings: dict[str, Any], hostname: str, models: list[str], secrets: dict[str, str]
) -> None:
    """Generate core.py by embedding the kernel settings and `serve.py` into the template.

    Args:
        settings: Configuration from `load_server_settings`.
        hostname: Tailscale hostname of the kernel.
        models: Models to serve.
        secrets: Server secrets from `read_secrets`.
    """
    kernel_settings = {
        "hostname": hostname,
        "tailscale_auth_key": config("TAILSCALE_AUTH_KEY", default=""),
        "vllm_version": read_vllm_version(settings["image"]),
        "server_environment": build_server_environment(settings, models, secrets),
    }
    source_code = CORE_TEMPLATE_PATH.read_text()
    source_code = embed_constant(source_code, "KERNEL_SETTINGS", json.dumps(kernel_settings))
    source_code = embed_constant(source_code, "SERVE_SCRIPT", SERVE_SCRIPT_PATH.read_text())
    CORE_PATH.write_text(source_code)
    logger.info("Embedded settings and serve.py into %s.", CORE_PATH)


def log_client_environment(base_urls: dict[str, str]) -> None:
    """Log the client variables and current health of each served model.

    Args:
        base_urls: Mapping of served model names to server URLs without the `/v1` suffix.
    """
    for (name, url), (variable, api_url) in zip(
        base_urls.items(), build_client_environment(base_urls).items()
    ):
        status = "ready" if is_server_healthy(f"{url}/health") else "starting"
        logger.info("%s=%s (%s %s)", variable, api_url, name, status)


def is_server_healthy(health_url: str) -> bool:
    """Check whether a vLLM server answers its health endpoint.

    Args:
        health_url: URL of the server's `/health` endpoint.

    Returns:
        True when the endpoint responds with a success status.
    """
    try:
        with urllib.request.urlopen(health_url, timeout=HEALTH_TIMEOUT_SECONDS):
            return True
    except OSError:
        return False


def build_tailscale_base_urls(hostname: str, models: list[str]) -> dict[str, str]:
    """Build the tailnet URLs of the models served by a Kaggle or Colab kernel.

    Args:
        hostname: Tailscale hostname of the kernel.
        models: Served models.

    Returns:
        Mapping of model names to server URLs.
    """
    return {name: f"http://{hostname}:{MODEL_PORTS[name]}" for name in models}


def patch_metadata(username: str, kernel_slug: str, accelerator: str) -> dict:
    """Build a runtime kernel-metadata dict by patching the committed template.

    Args:
        username: Kaggle username to prefix the kernel id.
        kernel_slug: Kaggle kernel slug (the part after the username).
        accelerator: Kaggle machine shape string (e.g. "NvidiaTeslaT4").

    Returns:
        Patched metadata dictionary ready to serialize as kernel-metadata.json.
    """
    template = json.loads(TEMPLATE_PATH.read_text())
    template["id"] = f"{username}/{kernel_slug}"
    template["machine_shape"] = accelerator
    return template


def run_kaggle(args: argparse.Namespace, settings: dict[str, Any], models: list[str]) -> None:
    """Push and monitor a Kaggle kernel, deleting it on interrupt.

    Args:
        args: Parsed CLI arguments.
        settings: Configuration from `load_server_settings`.
        models: Models to serve.
    """
    kaggle_settings = settings["kaggle"]
    username = read_kaggle_username()
    logger.info("Detected Kaggle username: %s", username)
    write_kernel_core(settings, kaggle_settings["hostname"], models, read_secrets())

    accelerator = args.gpu or kaggle_settings["accelerator"]
    metadata = patch_metadata(username, args.session, accelerator)
    RUNTIME_METADATA_PATH.write_text(json.dumps(metadata, indent=2))

    kernel_ref = f"{username}/{args.session}"
    logger.info("Pushing kernel %s on %s...", kernel_ref, accelerator)
    subprocess.run(["kaggle", "kernels", "push", "-p", str(KERNEL_DIR)], check=True)
    logger.info("Kernel pushed. Monitoring (press Ctrl-C to stop and delete the kernel)...")
    base_urls = build_tailscale_base_urls(kaggle_settings["hostname"], models)
    try:
        while True:
            result = subprocess.run(
                ["kaggle", "kernels", "status", kernel_ref], capture_output=True, text=True
            )
            logger.info("[kaggle status] %s", result.stdout.strip())
            log_client_environment(base_urls)
            time.sleep(args.poll_interval)
    except KeyboardInterrupt:
        logger.info("Interrupted. Deleting kernel %s...", kernel_ref)
        subprocess.run(["kaggle", "kernels", "delete", kernel_ref, "--yes"])
        logger.info("Kernel deleted.")


def parse_colab_accelerator(accelerator: str) -> list[str]:
    """Translate a `<type>/<model>` accelerator into `colab run` options.

    Args:
        accelerator: `cpu`, or an accelerator type and model such as `gpu/a100`.

    Returns:
        Command line options such as `["--gpu", "a100"]`, or none for `cpu`.
    """
    if accelerator == "cpu":
        return []
    accelerator_type, accelerator_model = accelerator.split("/", 1)
    return [f"--{accelerator_type}", accelerator_model]


def stop_colab_session(session_name: str) -> None:
    """Stop and remove a Colab session via the Colab CLI.

    Args:
        session_name: The name or identifier of the session to remove.
    """
    logger.info("Stopping Colab session '%s'...", session_name)
    subprocess.run(["colab", "stop", "-s", session_name], check=False)
    logger.info("Colab session '%s' stopped.", session_name)


def run_colab(args: argparse.Namespace, settings: dict[str, Any], models: list[str]) -> None:
    """Run core.py via the Colab CLI and stream its output.

    Args:
        args: Parsed CLI arguments.
        settings: Configuration from `load_server_settings`.
        models: Models to serve.
    """
    colab_settings = settings["colab"]
    write_kernel_core(settings, colab_settings["hostname"], models, read_secrets())
    accelerator = parse_colab_accelerator(args.gpu or colab_settings["accelerator"])
    high_mem = ["--high-mem"] if args.should_request_high_mem else []
    for variable, url in build_client_environment(
        build_tailscale_base_urls(colab_settings["hostname"], models)
    ).items():
        logger.info("%s=%s", variable, url)

    session_name = args.session
    logger.info("Starting Colab run (session=%s)...", session_name)
    process = subprocess.Popen(
        [
            "colab",
            "run",
            *accelerator,
            *high_mem,
            "--timeout",
            "0",
            "-s",
            session_name,
            str(CORE_PATH),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )

    try:
        if process.stdout is not None:
            for line in process.stdout:
                decoded_line = line.decode(errors="replace").rstrip()
                logger.info("[colab] %s", decoded_line)
                match = re.match(
                    r"^\[colab\] Session READY \(([^)]+)\). Executing", decoded_line, re.IGNORECASE
                )
                if match:
                    session_name = match.group(1)
        process.wait()
        if process.returncode != 0:
            logger.error("Colab run exited with code %d.", process.returncode)
            sys.exit(process.returncode)
    except KeyboardInterrupt:
        logger.info("Interrupted. Terminating Colab run...")
        process.terminate()
        process.wait()
        logger.info("Colab run terminated.")
    finally:
        stop_colab_session(session_name)


def build_vastai_offer_query(vastai_settings: dict[str, Any]) -> str:
    """Build the `vastai search offers` query for the configured GPU and image requirements.

    Args:
        vastai_settings: The `[vastai]` table with `gpu`, `num_gpus`, `disk`, and
            `min_cuda_version`.

    Returns:
        Offer query string.
    """
    return (
        f"gpu_name={vastai_settings['gpu']} num_gpus={vastai_settings['num_gpus']} "
        f"disk_space>={vastai_settings['disk']} "
        f"cuda_max_good>={vastai_settings['min_cuda_version']} rentable=true"
    )


def format_vastai_env(environment: dict[str, str]) -> str:
    """Format the server environment and port mappings as a `vastai create instance --env` value.

    Vast.ai splits the value on whitespace, so values containing whitespace are rejected. Empty
    values, such as an empty `extra_args` array, are omitted so `serve.py` keeps its defaults.

    Args:
        environment: Server environment from `build_server_environment`.

    Returns:
        Docker-style `-e NAME=VALUE` and `-p PORT:PORT` options.
    """
    for name, value in environment.items():
        if re.search(r"\s", value):
            raise ValueError(f"Vast.ai cannot pass {name}={value!r}; use a single-token value.")
    variables = [f"-e {name}={value}" for name, value in environment.items() if value]
    ports = [f"-p {port}:{port}" for port in MODEL_PORTS.values()]
    return " ".join([*variables, *ports])


def parse_vastai_base_urls(instance: dict[str, Any], models: list[str]) -> dict[str, str]:
    """Read the public URLs of the served models from a `vastai show instance` record.

    Args:
        instance: Instance record with `actual_status`, `public_ipaddr`, and Docker `ports`.
        models: Served models.

    Returns:
        Mapping of model names to server URLs, or an empty mapping until the instance runs.
    """
    ports = instance.get("ports") or {}
    if instance.get("actual_status") != "running" or not ports:
        return {}
    address = instance["public_ipaddr"].strip()
    return {
        name: f"http://{address}:{ports[f'{MODEL_PORTS[name]}/tcp'][0]['HostPort']}"
        for name in models
    }


def run_vastai_command(arguments: list[str]) -> Any:
    """Run a Vast.ai CLI command with JSON output.

    Args:
        arguments: Arguments after `vastai`, without `--raw`.

    Returns:
        Parsed JSON output.
    """
    result = subprocess.run(["vastai", *arguments, "--raw"], capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"vastai {' '.join(arguments[:2])} failed: {result.stderr.strip()}")
    return json.loads(result.stdout)


def run_vastai(args: argparse.Namespace, settings: dict[str, Any], models: list[str]) -> None:
    """Rent the cheapest matching Vast.ai offer, monitor the server, and destroy it on exit.

    Args:
        args: Parsed CLI arguments.
        settings: Configuration from `load_server_settings`.
        models: Models to serve.
    """
    secrets = read_secrets()
    if not secrets["API_KEY"]:
        raise ValueError("Vast.ai exposes public ports; set INFERENCE_SERVER_API_KEY.")
    vastai_settings = settings["vastai"] | {
        key: value
        for key, value in {"gpu": args.gpu, "num_gpus": args.num_gpus}.items()
        if value is not None
    }
    query = build_vastai_offer_query(vastai_settings)
    offers = run_vastai_command(["search", "offers", query, "-o", "dph"])
    if not offers:
        raise RuntimeError(f"No Vast.ai offers match {query!r}.")
    offer = offers[0]
    logger.info(
        "Renting offer %s: %dx %s at $%.3f/h.",
        offer["id"],
        offer["num_gpus"],
        offer["gpu_name"],
        offer["dph_total"],
    )
    environment = build_server_environment(settings, models, secrets)
    created = run_vastai_command(
        [
            "create",
            "instance",
            str(offer["id"]),
            "--image",
            vastai_settings["image"],
            "--disk",
            str(vastai_settings["disk"]),
            "--label",
            args.session,
            "--env",
            format_vastai_env(environment),
            "--cancel-unavail",
        ]
    )
    instance_id = str(created["new_contract"])
    logger.info("Created instance %s. Press Ctrl-C to destroy it.", instance_id)
    try:
        while True:
            instance = run_vastai_command(["show", "instance", instance_id])
            logger.info("[vastai status] %s", instance.get("actual_status"))
            if base_urls := parse_vastai_base_urls(instance, models):
                log_client_environment(base_urls)
            time.sleep(args.poll_interval)
    except KeyboardInterrupt:
        logger.info("Interrupted.")
    finally:
        logger.info("Destroying instance %s...", instance_id)
        subprocess.run(["vastai", "destroy", "instance", instance_id, "--yes"], check=False)


def read_modal_base_urls(servers: dict[str, Any], models: list[str]) -> dict[str, str]:
    """Read the URLs of the Modal servers of the served models.

    Args:
        servers: Mapping of model names to Modal Servers of a running or deployed app.
        models: Served models.

    Returns:
        Mapping of model names to server URLs.
    """
    base_urls = {name: servers[name].get_url() for name in models}
    if missing := [name for name, url in base_urls.items() if url is None]:
        raise RuntimeError(f"Modal reported no URL for {', '.join(missing)}.")
    return {name: url for name, url in base_urls.items() if url is not None}


def run_modal(args: argparse.Namespace, settings: dict[str, Any], models: list[str]) -> None:
    """Start an ephemeral Modal app and monitor it until interrupted, or deploy it.

    The Modal app reads its configuration path and GPU override when it is imported, so
    they are set in the environment first.

    Args:
        args: Parsed CLI arguments.
        settings: Configuration from `load_server_settings`.
        models: Models whose servers are reported and kept warm.
    """
    os.environ["INFERENCE_SERVER_CONFIG"] = str(Path(args.config).resolve())
    if args.gpu:
        os.environ["INFERENCE_SERVER_GPU"] = args.gpu
    import modal

    from inference_server import modal_app

    with modal.enable_output():
        if args.deploy:
            modal_app.app.deploy()
            base_urls = read_modal_base_urls(modal_app.SERVERS, models)
            log_client_environment(base_urls)
            return
        with modal_app.app.run():
            base_urls = read_modal_base_urls(modal_app.SERVERS, models)
            logger.info("Modal app %s running. Press Ctrl-C to stop it.", modal_app.app.name)
            try:
                while True:
                    log_client_environment(base_urls)
                    time.sleep(args.poll_interval)
            except KeyboardInterrupt:
                logger.info("Interrupted. Stopping Modal app...")


BACKEND_RUNNERS: dict[str, Callable[[argparse.Namespace, dict[str, Any], list[str]], None]] = {
    "kaggle": run_kaggle,
    "colab": run_colab,
    "vastai": run_vastai,
    "modal": run_modal,
}


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the inference server launcher."""
    parser = argparse.ArgumentParser(
        description="Launch the VLM and image editing inference servers on a GPU backend."
    )
    parser.add_argument("--backend", choices=BACKENDS, required=True, help="GPU backend.")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Inference server TOML configuration (default: config/inference-server.toml).",
    )
    parser.add_argument(
        "--gpu",
        help="GPU in the backend's own naming, overriding the backend table: a Kaggle machine "
        "shape, a Colab accelerator such as gpu/a100, a Vast.ai gpu_name, or a Modal GPU type "
        "used by both Modal servers.",
    )
    parser.add_argument("--num-gpus", type=int, help="Vast.ai GPU count override.")
    parser.add_argument(
        "--high-mem",
        dest="should_request_high_mem",
        action="store_true",
        help="Request the Colab high-RAM machine shape, needed for the A100 80GB (colab only).",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=MODEL_NAMES,
        help="Models to serve, overriding the backend table.",
    )
    parser.add_argument(
        "--session",
        default="inference-server",
        help="Colab session, Kaggle kernel slug, or Vast.ai label (default: inference-server).",
    )
    parser.add_argument(
        "--deploy",
        action="store_true",
        help="Deploy a persistent Modal app instead of an ephemeral one.",
    )
    parser.add_argument(
        "--poll-interval",
        type=int,
        default=30,
        help="Seconds between status and health checks (default: 30).",
    )
    return parser.parse_args()


def main() -> None:
    """Load the configuration and launch the selected backend."""
    args = parse_args()
    settings = load_server_settings(args.config)
    models = validate_models(args.models or settings[args.backend]["models"])
    logger.info("Launching %s on %s...", ", ".join(models), args.backend)
    BACKEND_RUNNERS[args.backend](args, settings, models)


if __name__ == "__main__":
    main()
