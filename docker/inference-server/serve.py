import logging
import os
import shlex
import signal
import subprocess
import sys
import time
import urllib.request

from decouple import Csv, config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
    stream=sys.stdout,
    force=True,
)

logger = logging.getLogger("serve")

MODEL_NAMES = ("vlm", "diffusion")
DEFAULT_SETTINGS = {
    "HOST": "0.0.0.0",
    "API_KEY": "",
    "VLM_MODEL": "Qwen/Qwen3-VL-8B-Instruct",
    "VLM_SERVED_MODEL_NAME": "qwen3-vl",
    "VLM_PORT": "8000",
    "VLM_MAX_MODEL_LEN": "60000",
    "VLM_TENSOR_PARALLEL_SIZE": "1",
    "VLM_GPU_MEMORY_UTILIZATION": "0.9",
    "VLM_ENFORCE_EAGER": "true",
    "VLM_CUDA_VISIBLE_DEVICES": "",
    "VLM_LORA_MODULES": "",
    "VLM_MAX_LORA_RANK": "16",
    "VLM_EXTRA_ARGS": "",
    "DIFFUSION_MODEL": "black-forest-labs/FLUX.2-klein-4B",
    "DIFFUSION_SERVED_MODEL_NAME": "flux2-klein",
    "DIFFUSION_PORT": "8001",
    "DIFFUSION_NUM_GPUS": "1",
    "DIFFUSION_CUDA_VISIBLE_DEVICES": "",
    "DIFFUSION_EXTRA_ARGS": "",
}
SHARED_GPU_VLM_MEMORY_UTILIZATION = "0.45"
HEALTH_TIMEOUT_SECONDS = 5
POLL_INTERVAL_SECONDS = 5
STOP_TIMEOUT_SECONDS = 30


def plan_gpu_layout(models: list[str], gpu_count: int) -> dict[str, str]:
    """Choose GPU placement defaults for the requested models on the detected GPUs.

    Both models on two or more GPUs get one dedicated GPU each. Both models on one GPU share
    it, with the VLM reserving less memory so the diffusion model fits. The VLM alone uses
    tensor parallelism over the largest power of two GPUs available.

    Args:
        models: Models to serve, a subset of `vlm` and `diffusion`.
        gpu_count: Number of GPUs visible to the server.

    Returns:
        Mapping of setting names to default values that replace the static defaults.
    """
    if models == ["vlm"]:
        return {"VLM_TENSOR_PARALLEL_SIZE": str(1 << (max(gpu_count, 1).bit_length() - 1))}
    if "vlm" not in models:
        return {}
    if gpu_count >= 2:
        return {"VLM_CUDA_VISIBLE_DEVICES": "0", "DIFFUSION_CUDA_VISIBLE_DEVICES": "1"}
    return {"VLM_GPU_MEMORY_UTILIZATION": SHARED_GPU_VLM_MEMORY_UTILIZATION}


def read_settings(models: list[str], gpu_count: int) -> dict[str, str]:
    """Read server settings from the environment, falling back to GPU-aware defaults.

    Args:
        models: Models to serve, a subset of `vlm` and `diffusion`.
        gpu_count: Number of GPUs visible to the server.

    Returns:
        Mapping of every setting name in `DEFAULT_SETTINGS` to its value.
    """
    defaults = DEFAULT_SETTINGS | plan_gpu_layout(models, gpu_count)
    return {name: str(config(name, default=value)) for name, value in defaults.items()}


def build_vlm_command(settings: dict[str, str]) -> list[str]:
    """Build the `vllm serve` command for the VLM.

    When `VLM_LORA_MODULES` lists `name=path` adapters, LoRA is enabled and each adapter is
    served under its name next to the base model, so clients select it by the request `model`.
    A path that is not local is downloaded by vLLM as a Hugging Face repository.

    Args:
        settings: Server settings from `read_settings`.

    Returns:
        Command arguments for the VLM server process.
    """
    api_key = settings["API_KEY"]
    lora_modules = shlex.split(settings["VLM_LORA_MODULES"])
    lora_args = [
        "--enable-lora",
        "--max-lora-rank",
        settings["VLM_MAX_LORA_RANK"],
        "--lora-modules",
        *lora_modules,
    ]
    return [
        "vllm",
        "serve",
        settings["VLM_MODEL"],
        "--host",
        settings["HOST"],
        "--port",
        settings["VLM_PORT"],
        "--served-model-name",
        settings["VLM_SERVED_MODEL_NAME"],
        "--max-model-len",
        settings["VLM_MAX_MODEL_LEN"],
        "--tensor-parallel-size",
        settings["VLM_TENSOR_PARALLEL_SIZE"],
        "--gpu-memory-utilization",
        settings["VLM_GPU_MEMORY_UTILIZATION"],
        *(["--enforce-eager"] if settings["VLM_ENFORCE_EAGER"].lower() == "true" else []),
        *(lora_args if lora_modules else []),
        *(["--api-key", api_key] if api_key else []),
        *shlex.split(settings["VLM_EXTRA_ARGS"]),
    ]


def build_diffusion_command(settings: dict[str, str]) -> list[str]:
    """Build the `vllm serve --omni` command for the image editing model.

    Args:
        settings: Server settings from `read_settings`.

    Returns:
        Command arguments for the diffusion server process.
    """
    api_key = settings["API_KEY"]
    served_model_name = settings["DIFFUSION_SERVED_MODEL_NAME"]
    return [
        "vllm",
        "serve",
        settings["DIFFUSION_MODEL"],
        "--omni",
        "--host",
        settings["HOST"],
        "--port",
        settings["DIFFUSION_PORT"],
        *(["--served-model-name", served_model_name] if served_model_name else []),
        "--num-gpus",
        settings["DIFFUSION_NUM_GPUS"],
        *(["--api-key", api_key] if api_key else []),
        *shlex.split(settings["DIFFUSION_EXTRA_ARGS"]),
    ]


def count_gpus() -> int:
    """Count the GPUs visible to this process with `nvidia-smi`.

    Returns:
        Number of listed GPUs.
    """
    result = subprocess.run(["nvidia-smi", "--list-gpus"], capture_output=True, text=True)
    return len(result.stdout.splitlines()) if result.returncode == 0 else 0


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


def start_server(command: list[str], devices: str) -> subprocess.Popen:
    """Start one inference server process, restricted to the given GPUs when set.

    Args:
        command: Server command arguments.
        devices: Comma-separated GPU indices, or an empty string for all GPUs.

    Returns:
        The running server process.
    """
    environment = {**os.environ, "VLLM_TORCH_COMPILE": config("VLLM_TORCH_COMPILE", default="0")}
    if devices:
        environment["CUDA_VISIBLE_DEVICES"] = devices
    masked_command = [
        "***" if index and command[index - 1] == "--api-key" else argument
        for index, argument in enumerate(command)
    ]
    logger.info("Starting %s", shlex.join(masked_command))
    return subprocess.Popen(command, env=environment)


def wait_until_healthy(process: subprocess.Popen, health_url: str) -> None:
    """Block until a server is healthy, exiting with its code if it stops during startup.

    Args:
        process: Server process being started.
        health_url: URL of the server's `/health` endpoint.
    """
    while not is_server_healthy(health_url):
        if process.poll() is not None:
            logger.error("Server exited during startup with code %d.", process.returncode)
            sys.exit(process.returncode)
        time.sleep(POLL_INTERVAL_SECONDS)


def stop_servers(processes: list[subprocess.Popen]) -> None:
    """Terminate running servers and wait for them, killing any that do not stop in time.

    Args:
        processes: Started server processes.
    """
    running = [process for process in processes if process.poll() is None]
    for process in running:
        process.terminate()
    for process in running:
        try:
            process.wait(timeout=STOP_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            process.kill()


def main() -> None:
    """Serve the configured models, starting the VLM first, until any server exits.

    The VLM starts first and must pass its health check before the diffusion model loads,
    because vLLM sizes its KV cache from the GPU memory free at startup. When any server
    exits, the others are stopped and the runtime exits with the same code.
    """
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    models = [name for name in config("MODELS", default="vlm,diffusion", cast=Csv()) if name]
    unknown_models = sorted(set(models) - set(MODEL_NAMES))
    if not models or unknown_models:
        raise ValueError(f"MODELS must list vlm and/or diffusion, not {unknown_models}.")
    gpu_count = count_gpus()
    settings = read_settings(models, gpu_count)
    logger.info("Serving %s on %d GPUs.", ", ".join(models), gpu_count)

    processes: list[subprocess.Popen] = []
    try:
        if "vlm" in models:
            vlm = start_server(build_vlm_command(settings), settings["VLM_CUDA_VISIBLE_DEVICES"])
            processes.append(vlm)
            wait_until_healthy(vlm, f"http://127.0.0.1:{settings['VLM_PORT']}/health")
            logger.info("VLM server is healthy.")
        if "diffusion" in models:
            processes.append(
                start_server(
                    build_diffusion_command(settings), settings["DIFFUSION_CUDA_VISIBLE_DEVICES"]
                )
            )
        while all(process.poll() is None for process in processes):
            time.sleep(POLL_INTERVAL_SECONDS)
        exit_code = next(process.returncode for process in processes if process.poll() is not None)
        logger.error("An inference server exited with code %d. Shutting down.", exit_code)
        sys.exit(exit_code)
    finally:
        stop_servers(processes)


if __name__ == "__main__":
    main()
