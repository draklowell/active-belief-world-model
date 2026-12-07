import subprocess
from pathlib import Path, PurePosixPath

import modal
from decouple import config

from inference_server.settings import (
    DEFAULT_CONFIG_PATH,
    MODEL_PORTS,
    SERVE_SCRIPT_PATH,
    build_server_environment,
    load_server_settings,
    read_secrets,
)

CONTAINER_CONFIG_PATH = PurePosixPath("/root/config/inference-server.toml")
CONTAINER_SERVE_SCRIPT_PATH = PurePosixPath("/root/serve.py")
CONFIG_PATH = (
    Path(config("INFERENCE_SERVER_CONFIG", default=str(DEFAULT_CONFIG_PATH)))
    if modal.is_local()
    else Path(CONTAINER_CONFIG_PATH)
)
SETTINGS = load_server_settings(CONFIG_PATH)
MODAL_SETTINGS = SETTINGS["modal"]
GPU_OVERRIDE = config("INFERENCE_SERVER_GPU", default="")

IMAGE = (
    modal.Image.from_registry(SETTINGS["image"])
    .entrypoint([])
    .pip_install("python-decouple==3.8")
    .add_local_file(SERVE_SCRIPT_PATH, str(CONTAINER_SERVE_SCRIPT_PATH))
    .add_local_file(CONFIG_PATH, str(CONTAINER_CONFIG_PATH))
    .add_local_python_source("inference_server")
)
SECRETS = [modal.Secret.from_dict(dict(read_secrets()))]
VOLUMES: dict[str | PurePosixPath, modal.Volume | modal.CloudBucketMount] = {
    "/root/.cache/huggingface": modal.Volume.from_name("huggingface-cache", create_if_missing=True),
    "/root/.cache/vllm": modal.Volume.from_name("vllm-cache", create_if_missing=True),
}

app = modal.App(MODAL_SETTINGS["app_name"])


def start_serve_script() -> subprocess.Popen:
    """Start the shared server runtime with the environment configured for this container.

    Returns:
        The running `serve.py` process.
    """
    return subprocess.Popen(["python3", str(CONTAINER_SERVE_SCRIPT_PATH)])


@app.server(
    gpu=GPU_OVERRIDE or MODAL_SETTINGS["vlm_gpu"],
    port=MODEL_PORTS["vlm"],
    env=dict(build_server_environment(SETTINGS, ["vlm"], {})),
    image=IMAGE,
    secrets=SECRETS,
    volumes=VOLUMES,
    scaledown_window=MODAL_SETTINGS["scaledown_window"],
    startup_timeout=MODAL_SETTINGS["startup_timeout"],
    max_containers=MODAL_SETTINGS["max_containers"],
    unauthenticated=True,
    include_source=False,
)
class VlmServer:
    """Modal Server running the Qwen3-VL OpenAI Chat Completions endpoint on one GPU."""

    @modal.enter()
    def start_server(self) -> None:
        """Start the VLM through the shared server runtime."""
        self.process = start_serve_script()

    @modal.exit()
    def stop_server(self) -> None:
        """Terminate the server runtime, which stops the VLM, and wait for it to exit."""
        self.process.terminate()
        self.process.wait()


@app.server(
    gpu=GPU_OVERRIDE or MODAL_SETTINGS["diffusion_gpu"],
    port=MODEL_PORTS["diffusion"],
    env=dict(build_server_environment(SETTINGS, ["diffusion"], {})),
    image=IMAGE,
    secrets=SECRETS,
    volumes=VOLUMES,
    scaledown_window=MODAL_SETTINGS["scaledown_window"],
    startup_timeout=MODAL_SETTINGS["startup_timeout"],
    max_containers=MODAL_SETTINGS["max_containers"],
    unauthenticated=True,
    include_source=False,
)
class DiffusionServer:
    """Modal Server running the vLLM-Omni OpenAI Image Edits endpoint on one GPU."""

    @modal.enter()
    def start_server(self) -> None:
        """Start the image editing model through the shared server runtime."""
        self.process = start_serve_script()

    @modal.exit()
    def stop_server(self) -> None:
        """Terminate the server runtime, which stops the model, and wait for it to exit."""
        self.process.terminate()
        self.process.wait()


SERVERS = {"vlm": VlmServer, "diffusion": DiffusionServer}
