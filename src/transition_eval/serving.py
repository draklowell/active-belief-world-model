import logging
import os
import signal
import subprocess
import time
from pathlib import Path

import httpx

logger = logging.getLogger(__name__)

QWEN_REPOSITORY = "Qwen/Qwen3-VL-8B-Instruct"
QWEN_REVISION = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
JUDGE_REPOSITORY = "mistralai/Mistral-Small-3.2-24B-Instruct-2506"
JUDGE_REVISION = "95a6d26c4bfb886c58daf9d3f7332c857cb27b43"
QWEN_SERVED_NAME = "qwen3-vl"
JUDGE_SERVED_NAME = "judge"
LORA_RANK = 16
SEED = 2026
FOREIGN_ENVIRONMENT = ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT")


def build_qwen_command(
    vllm: Path, model_dir: Path, adapters: dict[str, Path], port: int = 8000
) -> list[str]:
    """Build the vLLM command serving Qwen3-VL and its LoRA adapters.

    The flags are those of the E1 server, plus the LoRA flags: both adapters can be in one
    batch with the base model, so `--max-loras` equals the number of adapters.

    Args:
        vllm: The `vllm` executable of the serving environment.
        model_dir: Local snapshot of the pinned Qwen3-VL revision.
        adapters: Adapter directories by served name.
        port: Port of the local server.

    Returns:
        Command arguments.
    """
    return [
        str(vllm),
        "serve",
        str(model_dir),
        "--served-model-name",
        QWEN_SERVED_NAME,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--max-model-len",
        "60000",
        "--limit-mm-per-prompt",
        '{"image":6}',
        "--gpu-memory-utilization",
        "0.90",
        "--max-num-seqs",
        "64",
        "--enable-lora",
        "--max-lora-rank",
        str(LORA_RANK),
        "--max-loras",
        str(len(adapters)),
        "--lora-modules",
        *[f"{name}={directory}" for name, directory in adapters.items()],
        "--seed",
        str(SEED),
    ]


def build_judge_command(vllm: Path, model_dir: Path, port: int = 8001) -> list[str]:
    """Build the vLLM command serving the Mistral judge with the flags of E1.

    Args:
        vllm: The `vllm` executable of the serving environment.
        model_dir: Local snapshot of the pinned Mistral-Small revision.
        port: Port of the local server.

    Returns:
        Command arguments.
    """
    return [
        str(vllm),
        "serve",
        str(model_dir),
        "--tokenizer-mode",
        "mistral",
        "--config-format",
        "mistral",
        "--load-format",
        "mistral",
        "--served-model-name",
        JUDGE_SERVED_NAME,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--max-model-len",
        "8192",
        "--limit-mm-per-prompt",
        '{"image":0}',
        "--gpu-memory-utilization",
        "0.90",
        "--seed",
        str(SEED),
    ]


def build_server_environment(vllm: Path, api_key: str) -> dict[str, str]:
    """Build the environment of a server process, free of the project's Python settings.

    The key reaches the server through the environment, not through its arguments, so it does
    not appear in the process list.

    Args:
        vllm: The `vllm` executable, whose directory is put first on the path.
        api_key: Key the server requires from clients.

    Returns:
        Environment variables of the child process.
    """
    inherited = {
        name: value for name, value in os.environ.items() if name not in FOREIGN_ENVIRONMENT
    }
    return inherited | {
        "PATH": f"{vllm.parent}{os.pathsep}{inherited.get('PATH', '')}",
        "VLLM_API_KEY": api_key,
        "HF_HUB_DISABLE_TELEMETRY": "1",
    }


def is_process_alive(pid: int) -> bool:
    """Check a server for exit, including a child still waiting to be reaped.

    Args:
        pid: Process identifier.

    Returns:
        True for a running child or a reachable server started by another process.
    """
    try:
        return os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is None
    except ChildProcessError:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        return True


def read_pid(pid_file: Path) -> int | None:
    """Read the identifier of a running server.

    Args:
        pid_file: File written when the server was started.

    Returns:
        The identifier, or None when the file is absent or the process has exited.
    """
    if not pid_file.is_file():
        return None
    pid = int(pid_file.read_text())
    return pid if is_process_alive(pid) else None


def start_server(
    command: list[str], environment: dict[str, str], log_file: Path, pid_file: Path
) -> int:
    """Start a server process that outlives the caller and record its identifier.

    Args:
        command: Server command.
        environment: Environment of the process.
        log_file: File receiving the output of the server, opened for appending.
        pid_file: File receiving the process identifier.

    Returns:
        The process identifier.
    """
    log_file.parent.mkdir(parents=True, exist_ok=True)
    pid_file.parent.mkdir(parents=True, exist_ok=True)
    with log_file.open("ab") as log:
        process = subprocess.Popen(
            command,
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
    pid_file.write_text(str(process.pid))
    return process.pid


def list_served_models(port: int, api_key: str) -> list[str] | None:
    """List the model names a local server serves.

    Args:
        port: Port of the local server.
        api_key: Key the server requires.

    Returns:
        The served names, or None when the server does not answer yet.
    """
    try:
        health = httpx.get(f"http://127.0.0.1:{port}/health", timeout=5)
        listing = httpx.get(
            f"http://127.0.0.1:{port}/v1/models",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=10,
        )
    except httpx.TransportError:
        return None
    if health.status_code != 200:
        return None
    listing.raise_for_status()
    return [model["id"] for model in listing.json()["data"]]


def tail_log(log_file: Path, lines: int = 40) -> str:
    """Return the last lines of a server log.

    Args:
        log_file: Server log.
        lines: Number of lines.

    Returns:
        The lines joined by newlines.
    """
    return "\n".join(log_file.read_text(errors="replace").splitlines()[-lines:])


def wait_until_ready(
    pid: int, port: int, api_key: str, expected: set[str], log_file: Path, timeout_seconds: float
) -> list[str]:
    """Wait until a server answers and serves every expected model name.

    Args:
        pid: Process identifier of the server.
        port: Port of the local server.
        api_key: Key the server requires.
        expected: Model names that must be served.
        log_file: Server log, shown when the server exits or times out.
        timeout_seconds: Longest wait.

    Returns:
        The served names.
    """
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if not is_process_alive(pid):
            raise RuntimeError(f"The server exited during startup. Log tail:\n{tail_log(log_file)}")
        served = list_served_models(port, api_key)
        if served is not None:
            missing = expected - set(served)
            if missing:
                raise RuntimeError(f"The server does not serve {sorted(missing)}: {served}.")
            return served
        time.sleep(5)
    raise TimeoutError(
        f"The server was not ready after {timeout_seconds:.0f} s.\n{tail_log(log_file)}"
    )


def stop_server(pid_file: Path, grace_seconds: float = 120) -> None:
    """Stop a server and its workers, then forget it.

    Does nothing when the server is not running.

    Args:
        pid_file: File holding the server's process identifier.
        grace_seconds: Time to wait after SIGTERM before SIGKILL.
    """
    pid = read_pid(pid_file)
    if pid is not None:
        os.killpg(pid, signal.SIGTERM)
        deadline = time.monotonic() + grace_seconds
        while is_process_alive(pid) and time.monotonic() < deadline:
            time.sleep(1)
        if is_process_alive(pid):
            os.killpg(pid, signal.SIGKILL)
    pid_file.unlink(missing_ok=True)


def read_gpu_memory_used_mib() -> int:
    """Read the memory in use on the first GPU.

    Returns:
        Used memory in MiB.
    """
    output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True
    )
    return int(output.splitlines()[0])


def wait_for_gpu_release(limit_mib: int = 2048, timeout_seconds: float = 180) -> None:
    """Wait until the GPU memory of a stopped server is free.

    Args:
        limit_mib: Memory in use below which the GPU counts as free.
        timeout_seconds: Longest wait.
    """
    deadline = time.monotonic() + timeout_seconds
    while read_gpu_memory_used_mib() > limit_mib:
        if time.monotonic() > deadline:
            raise TimeoutError(
                f"GPU memory is still above {limit_mib} MiB after the server stopped."
            )
        time.sleep(3)
