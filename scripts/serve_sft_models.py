import argparse
import logging
import sys
from pathlib import Path

from decouple import config

from transition_eval.serving import (
    JUDGE_SERVED_NAME,
    QWEN_SERVED_NAME,
    build_judge_command,
    build_qwen_command,
    build_server_environment,
    list_served_models,
    read_pid,
    start_server,
    stop_server,
    wait_for_gpu_release,
    wait_until_ready,
)

logger = logging.getLogger(__name__)

PORTS = {"qwen": 8000, "judge": 8001}


def parse_adapters(entries: list[str]) -> dict[str, Path]:
    """Split `name=directory` arguments.

    Args:
        entries: Arguments of the form `name=directory`.

    Returns:
        Adapter directories by served name.
    """
    return {name: Path(path) for name, _, path in (entry.partition("=") for entry in entries)}


def start(args: argparse.Namespace) -> None:
    """Start the Qwen3-VL or the judge server, or reuse the one that already runs.

    Args:
        args: Parsed arguments.
    """
    api_key = config("OPENAI_API_KEY")
    port = PORTS[args.role]
    pid_file = args.state_dir / f"{args.role}.pid"
    adapters = parse_adapters(args.adapter)
    expected = {QWEN_SERVED_NAME, *adapters} if args.role == "qwen" else {JUDGE_SERVED_NAME}
    pid = read_pid(pid_file)
    if pid is not None:
        logger.info("The %s server already runs with process %d.", args.role, pid)
    else:
        vllm = args.vllm_env / "bin" / "vllm"
        command = (
            build_qwen_command(vllm, args.model_dir, adapters, port)
            if args.role == "qwen"
            else build_judge_command(vllm, args.model_dir, port)
        )
        logger.info("Starting: %s", " ".join(command))
        pid = start_server(command, build_server_environment(vllm, api_key), args.log, pid_file)
    served = wait_until_ready(pid, port, api_key, expected, args.log, args.timeout)
    logger.info("The %s server on port %d serves %s.", args.role, port, served)


def stop(args: argparse.Namespace) -> None:
    """Stop a server and wait until the GPU memory is free.

    Args:
        args: Parsed arguments.
    """
    stop_server(args.state_dir / f"{args.role}.pid")
    wait_for_gpu_release()
    logger.info("The %s server is stopped and the GPU is free.", args.role)


def status(args: argparse.Namespace) -> None:
    """Log whether a server runs and which models it serves.

    Args:
        args: Parsed arguments.
    """
    pid = read_pid(args.state_dir / f"{args.role}.pid")
    served = list_served_models(PORTS[args.role], config("OPENAI_API_KEY")) if pid else None
    logger.info("The %s server: process %s, serves %s.", args.role, pid, served)


def main() -> None:
    """Start, stop or inspect the local vLLM servers of the E1-SFT run."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
        stream=sys.stdout,
        force=True,
    )
    parser = argparse.ArgumentParser(description=main.__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("start", "stop", "status"):
        command = commands.add_parser(name)
        command.add_argument("role", choices=sorted(PORTS))
        command.add_argument("--state-dir", type=Path, required=True)
    start_parser = commands.choices["start"]
    start_parser.add_argument("--vllm-env", type=Path, required=True)
    start_parser.add_argument("--model-dir", type=Path, required=True)
    start_parser.add_argument("--adapter", action="append", default=[], metavar="NAME=DIRECTORY")
    start_parser.add_argument("--log", type=Path, required=True)
    start_parser.add_argument("--timeout", type=float, default=1800)
    args = parser.parse_args()
    {"start": start, "stop": stop, "status": status}[args.command](args)


if __name__ == "__main__":
    main()
