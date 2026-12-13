import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path
from shutil import copytree

from experiment_log import write_json
from transition_eval.adapter_gate import find_adapter_problems, resolve_adapter_directory, run_gate
from transition_eval.config import load_transition_eval_config
from transition_eval.endpoint import ChatEndpoint
from transition_eval.evaluation import build_condition_messages
from transition_eval.stages import load_items

logger = logging.getLogger(__name__)

GATE_MAX_TOKENS = 512


def parse_named_paths(entries: list[str]) -> dict[str, Path]:
    """Split `name=path` arguments.

    Args:
        entries: Arguments of the form `name=path`.

    Returns:
        Paths by name.
    """
    return {name: Path(path) for name, _, path in (entry.partition("=") for entry in entries)}


def check_files(args: argparse.Namespace) -> list[str]:
    """Check the adapter directories before any server is started.

    With `--copy-to`, each resolved adapter is copied to local disk first and the copy is the
    one checked, because the server loads the copy.

    Args:
        args: Parsed arguments with `adapter` and `sha256` entries, the expected rank and an
            optional local directory.

    Returns:
        One message per problem.
    """
    digests = {name: str(digest) for name, digest in parse_named_paths(args.sha256).items()}
    problems = []
    for name, run_dir in parse_named_paths(args.adapter).items():
        directory = resolve_adapter_directory(run_dir)
        logger.info("Adapter %s resolves to %s", name, directory)
        if args.copy_to and directory.is_dir():
            copy = args.copy_to / name
            copytree(directory, copy, dirs_exist_ok=True)
            directory = copy
            logger.info("Adapter %s copied to %s", name, directory)
        problems += find_adapter_problems(name, directory, args.rank, digests.get(name))
    return problems


def check_server(args: argparse.Namespace) -> list[str]:
    """Send the fixed request to the base model and the adapters of a running server.

    Args:
        args: Parsed arguments with the configuration, the served names and the report path.

    Returns:
        One message per problem.
    """
    config = load_transition_eval_config(args.config)
    items, trajectories, frames, _ = load_items(config, args.split, 1)
    messages, _, _ = build_condition_messages(
        "no_history", items[0], trajectories, frames, {}, config.history_steps
    )
    settings = config.policy_model.model_copy(update={"max_tokens": GATE_MAX_TOKENS})
    endpoints = {
        name: ChatEndpoint(settings.model_copy(update={"model": name}), 1, config.seed)
        for name in (args.base, *args.models)
    }
    report = asyncio.run(run_gate(endpoints, args.base, messages))
    report["item"] = items[0].sample_id
    write_json(args.output, report)
    logger.info("Gate report: %s", json.dumps(report | {"completions": "see file"}, indent=2))
    return report["problems"]


def main() -> None:
    """Stop the E1-SFT run unless both adapters are present, loaded and applied."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
        stream=sys.stdout,
        force=True,
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    parser = argparse.ArgumentParser(description=main.__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    files = commands.add_parser("files", help="Check adapter directories without a server.")
    files.add_argument("--adapter", action="append", required=True, metavar="NAME=RUN_DIR")
    files.add_argument("--sha256", action="append", default=[], metavar="NAME=DIGEST")
    files.add_argument("--rank", type=int, default=16)
    files.add_argument("--copy-to", type=Path, help="Local directory receiving the adapters.")
    server = commands.add_parser("server", help="Check the adapters of a running server.")
    server.add_argument(
        "--config", type=Path, default=Path("config/transition-quality-sft-t2.toml")
    )
    server.add_argument("--split", default="test")
    server.add_argument("--base", default="qwen3-vl")
    server.add_argument("--models", nargs="+", default=["t1", "t2"])
    server.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    problems = check_files(args) if args.command == "files" else check_server(args)
    for problem in problems:
        logger.error("%s", problem)
    if problems:
        sys.exit(1)
    logger.info("Adapter check passed.")


if __name__ == "__main__":
    main()
