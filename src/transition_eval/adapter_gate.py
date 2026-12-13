import hashlib
import json
from collections.abc import Mapping
from pathlib import Path

from training.data_archive import digest_file
from transition_eval.endpoint import ChatEndpoint, Completion

ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")
BEST_ADAPTER_DIRECTORY = "best_adapter"
PROMPT_TOKEN_TOLERANCE = 0.01


def resolve_adapter_directory(run_dir: Path) -> Path:
    """Find the best adapter of a training run directory.

    A run directory that holds `best_adapter` is used directly. Otherwise the published
    snapshot with the greatest name, the latest one, is used, as the Drive runs keep one folder
    per snapshot under `artifacts/`.

    Args:
        run_dir: Training run directory, or the `best_adapter` directory itself.

    Returns:
        The adapter directory, or `run_dir` when no adapter directory exists below it.
    """
    if (run_dir / ADAPTER_FILES[0]).is_file():
        return run_dir
    if (run_dir / BEST_ADAPTER_DIRECTORY).is_dir():
        return run_dir / BEST_ADAPTER_DIRECTORY
    snapshots = sorted((run_dir / "artifacts").glob(f"*/{BEST_ADAPTER_DIRECTORY}"))
    return snapshots[-1] if snapshots else run_dir


def find_adapter_problems(
    name: str, directory: Path, expected_rank: int, expected_sha256: str | None
) -> list[str]:
    """Check that a directory holds a LoRA adapter the server can load at the expected rank.

    Args:
        name: Name the adapter is served under.
        directory: Adapter directory.
        expected_rank: LoRA rank the server is started for.
        expected_sha256: Digest of the adapter weights, or None to skip the check.

    Returns:
        One message per problem, empty when the adapter is usable.
    """
    missing = [file for file in ADAPTER_FILES if not (directory / file).is_file()]
    if missing:
        return [f"{name}: {directory} lacks {', '.join(missing)}."]
    problems = []
    rank = json.loads((directory / ADAPTER_FILES[0]).read_text(encoding="utf-8")).get("r")
    if rank != expected_rank:
        problems.append(
            f"{name}: adapter rank is {rank}, the server is started for {expected_rank}."
        )
    if expected_sha256 and digest_file(directory / ADAPTER_FILES[1]) != expected_sha256:
        problems.append(
            f"{name}: adapter weights in {directory} do not match the expected SHA-256."
        )
    return problems


def find_gate_problems(
    base_name: str, adapter_names: list[str], listed: list[str], completions: dict[str, Completion]
) -> list[str]:
    """Decide whether the served adapters are loaded, applied and on the same base model.

    Every served name must be listed, answer without truncation, process a prompt of the same
    length as the base model's, and produce text that differs from the base model's.

    Args:
        base_name: Served name of the base model.
        adapter_names: Served names of the adapters.
        listed: Model names the server lists.
        completions: Completion of each name that answered the fixed request.

    Returns:
        One message per problem, empty when the gate passes.
    """
    problems = [
        f"{name} is not listed by /v1/models ({', '.join(listed)})."
        for name in (base_name, *adapter_names)
        if name not in listed
    ]
    for name in (base_name, *adapter_names):
        completion = completions.get(name)
        if completion is None:
            problems.append(f"{name} did not answer the fixed request.")
        elif not completion.text:
            problems.append(f"{name} returned an empty completion.")
        elif completion.is_truncated:
            problems.append(f"{name} stopped at the token limit.")
    base = completions.get(base_name)
    if base is None or not base.text:
        return problems
    for name in adapter_names:
        adapter = completions.get(name)
        if adapter is None or not adapter.text:
            continue
        if abs(adapter.prompt_tokens - base.prompt_tokens) > PROMPT_TOKEN_TOLERANCE * max(
            base.prompt_tokens, 1
        ):
            problems.append(
                f"{name} counted {adapter.prompt_tokens} prompt tokens against "
                f"{base.prompt_tokens} for {base_name}; it is not the same base model."
            )
        if adapter.text == base.text:
            problems.append(f"{name} produced exactly the text of {base_name}; it is not applied.")
    return problems


async def run_gate(
    endpoints: Mapping[str, ChatEndpoint], base_name: str, messages: list[dict]
) -> dict:
    """Send one fixed request to the base model and every adapter and judge the answers.

    A request that raises is recorded as that name's problem instead of stopping the gate, so
    the report names every adapter that failed.

    Args:
        endpoints: Endpoint of each served name, the base model included.
        base_name: Served name of the base model.
        messages: The fixed chat request.

    Returns:
        Report with `is_passed`, the problems, and each name's completion and text digest.
    """
    adapter_names = [name for name in endpoints if name != base_name]
    listing = await endpoints[base_name].client.models.list()
    listed = [model.id for model in listing.data]
    completions: dict[str, Completion] = {}
    problems = []
    for name, endpoint in endpoints.items():
        try:
            completions[name] = await endpoint.complete(messages)
        except Exception as error:
            problems.append(f"{name} request failed: {error!r}")
    problems += find_gate_problems(base_name, adapter_names, listed, completions)
    return {
        "is_passed": not problems,
        "problems": problems,
        "listed_models": listed,
        "completions": {
            name: {
                "text": completion.text,
                "text_sha256": hashlib.sha256(completion.text.encode()).hexdigest(),
                "finish_reason": completion.finish_reason,
                "prompt_tokens": completion.prompt_tokens,
                "completion_tokens": completion.completion_tokens,
            }
            for name, completion in completions.items()
        },
    }
