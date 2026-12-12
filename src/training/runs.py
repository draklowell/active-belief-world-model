import hashlib
import json
import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path

import polars as pl

from experiment_log import format_timestamp, write_json
from training.config import TextualTrainingConfig, VisualTrainingConfig
from training.manifest import load_dataset_metadata
from training.prompt_templates import fingerprint_template

RUN_METADATA_FILE = "run.json"
METRICS_FILE = "metrics.jsonl"
CHECKPOINTS_DIR = "checkpoints"
ADAPTER_DIR = "adapter"
EVALUATION_DIR = "evaluation"
CHECKPOINT_PREFIX = "checkpoint-"
RESUME_COMPATIBILITY_KEYS = (
    "stage",
    "base_model",
    "lora",
    "dataset",
    "prompt_templates",
    "belief",
)
RESUME_CONFIG_KEYS = ("model", "lora", "optimization", "flow_matching")
RESUME_RUNTIME_KEYS = ("seed", "precision", "gradient_checkpointing")
TRACKED_PACKAGES = (
    "torch",
    "torchvision",
    "transformers",
    "peft",
    "accelerate",
    "diffusers",
    "safetensors",
    "bitsandbytes",
    "numpy",
    "pillow",
    "polars",
    "scikit-image",
)
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


def fingerprint_frame(frame: pl.DataFrame) -> str:
    """Fingerprint the columns and rows of a frame in their current order.

    Args:
        frame: Frame sorted by a stable key.

    Returns:
        SHA-256 digest of the column names and JSON-encoded rows.
    """
    digest = hashlib.sha256(json.dumps(frame.columns).encode("utf-8"))
    for row in frame.iter_rows():
        digest.update(json.dumps(row, default=str, ensure_ascii=False).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def read_git_state() -> dict[str, str | bool | None]:
    """Read the commit and working-tree state of the repository, when available.

    Returns:
        Commit hash and whether tracked or untracked changes exist, or None values outside a
        Git checkout.
    """
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPOSITORY_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=REPOSITORY_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except FileNotFoundError, subprocess.CalledProcessError:
        return {"commit": None, "has_uncommitted_changes": None}
    return {"commit": commit, "has_uncommitted_changes": bool(status.strip())}


def collect_environment() -> dict:
    """Describe the interpreter, platform, relevant package versions, and Git state.

    Returns:
        Python version, platform string, installed versions of tracked packages (None when
        absent), and the repository commit.
    """
    packages = {}
    for package in TRACKED_PACKAGES:
        try:
            packages[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            packages[package] = None
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "packages": packages,
        "git": read_git_state(),
    }


def describe_run(
    stage: str,
    config: TextualTrainingConfig | VisualTrainingConfig,
    selections: dict[str, tuple[pl.DataFrame, dict[str, int]]],
    template: str,
) -> dict:
    """Assemble the metadata that identifies a training run and guards its resumption.

    Args:
        stage: Training stage, `textual` or `visual`.
        config: Resolved training configuration.
        selections: Split names mapped to the selected transitions and their selection counts.
        template: Prompt template whose wording the stage trains on.

    Returns:
        Stage, base model, LoRA settings, resolved configuration, dataset and selection
        fingerprints, prompt template fingerprint, and environment.
    """
    dataset_metadata = load_dataset_metadata(config.data.dataset_dir)
    return {
        "stage": stage,
        "base_model": {"model_id": config.model.model_id, "revision": config.model.revision},
        "lora": config.lora.model_dump(mode="json"),
        "config": config.model_dump(mode="json"),
        "dataset": {
            "dataset_dir": str(config.data.dataset_dir),
            "manifest_fingerprint": dataset_metadata["manifest_fingerprint"],
            "splits_fingerprint": dataset_metadata["splits_fingerprint"],
        }
        | ({"version": config.data.dataset_version} if config.data.dataset_version else {})
        | {
            split: {"fingerprint": fingerprint_frame(samples), "counts": counts}
            for split, (samples, counts) in selections.items()
        },
        "prompt_templates": {template: fingerprint_template(template)},
        "environment": collect_environment(),
    }


def check_run_directory(output_dir: Path, run_name: str, should_resume: bool) -> Path:
    """Verify without side effects that a run can start or resume in its directory.

    Every distributed process calls this before the main process creates anything, so an
    invalid start fails on all processes instead of leaving the others waiting.

    Args:
        output_dir: Parent directory of training runs.
        run_name: Run directory name.
        should_resume: Reopen an existing run instead of creating one.

    Returns:
        Run directory.
    """
    run_dir = output_dir / run_name
    if should_resume and not (run_dir / RUN_METADATA_FILE).is_file():
        raise FileNotFoundError(f"No run to resume at {run_dir}.")
    if not should_resume and run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(
            f"Run directory {run_dir} is not empty; choose a new run_name or pass --resume."
        )
    return run_dir


def prepare_run_directory(output_dir: Path, run_name: str, should_resume: bool) -> Path:
    """Create a new run directory or reopen an existing one for resumption.

    A new run refuses to reuse a nonempty directory, so earlier checkpoints and adapters
    are never overwritten.

    Args:
        output_dir: Parent directory of training runs.
        run_name: Run directory name.
        should_resume: Reopen an existing run instead of creating one.

    Returns:
        Run directory.
    """
    run_dir = check_run_directory(output_dir, run_name, should_resume)
    (run_dir / CHECKPOINTS_DIR).mkdir(parents=True, exist_ok=True)
    return run_dir


def check_resume_compatibility(run_dir: Path, run_metadata: dict) -> None:
    """Fail when a recorded run differs from the current one in what resumption keeps fixed.

    The stage, base model, adapter configuration, selected data, prompt templates, and belief
    conditioning must match. A directory without recorded metadata passes.

    Args:
        run_dir: Run directory.
        run_metadata: Metadata of the current run from describe_run.
    """
    path = run_dir / RUN_METADATA_FILE
    if not path.is_file():
        return
    recorded = json.loads(path.read_text(encoding="utf-8"))
    changed = [
        key
        for key in RESUME_COMPATIBILITY_KEYS
        if json.dumps(recorded.get(key), sort_keys=True, default=str)
        != json.dumps(run_metadata.get(key), sort_keys=True, default=str)
    ]
    recorded_config = recorded.get("config", {})
    current_config = run_metadata.get("config", {})
    changed.extend(
        name for name in RESUME_CONFIG_KEYS if recorded_config.get(name) != current_config.get(name)
    )
    changed.extend(
        name
        for name in RESUME_RUNTIME_KEYS
        if recorded_config.get("runtime", {}).get(name)
        != current_config.get("runtime", {}).get(name)
    )
    if changed:
        raise ValueError(f"Cannot resume {run_dir}: {changed} differ from the recorded run.")


def record_run_metadata(run_dir: Path, run_metadata: dict, resume_checkpoint: Path | None) -> None:
    """Write the metadata of a new run, or verify and extend it when resuming.

    Resuming fails when check_resume_compatibility does. Each resumption is appended to
    `resumes`.

    Args:
        run_dir: Run directory.
        run_metadata: Stage, base model, LoRA settings, resolved configuration, dataset and
            split fingerprints, prompt template fingerprints, and environment.
        resume_checkpoint: Checkpoint being resumed, or None for a new run or a resumption
            before the first checkpoint.
    """
    path = run_dir / RUN_METADATA_FILE
    if not path.is_file():
        write_json(path, run_metadata | {"created_at": format_timestamp(), "resumes": []})
        return
    check_resume_compatibility(run_dir, run_metadata)
    recorded = json.loads(path.read_text(encoding="utf-8"))
    recorded["resumes"].append(
        {
            "resumed_at": format_timestamp(),
            "checkpoint": str(resume_checkpoint) if resume_checkpoint is not None else None,
            "config": run_metadata.get("config"),
            "environment": run_metadata.get("environment"),
        }
    )
    write_json(path, recorded)


def latest_checkpoint(checkpoints_dir: Path, completion_file: str) -> Path | None:
    """Find the complete resumable checkpoint with the highest optimizer step.

    A checkpoint counts as complete when it contains the file written last while saving, so
    a checkpoint interrupted during saving is skipped.

    Args:
        checkpoints_dir: Directory containing `checkpoint-{step}` directories.
        completion_file: File name written at the end of a checkpoint save.

    Returns:
        Latest complete checkpoint directory, or None when none exists.
    """
    if not checkpoints_dir.is_dir():
        return None
    checkpoints = {
        int(path.name.removeprefix(CHECKPOINT_PREFIX)): path
        for path in checkpoints_dir.iterdir()
        if path.is_dir()
        and path.name.startswith(CHECKPOINT_PREFIX)
        and path.name.removeprefix(CHECKPOINT_PREFIX).isdigit()
        and (path / completion_file).is_file()
    }
    return checkpoints[max(checkpoints)] if checkpoints else None


def append_metrics(path: Path, record: dict) -> None:
    """Append one timestamped metric record as a JSON line.

    Args:
        path: Metrics JSON Lines file.
        record: Step, split, and metric values.
    """
    with path.open("a", encoding="utf-8") as metrics_file:
        metrics_file.write(json.dumps({"time": format_timestamp()} | record, default=str) + "\n")
