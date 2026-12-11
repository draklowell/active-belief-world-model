import hashlib
import json
import shutil
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from experiment_log import write_json
from training.config import OutputSettings
from training.runs import CHECKPOINT_PREFIX, CHECKPOINTS_DIR, RUN_METADATA_FILE

PUBLICATION_FILE = "publication.json"
ARTIFACT_DIRS = ("adapter", "best_adapter", "validation", "evaluation")
ARTIFACT_FILES = (RUN_METADATA_FILE, "metrics.jsonl", "profile.jsonl", "summary.json")


def file_digests(directory: Path) -> dict[str, str]:
    """Return SHA-256 digests by relative filename for a published directory."""
    digests = {}
    for path in sorted(directory.rglob("*")):
        if path.is_file() and path != directory / PUBLICATION_FILE:
            with path.open("rb") as stream:
                digests[path.relative_to(directory).as_posix()] = hashlib.file_digest(
                    stream, "sha256"
                ).hexdigest()
    return digests


def is_published(directory: Path) -> bool:
    """Check the completion marker and contents of a synchronized directory."""
    try:
        recorded = json.loads((directory / PUBLICATION_FILE).read_text())
        return bool(recorded) and recorded == file_digests(directory)
    except OSError, ValueError:
        return False


def copy_published(source: Path, target: Path) -> None:
    """Publish an immutable directory through a verified staging copy."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if is_published(target):
            if file_digests(source) != file_digests(target):
                raise FileExistsError(f"Different complete publication already exists at {target}.")
            return
        shutil.rmtree(target)
    with TemporaryDirectory(prefix=".partial-", dir=target.parent) as temporary:
        staging = Path(temporary) / "payload"
        shutil.copytree(source, staging, ignore=shutil.ignore_patterns(PUBLICATION_FILE))
        digests = file_digests(source)
        if not digests or file_digests(staging) != digests:
            raise OSError(f"Checkpoint or artifact copy failed validation: {source}.")
        write_json(staging / PUBLICATION_FILE, digests)
        staging.rename(target)
    if not is_published(target):
        raise OSError(f"Publication could not be verified: {target}.")


def persistent_run_path(output: OutputSettings) -> Path | None:
    """Resolve the configured persistent run directory."""
    return output.persistent_dir / output.run_name if output.persistent_dir is not None else None


def copy_run_artifacts(source: Path, target: Path) -> None:
    """Copy lightweight run artifacts into a local or staged directory."""
    target.mkdir(parents=True, exist_ok=True)
    for name in ARTIFACT_FILES:
        if (source / name).is_file():
            shutil.copy2(source / name, target / name)
    for name in ARTIFACT_DIRS:
        if (source / name).is_dir():
            shutil.copytree(source / name, target / name, dirs_exist_ok=True)


def publish_checkpoint(run_dir: Path, checkpoint: Path, output: OutputSettings) -> None:
    """Synchronize a completed local checkpoint and retain two valid recovery points."""
    remote = persistent_run_path(output)
    if remote is None:
        return
    if not (checkpoint / "checkpoint_complete.json").is_file():
        raise ValueError(f"Local checkpoint has no completion marker: {checkpoint}.")
    target = remote / CHECKPOINTS_DIR / checkpoint.name
    previous = next(
        (path for path in checkpoint_candidates(target.parent) if is_published(path)), None
    )
    if previous is not None:
        original = json.loads((previous / "run_artifacts" / RUN_METADATA_FILE).read_text())
        current = json.loads((run_dir / RUN_METADATA_FILE).read_text())
        if original.get("created_at") != current.get("created_at"):
            raise FileExistsError(f"Persistent run name already belongs to another run: {remote}.")
    with TemporaryDirectory(prefix=".checkpoint-", dir=run_dir) as temporary:
        snapshot = Path(temporary)
        shutil.copytree(checkpoint, snapshot, dirs_exist_ok=True)
        copy_run_artifacts(run_dir, snapshot / "run_artifacts")
        copy_published(snapshot, target)
    complete = [path for path in checkpoint_candidates(target.parent) if is_published(path)]
    for stale in complete[2:]:
        shutil.rmtree(stale)


def checkpoint_candidates(directory: Path) -> list[Path]:
    """List numbered checkpoint directories from newest to oldest."""
    if not directory.is_dir():
        return []
    return sorted(
        (
            path
            for path in directory.glob(f"{CHECKPOINT_PREFIX}*")
            if path.is_dir() and path.name.removeprefix(CHECKPOINT_PREFIX).isdigit()
        ),
        key=lambda path: int(path.name.removeprefix(CHECKPOINT_PREFIX)),
        reverse=True,
    )


def publish_run_artifacts(run_dir: Path, output: OutputSettings) -> None:
    """Synchronize final and best adapters, metrics and validation outputs."""
    remote = persistent_run_path(output)
    if remote is None:
        return
    remote.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".artifacts-", dir=run_dir) as temporary:
        snapshot = Path(temporary)
        copy_run_artifacts(run_dir, snapshot)
        digest = hashlib.sha256(json.dumps(file_digests(snapshot), sort_keys=True).encode())
        copy_published(snapshot, remote / "artifacts" / f"{time.time_ns()}-{digest.hexdigest()}")


def latest_artifacts(run_dir: Path) -> Path:
    """Find the latest complete artifact snapshot or the supplied local run."""
    if (run_dir / RUN_METADATA_FILE).is_file():
        return run_dir
    for snapshot in sorted((run_dir / "artifacts").glob("*"), reverse=True):
        if is_published(snapshot):
            return snapshot
    raise FileNotFoundError(f"No complete inference artifacts at {run_dir}.")


def restore_run(output: OutputSettings) -> None:
    """Restore the latest valid persistent checkpoint in a fresh local runtime."""
    remote = persistent_run_path(output)
    local = output.output_dir / output.run_name
    if remote is None:
        return
    source = next(
        (path for path in checkpoint_candidates(remote / CHECKPOINTS_DIR) if is_published(path)),
        None,
    )
    if (local / RUN_METADATA_FILE).is_file():
        local_checkpoint = next(
            (
                path
                for path in checkpoint_candidates(local / CHECKPOINTS_DIR)
                if (path / "checkpoint_complete.json").is_file()
            ),
            None,
        )
        if local_checkpoint is not None and (
            source is None
            or int(local_checkpoint.name.removeprefix(CHECKPOINT_PREFIX))
            >= int(source.name.removeprefix(CHECKPOINT_PREFIX))
        ):
            return
    if source is None:
        raise FileNotFoundError(f"No complete synchronized checkpoint at {remote}.")
    if (local / RUN_METADATA_FILE).is_file():
        local_run = json.loads((local / RUN_METADATA_FILE).read_text())
        remote_run = json.loads((source / "run_artifacts" / RUN_METADATA_FILE).read_text())
        if local_run.get("created_at") != remote_run.get("created_at"):
            raise FileExistsError(f"Local and persistent run identities differ: {local}.")
    local.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".restore-", dir=local.parent) as temporary:
        staging = Path(temporary) / "payload"
        checkpoint = staging / CHECKPOINTS_DIR / source.name
        shutil.copytree(
            source, checkpoint, ignore=shutil.ignore_patterns("run_artifacts", PUBLICATION_FILE)
        )
        copy_run_artifacts(source / "run_artifacts", staging)
        existing = Path(temporary) / "previous"
        if local.exists():
            local.rename(existing)
        try:
            staging.rename(local)
        except OSError:
            if existing.exists():
                existing.rename(local)
            raise
