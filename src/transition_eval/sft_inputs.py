import hashlib
import json
import logging
import tarfile
from collections import Counter
from contextlib import chdir
from pathlib import Path
from shutil import copyfileobj, disk_usage
from tempfile import TemporaryDirectory

from training.config import load_textual_config
from training.data_archive import add_member, checked_path, digest_file, json_bytes
from transition_eval.config import CONDITIONS, TransitionEvalConfig, load_transition_eval_config
from transition_eval.endpoint import read_jsonl
from transition_eval.evaluation import build_condition_messages, index_beliefs
from transition_eval.sft_runs import merge_structured_beliefs
from transition_eval.stages import (
    BELIEFS_FILE,
    JUDGMENTS_FILE,
    PREDICTIONS_FILE,
    build_run_name,
    count_requests,
    load_items,
)
from transition_eval.steps import EvaluationItem, FrameStore

logger = logging.getLogger(__name__)

BUNDLE_FILE = "bundle.json"
STAGED_BUNDLE_FILE = Path("data/e1-sft-inputs.json")
STAGED_DIGEST_FILE = Path("data/.e1-sft-inputs-sha256")
FORMAT_VERSION = 1
DATASET_FILES = ("dataset.json", "manifest.parquet", "splits.jsonl", "validation_report.json")
REVISION_FILE = Path("data/raw/agentnet/REVISION.txt")
STRUCTURED_4096_FILE = Path("data/interim/transition_eval_sft/structured_4096_beliefs.jsonl")
BASE_RUN_FILES = (
    BELIEFS_FILE,
    PREDICTIONS_FILE,
    JUDGMENTS_FILE,
    "requests.json",
    "analysis/summary.json",
)


class RecordingFrameStore(FrameStore):
    """Frame reader that remembers which screenshots the requests read.

    Attributes:
        names: Paths of the read screenshots relative to the image root.

    Args:
        image_root: Image root of the prepared dataset.
    """

    def __init__(self, image_root: Path) -> None:
        super().__init__(image_root)
        self.names: set[str] = set()

    def load(self, name: str) -> bytes:
        """Read a processed frame and record it.

        Args:
            name: AgentNet screenshot file name.

        Returns:
            PNG bytes of the processed frame.
        """
        self.names.add(f"text_images/{name}")
        return super().load(name)

    def load_item_screenshot(self, item: EvaluationItem) -> bytes:
        """Read the current screenshot of an item and record it.

        Args:
            item: Evaluation item.

        Returns:
            PNG bytes of the screenshot.
        """
        self.names.add(item.current_screenshot)
        return super().load_item_screenshot(item)


def fingerprint_labels(items: list[EvaluationItem]) -> str:
    """Digest the teacher labels of the evaluated items.

    Args:
        items: Evaluation items.

    Returns:
        SHA-256 over the sorted lines `sample_id TAB sha256(label)`.
    """
    lines = sorted(
        f"{item.sample_id}\t{hashlib.sha256(item.label.encode()).hexdigest()}" for item in items
    )
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def read_belief_caches(base_beliefs: Path, structured_beliefs: Path) -> list[list[dict]]:
    """Read the belief caches the predictions will use: the base cache and the merged one.

    Args:
        base_beliefs: Belief cache of the base replay.
        structured_beliefs: Belief cache holding only `structured` records.

    Returns:
        Records of the base cache and of the cache whose structured records are replaced.
    """
    with TemporaryDirectory() as scratch:
        merged = Path(scratch) / BELIEFS_FILE
        merge_structured_beliefs(base_beliefs, structured_beliefs, merged)
        return [read_jsonl(base_beliefs), read_jsonl(merged)]


def inspect_inputs(
    config: TransitionEvalConfig, split: str, belief_caches: list[list[dict]]
) -> dict:
    """Build every request of the evaluation from the files under the working directory.

    Builds the messages of all conditions and items against each belief cache without any
    network call, so a missing frame, trajectory or belief fails here and not on a GPU.

    Args:
        config: Evaluation configuration; its paths resolve from the working directory.
        split: Manifest split.
        belief_caches: Belief records of each cache the predictions will read.

    Returns:
        Counts of items and trajectories, the label fingerprint, the trajectory identifiers
        and the sorted screenshot paths the requests read, relative to the image root.
    """
    items, trajectories, frames, _ = load_items(config, split, None)
    recorder = RecordingFrameStore(frames.image_root)
    for records in belief_caches:
        beliefs = index_beliefs(records)
        for condition in CONDITIONS:
            for item in items:
                build_condition_messages(
                    condition, item, trajectories, recorder, beliefs, config.history_steps
                )
    return {
        "items": len(items),
        "trajectories": len(trajectories),
        "trajectory_ids": sorted(trajectories),
        "label_fingerprint": fingerprint_labels(items),
        "frames": sorted(recorder.names),
        "requests": count_requests(config, items, trajectories),
    }


def select_trajectory_lines(trajectories: Path, trajectory_ids: set[str]) -> list[bytes]:
    """Read the raw lines of the AgentNet file that belong to the given trajectories.

    Args:
        trajectories: AgentNet JSON Lines file.
        trajectory_ids: Task identifiers to keep.

    Returns:
        The kept lines unchanged, in file order.
    """
    with trajectories.open("rb") as source:
        return [line for line in source if json.loads(line)["task_id"] in trajectory_ids]


def collect_input_files(
    config: TransitionEvalConfig,
    split: str,
    base_config: Path,
    structured_beliefs: Path,
    inspection: dict,
) -> dict[str, bytes | Path]:
    """Map every archive member to its content or its source file.

    Args:
        config: Evaluation configuration of the base run; paths resolve from the working
            directory.
        split: Manifest split.
        base_config: Path of the base run configuration, which names the base run directory.
        structured_beliefs: Belief cache with the structured replay at the larger token cap.
        inspection: Result of inspect_inputs.

    Returns:
        Archive paths mapped to file contents or source paths.
    """
    textual = load_textual_config(config.textual_config)
    base_run_dir = load_transition_eval_config(base_config).output_dir / build_run_name(split, None)
    files: dict[str, bytes | Path] = {
        (textual.data.dataset_dir / name).as_posix(): textual.data.dataset_dir / name
        for name in DATASET_FILES
    }
    files |= {
        (textual.data.image_root / name).as_posix(): textual.data.image_root / name
        for name in inspection["frames"]
    }
    files[config.trajectories.as_posix()] = b"".join(
        select_trajectory_lines(config.trajectories, set(inspection["trajectory_ids"]))
    )
    files[REVISION_FILE.as_posix()] = REVISION_FILE.read_bytes()
    files |= {(base_run_dir / name).as_posix(): base_run_dir / name for name in BASE_RUN_FILES}
    files[STRUCTURED_4096_FILE.as_posix()] = structured_beliefs
    return files


def summarize_inputs(
    inspection: dict, base_run_dir: Path, structured_beliefs: Path
) -> dict[str, object]:
    """Count what the archive holds, to be checked after it is staged.

    Args:
        inspection: Result of inspect_inputs.
        base_run_dir: Base run directory with the stage outputs.
        structured_beliefs: Belief cache with the structured replay at the larger token cap.

    Returns:
        Counts of items, trajectories, frames, base beliefs per mode, predictions and judgments.
    """
    beliefs = read_jsonl(base_run_dir / BELIEFS_FILE)
    judgments = read_jsonl(base_run_dir / JUDGMENTS_FILE)
    return {
        "items": inspection["items"],
        "trajectories": inspection["trajectories"],
        "frames": len(inspection["frames"]),
        "label_fingerprint": inspection["label_fingerprint"],
        "base_belief_records": len(beliefs),
        "base_beliefs_per_mode": dict(Counter(record["mode"] for record in beliefs)),
        "structured_4096_belief_records": len(read_jsonl(structured_beliefs)),
        "base_predictions": len(read_jsonl(base_run_dir / PREDICTIONS_FILE)),
        "base_judgments": len(judgments),
        "base_control_judgments": sum(
            record["condition"].startswith("label_") for record in judgments
        ),
    }


def build_inputs_archive(
    root: Path, base_config: Path, split: str, structured_beliefs: Path, output: Path
) -> dict:
    """Pack everything the predict, judge and analyze stages read into one verified archive.

    The archive is built from the files of a finished base run directory and its prepared
    dataset. It holds the dataset manifest, the AgentNet lines of the evaluated trajectories,
    the processed screenshots the requests read, the base run's belief cache, predictions,
    judgments and summary, and the structured belief cache at the larger token cap. Every
    request of every condition is built first, so the archive is complete or not written.

    Args:
        root: Checkout holding the prepared data and the base run.
        base_config: Configuration of the base run, relative to `root`.
        split: Manifest split.
        structured_beliefs: Belief cache with the structured replay at the larger token cap.
        output: New uncompressed tar archive; a checksum file is written next to it.

    Returns:
        The bundle inventory with counts and per-file SHA-256 digests.
    """
    checksum_path = output.with_suffix(output.suffix + ".sha256")
    if output.exists() or checksum_path.exists():
        raise FileExistsError(f"Archive or checksum already exists for {output}.")
    structured_beliefs = structured_beliefs.resolve()
    with chdir(root):
        config = load_transition_eval_config(base_config)
        base_run_dir = config.output_dir / build_run_name(split, None)
        inspection = inspect_inputs(
            config, split, read_belief_caches(base_run_dir / BELIEFS_FILE, structured_beliefs)
        )
        counts = summarize_inputs(inspection, base_run_dir, structured_beliefs)
        requests = inspection["requests"]
        expected = {
            "base_predictions": requests["predict"]["requests"],
            "base_judgments": requests["judge"]["condition_requests"]
            + requests["judge"]["control_requests"],
            "base_control_judgments": requests["judge"]["control_requests"],
        }
        if any(counts[name] != value for name, value in expected.items()):
            raise ValueError(f"Base run is incomplete: expected {expected}, found {counts}.")
        files = collect_input_files(config, split, base_config, structured_beliefs, inspection)
        return write_archive(files, counts, split, output, checksum_path)


def digest_source(source: bytes | Path) -> str:
    """Calculate the SHA-256 of archive content held in memory or in a file.

    Args:
        source: File content or path.

    Returns:
        Hexadecimal digest.
    """
    return hashlib.sha256(source).hexdigest() if isinstance(source, bytes) else digest_file(source)


def write_archive(
    files: dict[str, bytes | Path],
    counts: dict[str, object],
    split: str,
    output: Path,
    checksum_path: Path,
) -> dict:
    """Write the archive members, their inventory and the archive checksum.

    Args:
        files: Archive paths mapped to file contents or source paths.
        counts: Counts recorded in the inventory.
        split: Manifest split.
        output: New tar archive.
        checksum_path: New checksum file.

    Returns:
        The bundle inventory including its version and the archive digest.
    """
    digests = {name: digest_source(source) for name, source in files.items()}
    bundle = {"format": FORMAT_VERSION, "split": split, "counts": counts, "files": digests}
    bundle["version"] = hashlib.sha256(json_bytes(bundle)).hexdigest()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as scratch:
        staged = Path(scratch) / output.name
        with tarfile.open(staged, "w") as archive:
            add_member(archive, BUNDLE_FILE, json_bytes(bundle))
            for name in sorted(files):
                source = files[name]
                add_member(
                    archive, name, source if isinstance(source, bytes) else source.read_bytes()
                )
        digest = digest_file(staged)
        checksum = staged.with_suffix(staged.suffix + ".sha256")
        checksum.write_text(f"{digest}  {output.name}\n", encoding="ascii")
        staged.rename(output)
        checksum.rename(checksum_path)
    logger.info("Wrote %s with %d files, SHA-256 %s", output, len(digests), digest)
    return bundle | {"archive_sha256": digest}


def read_inputs_bundle(source: bytes) -> dict:
    """Read and validate the inventory of an inputs archive.

    Args:
        source: Raw `bundle.json` content.

    Returns:
        The inventory with its version.
    """
    bundle = json.loads(source)
    if (
        not isinstance(bundle, dict)
        or bundle.get("format") != FORMAT_VERSION
        or not isinstance(bundle.get("files"), dict)
        or not isinstance(bundle.get("counts"), dict)
    ):
        raise ValueError("Unsupported E1-SFT inputs archive format.")
    version = bundle.pop("version", None)
    if version != hashlib.sha256(json_bytes(bundle)).hexdigest():
        raise ValueError("Inputs archive version does not match its inventory.")
    return bundle | {"version": version}


def unpack_inputs_archive(archive_path: Path, destination: Path) -> dict:
    """Extract the regular files of an inputs archive and verify each against its inventory.

    Args:
        archive_path: Local tar archive.
        destination: Directory receiving the files at their archive paths.

    Returns:
        The inventory of the archive.
    """
    with tarfile.open(archive_path, "r:") as archive:
        members = archive.getmembers()
        for member in members:
            checked_path(member.name)
            if not member.isreg():
                raise ValueError(f"Non-regular inputs archive member: {member.name!r}.")
        bundle_stream = archive.extractfile(BUNDLE_FILE)
        if bundle_stream is None:
            raise ValueError("Inputs archive lacks its inventory.")
        with bundle_stream:
            bundle = read_inputs_bundle(bundle_stream.read())
        names = {member.name for member in members}
        if len(names) != len(members) or names != {BUNDLE_FILE, *bundle["files"]}:
            raise ValueError("Inputs archive members differ from its inventory.")
        for member in members:
            if member.name == BUNDLE_FILE:
                continue
            target = destination / member.name
            target.parent.mkdir(parents=True, exist_ok=True)
            source = archive.extractfile(member)
            if source is None:
                raise ValueError(f"Unable to extract inputs archive member: {member.name!r}.")
            with source, target.open("wb") as output:
                copyfileobj(source, output)
            if digest_file(target) != bundle["files"][member.name]:
                raise ValueError(f"Extracted SHA-256 mismatch: {member.name}.")
    return bundle


def stage_inputs_archive(archive: Path, destination: Path, archive_sha256: str) -> dict:
    """Copy a verified inputs archive to local disk and extract it into a checkout.

    A destination that already holds this archive is verified file by file and left alone.

    Args:
        archive: Source tar archive, for example on mounted Google Drive.
        destination: Checkout directory receiving the files at their archive paths.
        archive_sha256: Expected digest from the build's checksum file.

    Returns:
        The inventory of the archive.
    """
    marker = destination / STAGED_DIGEST_FILE
    if marker.is_file():
        if marker.read_text().strip() != archive_sha256:
            raise FileExistsError(f"{destination} already holds different E1-SFT inputs.")
        bundle = read_inputs_bundle((destination / STAGED_BUNDLE_FILE).read_bytes())
        for name, digest in bundle["files"].items():
            if digest_file(destination / name) != digest:
                raise ValueError(f"Previously staged SHA-256 mismatch: {name}.")
        return bundle
    destination.mkdir(parents=True, exist_ok=True)
    if disk_usage(destination).free < 3 * archive.stat().st_size:
        raise OSError(f"Insufficient local disk space to stage {archive}.")
    with TemporaryDirectory(dir=destination) as scratch:
        local_archive = Path(scratch) / "inputs.tar"
        with archive.open("rb") as source, local_archive.open("wb") as output:
            copyfileobj(source, output, length=8 * 1024 * 1024)
        if digest_file(local_archive) != archive_sha256:
            raise ValueError("Archive SHA-256 does not match the requested inputs.")
        bundle = unpack_inputs_archive(local_archive, destination)
    (destination / STAGED_BUNDLE_FILE).write_bytes(json_bytes(bundle))
    marker.write_text(archive_sha256 + "\n", encoding="ascii")
    return bundle


def verify_staged_inputs(root: Path, base_config: Path, split: str, bundle: dict) -> dict:
    """Rebuild every request from the staged files and compare the counts with the inventory.

    Args:
        root: Checkout holding the staged files.
        base_config: Configuration of the base run, relative to `root`.
        split: Manifest split.
        bundle: Inventory returned by stage_inputs_archive.

    Returns:
        The counts rebuilt from the staged files.
    """
    with chdir(root):
        config = load_transition_eval_config(base_config)
        base_run_dir = config.output_dir / build_run_name(split, None)
        structured = root / STRUCTURED_4096_FILE
        inspection = inspect_inputs(
            config, split, read_belief_caches(base_run_dir / BELIEFS_FILE, structured)
        )
        rebuilt = summarize_inputs(inspection, base_run_dir, structured)
    if rebuilt != bundle["counts"]:
        raise ValueError(f"Staged inputs differ from the archive inventory: {rebuilt}.")
    return rebuilt
