import hashlib
import json
import tarfile
from io import BytesIO
from pathlib import Path, PurePosixPath
from shutil import copyfileobj, disk_usage
from tempfile import TemporaryDirectory
from typing import IO

import polars as pl

from training.manifest import (
    DATASET_METADATA_FILE,
    MANIFEST_FILE,
    REPORT_FILE,
    SPLITS_FILE,
    load_dataset_metadata,
)
from training.runs import fingerprint_frame
from training.splits import SPLIT_NAMES

BUNDLE_FILE = "bundle.json"
STAGED_DIGEST_FILE = ".archive-sha256"
FORMAT_VERSION = 1
IMAGE_ROOT = PurePosixPath("data/raw/cuwm")
PROCESSED_ROOT = PurePosixPath("data/processed")
DATASET_VARIANTS = ("text", "edit")
DATASET_FILES = (DATASET_METADATA_FILE, MANIFEST_FILE, REPORT_FILE, SPLITS_FILE)
SUPERVISION_COLUMNS = ("sample_id", "trajectory_id", "split", "action", "text_description")


def json_bytes(value: dict) -> bytes:
    """Encode metadata in a stable JSON representation."""
    return (json.dumps(value, sort_keys=True, indent=2) + "\n").encode()


def digest_file(path: Path) -> str:
    """Calculate a file's SHA-256 without loading it into memory."""
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def checked_path(name: str) -> PurePosixPath:
    """Accept only canonical paths relative to the archive root."""
    path = PurePosixPath(name)
    if (
        not path.parts
        or path.is_absolute()
        or ".." in path.parts
        or path.as_posix() != name
        or "\\" in name
    ):
        raise ValueError(f"Unsafe archive path: {name!r}.")
    return path


def dataset_payload(
    root: Path, variant: str
) -> tuple[dict, dict[str, bytes], pl.DataFrame, pl.DataFrame]:
    """Read a prepared dataset and validate its fingerprints and split assignments.

    Args:
        root: Repository directory containing prepared CUWM data.
        variant: Canonical textual or visual dataset suffix.

    Returns:
        Stable dataset metadata, the archived manifest files, and validated manifest and split
        frames.
    """
    directory = PROCESSED_ROOT / f"cuwm_export_{variant}"
    source = root / directory
    manifest = pl.read_parquet(source / MANIFEST_FILE)
    splits = pl.read_ndjson(source / SPLITS_FILE)
    metadata = load_dataset_metadata(source)
    if (
        manifest.height != metadata["valid_records"]
        or fingerprint_frame(manifest) != metadata["manifest_fingerprint"]
        or fingerprint_frame(splits) != metadata["splits_fingerprint"]
    ):
        raise ValueError(f"Prepared dataset fingerprints do not match its files: {source}.")
    if (
        splits["trajectory_id"].n_unique() != splits.height
        or set(splits["split"].unique()) - set(SPLIT_NAMES)
        or manifest.join(splits, on=["trajectory_id", "split"], how="anti").height
    ):
        raise ValueError(f"Invalid trajectory split assignments in {source}.")
    if (
        manifest["sample_id"].n_unique() != manifest.height
        or manifest.filter(
            pl.any_horizontal(
                pl.col("sample_id", "trajectory_id", "action", "text_description")
                .str.strip_chars()
                .fill_null("")
                == ""
            )
        ).height
    ):
        raise ValueError(f"Duplicate or incomplete training examples in {source}.")
    metadata = {
        key: value for key, value in metadata.items() if key not in {"created_at", "environment"}
    }
    files = {
        (directory / name).as_posix(): (
            json_bytes(metadata) if name == DATASET_METADATA_FILE else (source / name).read_bytes()
        )
        for name in DATASET_FILES
    }
    return metadata, files, manifest, splits


def build_archive(root: Path, output: Path) -> dict:
    """Package the two prepared CUWM datasets and their referenced files.

    Args:
        root: Repository root with the canonical prepared datasets and screenshots.
        output: New uncompressed tar archive path.

    Returns:
        The bundle version, manifest and split fingerprints, and file digests.
    """
    if output.exists() or output.with_suffix(output.suffix + ".sha256").exists():
        raise FileExistsError(f"Archive or checksum already exists for {output}.")
    datasets = {}
    file_contents: dict[str, bytes] = {}
    split_frames = []
    image_frames = []
    supervision_frames = []
    for variant in DATASET_VARIANTS:
        metadata, files, manifest, splits = dataset_payload(root, variant)
        datasets[variant] = metadata
        file_contents.update(files)
        split_frames.append(splits)
        supervision_frames.append(manifest.select(*SUPERVISION_COLUMNS))
        image_frames.extend(
            manifest.select(
                pl.col(f"{prefix}_screenshot").alias("path"),
                pl.col(f"{prefix}_sha256").alias("sha256"),
                "split",
            )
            for prefix in ("current", "next")
        )
    splits = pl.concat(split_frames).unique()
    images = pl.concat(image_frames).unique()
    if splits["trajectory_id"].n_unique() != splits.height:
        raise ValueError("A trajectory belongs to multiple splits across the prepared datasets.")
    supervision = pl.concat(supervision_frames).unique()
    if supervision["sample_id"].n_unique() != supervision.height:
        raise ValueError("The prepared datasets contain different supervision for a sample.")
    for name in ("path", "sha256"):
        assignments = images.select(name, "split").unique()
        if assignments[name].n_unique() != assignments.height:
            raise ValueError(f"A screenshot {name} belongs to multiple dataset splits.")
    unique_images = images.select("path", "sha256").unique()
    if unique_images["path"].n_unique() != unique_images.height:
        raise ValueError("Conflicting screenshot SHA-256 values in the prepared datasets.")
    files = {name: hashlib.sha256(content).hexdigest() for name, content in file_contents.items()}
    files.update(
        {(IMAGE_ROOT / checked_path(path)).as_posix(): sha for path, sha in unique_images.rows()}
    )
    bundle = {"format": FORMAT_VERSION, "datasets": datasets, "files": files}
    bundle["version"] = hashlib.sha256(json_bytes(bundle)).hexdigest()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as scratch:
        staged = Path(scratch) / output.name
        with tarfile.open(staged, "w") as archive:
            add_member(archive, BUNDLE_FILE, json_bytes(bundle))
            for name, expected in sorted(files.items()):
                content = (
                    file_contents[name] if name in file_contents else (root / name).read_bytes()
                )
                if hashlib.sha256(content).hexdigest() != expected:
                    raise ValueError(f"Screenshot SHA-256 changed: {name}. Reprepare the dataset.")
                add_member(archive, name, content)
        digest = digest_file(staged)
        checksum = staged.with_suffix(staged.suffix + ".sha256")
        checksum.write_text(f"{digest}  {output.name}\n", encoding="ascii")
        staged.rename(output)
        checksum.rename(output.with_suffix(output.suffix + ".sha256"))
    return bundle


def add_member(archive: tarfile.TarFile, name: str, content: bytes) -> None:
    """Write a regular archive member with deterministic metadata."""
    member = tarfile.TarInfo(name)
    member.size = len(content)
    member.mode = 0o644
    archive.addfile(member, BytesIO(content))


def read_bundle(source: IO[bytes]) -> dict:
    """Read and validate the archive inventory and version."""
    bundle = json.load(source)
    if (
        not isinstance(bundle, dict)
        or bundle.get("format") != FORMAT_VERSION
        or not isinstance(bundle.get("files"), dict)
        or not isinstance(bundle.get("datasets"), dict)
    ):
        raise ValueError("Unsupported CUWM archive format.")
    version = bundle.pop("version", None)
    if version != hashlib.sha256(json_bytes(bundle)).hexdigest():
        raise ValueError("CUWM archive version does not match its inventory.")
    required_files = {
        (PROCESSED_ROOT / f"cuwm_export_{variant}" / name).as_posix()
        for variant in DATASET_VARIANTS
        for name in DATASET_FILES
    }
    if (
        set(bundle["datasets"]) != set(DATASET_VARIANTS)
        or not required_files <= bundle["files"].keys()
    ):
        raise ValueError("CUWM archive is missing prepared datasets.")
    for name, digest in bundle["files"].items():
        path = checked_path(name)
        if not any(path.is_relative_to(root) for root in (IMAGE_ROOT, PROCESSED_ROOT)):
            raise ValueError(f"Unexpected dataset archive path: {name!r}.")
        if not isinstance(digest, str) or len(digest) != 64:
            raise ValueError(f"Invalid SHA-256 for {name!r}.")
    return bundle | {"version": version}


def unpack_archive(archive_path: Path, destination: Path) -> dict:
    """Extract only regular files listed in the checksummed archive inventory."""
    with tarfile.open(archive_path, "r:") as archive:
        members = archive.getmembers()
        for member in members:
            checked_path(member.name)
            if not member.isreg():
                raise ValueError(f"Non-regular dataset archive member: {member.name!r}.")
        names = {member.name for member in members}
        if len(names) != len(members) or BUNDLE_FILE not in names:
            raise ValueError("Dataset archive contains duplicate paths or lacks its inventory.")
        bundle_stream = archive.extractfile(BUNDLE_FILE)
        if bundle_stream is None:
            raise ValueError("Unable to read dataset archive inventory.")
        with bundle_stream:
            bundle = read_bundle(bundle_stream)
        files = bundle["files"]
        if names != {BUNDLE_FILE, *files}:
            raise ValueError("Dataset archive members differ from its inventory.")
        for member in members:
            if member.name == BUNDLE_FILE:
                (destination / BUNDLE_FILE).write_bytes(json_bytes(bundle))
                continue
            target = destination / member.name
            target.parent.mkdir(parents=True, exist_ok=True)
            source = archive.extractfile(member)
            if source is None:
                raise ValueError(f"Unable to extract dataset archive member: {member.name!r}.")
            with source, target.open("wb") as output:
                copyfileobj(source, output)
            if digest_file(target) != files[member.name]:
                raise ValueError(f"Extracted SHA-256 mismatch: {member.name}.")
    return bundle


def stage_archive(archive: Path, destination: Path, archive_sha256: str) -> dict:
    """Copy a verified archive to local disk and publish its extracted dataset atomically.

    Args:
        archive: Source tar archive, for example on mounted Google Drive.
        destination: Local directory to publish.
        archive_sha256: Expected digest from the build's separate checksum file.

    Returns:
        Dataset bundle metadata.
    """
    marker = destination / STAGED_DIGEST_FILE
    if destination.exists():
        if not marker.is_file() or marker.read_text().strip() != archive_sha256:
            raise FileExistsError(f"Destination already holds a different dataset: {destination}.")
        with (destination / BUNDLE_FILE).open("rb") as source:
            bundle = read_bundle(source)
        for name, digest in bundle["files"].items():
            if digest_file(destination / name) != digest:
                raise ValueError(f"Previously staged SHA-256 mismatch: {name}.")
        return bundle
    destination.parent.mkdir(parents=True, exist_ok=True)
    if disk_usage(destination.parent).free < 2 * archive.stat().st_size:
        raise OSError(f"Insufficient local disk space to stage {archive}.")
    with TemporaryDirectory(dir=destination.parent) as scratch:
        local_archive = Path(scratch) / "dataset.tar"
        with archive.open("rb") as source, local_archive.open("wb") as output:
            copyfileobj(source, output, length=8 * 1024 * 1024)
        if digest_file(local_archive) != archive_sha256:
            raise ValueError("Archive SHA-256 does not match the requested dataset.")
        staged = Path(scratch) / "staged"
        staged.mkdir()
        bundle = unpack_archive(local_archive, staged)
        (staged / STAGED_DIGEST_FILE).write_text(archive_sha256 + "\n", encoding="ascii")
        staged.rename(destination)
    return bundle
