import hashlib
import json
import tarfile
from io import BytesIO
from pathlib import Path

import polars as pl
import pytest

from training.data_archive import build_archive, stage_archive
from training.runs import fingerprint_frame


@pytest.fixture
def dataset_root(tmp_path: Path) -> Path:
    """Build two prepared manifests referencing shared local image files."""
    root = tmp_path / "dataset"
    images = root / "data/raw/cuwm/edit_images"
    images.mkdir(parents=True)
    (images / "before.png").write_bytes(b"before")
    (images / "after.png").write_bytes(b"after")
    manifest = pl.DataFrame(
        {
            "sample_id": ["sample"],
            "trajectory_id": ["trajectory"],
            "split": ["train"],
            "action": ["click"],
            "text_description": ["The menu opens."],
            "current_screenshot": ["edit_images/before.png"],
            "next_screenshot": ["edit_images/after.png"],
            "current_sha256": [hashlib.sha256(b"before").hexdigest()],
            "next_sha256": [hashlib.sha256(b"after").hexdigest()],
        }
    )
    splits = manifest.select("trajectory_id", "split")
    for variant in ("edit", "text"):
        prepared = root / f"data/processed/cuwm_export_{variant}"
        prepared.mkdir(parents=True)
        manifest.write_parquet(prepared / "manifest.parquet")
        splits.write_ndjson(prepared / "splits.jsonl")
        (prepared / "validation_report.json").write_text("{}\n")
        metadata = {
            "manifest_fingerprint": fingerprint_frame(manifest),
            "splits_fingerprint": fingerprint_frame(splits),
            "split_counts": {"train": {"trajectories": 1, "transitions": 1}},
            "created_at": "2026-12-11T00:00:00Z",
            "valid_records": 1,
        }
        (prepared / "dataset.json").write_text(json.dumps(metadata))
    return root


def test_build_and_stage_versioned_archive(dataset_root: Path, tmp_path: Path) -> None:
    """Reproduce the archive and stage a complete snapshot without modifying inputs."""
    first = tmp_path / "first.tar"
    second = tmp_path / "second.tar"
    first_bundle = build_archive(dataset_root, first)
    dataset_json = dataset_root / "data/processed/cuwm_export_text/dataset.json"
    metadata = json.loads(dataset_json.read_text())
    dataset_json.write_text(json.dumps(metadata | {"created_at": "2026-12-12T00:00:00Z"}))
    assert build_archive(dataset_root, second) == first_bundle
    assert first.read_bytes() == second.read_bytes()
    checksum = hashlib.sha256(first.read_bytes()).hexdigest()
    assert first.with_suffix(".tar.sha256").read_text().split()[0] == checksum
    staged = tmp_path / "staged"
    assert stage_archive(first, staged, checksum) == first_bundle
    assert stage_archive(first, staged, checksum) == first_bundle
    assert (staged / "data/raw/cuwm/edit_images/before.png").read_bytes() == b"before"
    assert pl.read_parquet(staged / "data/processed/cuwm_export_text/manifest.parquet").height == 1
    assert metadata["splits_fingerprint"] == first_bundle["datasets"]["text"]["splits_fingerprint"]


def test_build_rejects_changed_source_frame(dataset_root: Path, tmp_path: Path) -> None:
    """Keep corrupt or changed inputs out of a published archive."""
    (dataset_root / "data/raw/cuwm/edit_images/before.png").write_bytes(b"corrupt")
    archive_path = tmp_path / "archive.tar"
    with pytest.raises(ValueError, match="SHA-256"):
        build_archive(dataset_root, archive_path)
    assert not archive_path.exists()


def test_build_rejects_conflicting_labels(dataset_root: Path, tmp_path: Path) -> None:
    """Reject prepared snapshots with different labels for the same transition."""
    prepared = dataset_root / "data/processed/cuwm_export_edit"
    path = prepared / "manifest.parquet"
    manifest = pl.read_parquet(path).with_columns(
        pl.lit("An older label.").alias("text_description")
    )
    manifest.write_parquet(path)
    metadata_path = prepared / "dataset.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["manifest_fingerprint"] = fingerprint_frame(manifest)
    metadata_path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="different supervision"):
        build_archive(dataset_root, tmp_path / "archive.tar")


def test_stage_rejects_wrong_digest(dataset_root: Path, tmp_path: Path) -> None:
    """Reject unreliable source copies without leaving a stage directory."""
    archive_path = tmp_path / "archive.tar"
    build_archive(dataset_root, archive_path)
    destination = tmp_path / "staged"
    with pytest.raises(ValueError, match="SHA-256"):
        stage_archive(archive_path, destination, "0" * 64)
    assert not destination.exists()


def test_stage_rejects_empty_inventory(tmp_path: Path) -> None:
    """Require both trainer datasets in a valid versioned archive."""
    archive_path = tmp_path / "empty.tar"
    bundle = {"format": 1, "files": {}, "datasets": {}}
    encoded = (json.dumps(bundle, sort_keys=True, indent=2) + "\n").encode()
    bundle["version"] = hashlib.sha256(encoded).hexdigest()
    metadata = json.dumps(bundle).encode()
    with tarfile.open(archive_path, "w") as archive:
        header = tarfile.TarInfo("bundle.json")
        header.size = len(metadata)
        archive.addfile(header, BytesIO(metadata))
    with pytest.raises(ValueError, match="prepared datasets"):
        stage_archive(
            archive_path, tmp_path / "staged", hashlib.sha256(archive_path.read_bytes()).hexdigest()
        )


@pytest.mark.parametrize(
    "name,kind", [("../escape", tarfile.REGTYPE), ("symlink", tarfile.SYMTYPE)]
)
def test_stage_rejects_unsafe_members(tmp_path: Path, name: str, kind: bytes) -> None:
    """Reject untrusted paths and links even with a matching archive checksum."""
    archive_path = tmp_path / "unsafe.tar"
    with tarfile.open(archive_path, "w") as archive:
        metadata = b'{"format": 1, "files": {}, "datasets": {}}'
        header = tarfile.TarInfo("bundle.json")
        header.size = len(metadata)
        archive.addfile(header, BytesIO(metadata))
        member = tarfile.TarInfo(name)
        member.type = kind
        member.linkname = "../escape"
        archive.addfile(member)
    destination = tmp_path / "staged"
    with pytest.raises(ValueError):
        stage_archive(
            archive_path, destination, hashlib.sha256(archive_path.read_bytes()).hexdigest()
        )
    assert not destination.exists()
    assert not (tmp_path / "escape").exists()
