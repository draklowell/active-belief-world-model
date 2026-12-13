from dataclasses import dataclass
from fnmatch import fnmatch
from pathlib import Path

HUB_URL = "https://huggingface.co"


@dataclass(frozen=True)
class ModelFile:
    """One file of a pinned model revision.

    Attributes:
        name: Path of the file inside the repository.
        size: Size in bytes.
        sha256: SHA-256 of a large file stored with Git LFS, or None for a small file.
    """

    name: str
    size: int
    sha256: str | None


def select_model_files(siblings: list[ModelFile], excluded: list[str]) -> list[ModelFile]:
    """Drop the files a download does not need.

    Args:
        siblings: Every file of the revision.
        excluded: Glob patterns of files to leave out.

    Returns:
        The remaining files in repository order.
    """
    return [
        file for file in siblings if not any(fnmatch(file.name, pattern) for pattern in excluded)
    ]


def find_incomplete_files(destination: Path, files: list[ModelFile]) -> list[str]:
    """List the files that are absent or have the wrong size.

    Args:
        destination: Directory holding the downloaded snapshot.
        files: Files that must be present.

    Returns:
        Names of the absent or truncated files.
    """
    return [
        file.name
        for file in files
        if not (destination / file.name).is_file()
        or (destination / file.name).stat().st_size != file.size
    ]


def build_aria2_command(
    repository: str, revision: str, file: ModelFile, destination: Path
) -> list[str]:
    """Build the aria2c command that downloads one file with checksum verification.

    Args:
        repository: Hub repository, such as `owner/name`.
        revision: Commit SHA of the revision.
        file: File to download.
        destination: Directory receiving the snapshot.

    Returns:
        Command arguments; large files carry their SHA-256 so aria2c verifies them.
    """
    target = destination / file.name
    checksum = [f"--checksum=sha-256={file.sha256}"] if file.sha256 else []
    return [
        "aria2c",
        "--max-connection-per-server=16",
        "--split=16",
        "--min-split-size=64M",
        "--continue=true",
        "--file-allocation=none",
        "--auto-file-renaming=false",
        "--allow-overwrite=true",
        "--console-log-level=warn",
        "--summary-interval=60",
        *checksum,
        "--dir",
        str(target.parent),
        "--out",
        target.name,
        f"{HUB_URL}/{repository}/resolve/{revision}/{file.name}",
    ]
