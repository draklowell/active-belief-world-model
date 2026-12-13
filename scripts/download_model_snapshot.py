import argparse
import logging
import subprocess
import sys
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

from transition_eval.model_files import (
    ModelFile,
    build_aria2_command,
    find_incomplete_files,
    select_model_files,
)

logger = logging.getLogger(__name__)


def list_revision_files(repository: str, revision: str) -> list[ModelFile]:
    """List the files of a pinned revision with their sizes and LFS digests.

    Args:
        repository: Hub repository.
        revision: Commit SHA.

    Returns:
        Every file of the revision.
    """
    info = HfApi().model_info(repository, revision=revision, files_metadata=True)
    return [
        ModelFile(sibling.rfilename, sibling.size or 0, sibling.lfs.sha256 if sibling.lfs else None)
        for sibling in info.siblings or []
    ]


def main() -> None:
    """Download the files of a pinned model revision and check their sizes."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
        stream=sys.stdout,
        force=True,
    )
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--repository", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--exclude", action="append", default=[], metavar="GLOB")
    parser.add_argument("--backend", choices=["hub", "aria2c"], default="hub")
    args = parser.parse_args()
    files = select_model_files(list_revision_files(args.repository, args.revision), args.exclude)
    args.destination.mkdir(parents=True, exist_ok=True)
    logger.info(
        "Downloading %d files, %.1f GB, from %s@%s with %s",
        len(files),
        sum(file.size for file in files) / 1e9,
        args.repository,
        args.revision,
        args.backend,
    )
    if args.backend == "hub":
        snapshot_download(
            args.repository,
            revision=args.revision,
            local_dir=args.destination,
            ignore_patterns=args.exclude or None,
        )
    else:
        for file in find_incomplete_files(args.destination, files):
            expected = next(candidate for candidate in files if candidate.name == file)
            subprocess.run(
                build_aria2_command(args.repository, args.revision, expected, args.destination),
                check=True,
            )
    incomplete = find_incomplete_files(args.destination, files)
    if incomplete:
        raise RuntimeError(f"Incomplete files after the download: {incomplete}")
    logger.info("Snapshot of %s is complete in %s", args.repository, args.destination)


if __name__ == "__main__":
    main()
