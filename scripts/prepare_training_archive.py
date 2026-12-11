import argparse
import logging
import sys
from pathlib import Path

from training.data_archive import build_archive, stage_archive

logger = logging.getLogger(__name__)


def main() -> None:
    """Build a versioned CUWM dataset archive or stage it on a training machine."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
        stream=sys.stdout,
        force=True,
    )
    parser = argparse.ArgumentParser(description=main.__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="Package both prepared CUWM datasets.")
    build.add_argument("--root", type=Path, default=Path.cwd())
    build.add_argument("--output", type=Path, required=True)
    stage = commands.add_parser("stage", help="Stage and verify a dataset on local disk.")
    stage.add_argument("--archive", type=Path, required=True)
    stage.add_argument("--archive-sha256", required=True)
    stage.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "build":
        logger.info("Packaging prepared CUWM datasets into %s", args.output)
        bundle = build_archive(args.root, args.output)
        destination = args.output
    else:
        logger.info("Staging CUWM datasets in %s", args.destination)
        bundle = stage_archive(args.archive, args.destination, args.archive_sha256)
        destination = args.destination
    logger.info("Dataset %s is ready at %s", bundle["version"], destination)


if __name__ == "__main__":
    main()
