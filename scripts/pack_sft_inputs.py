import argparse
import json
import logging
import sys
from pathlib import Path

from transition_eval.sft_inputs import (
    STAGED_BUNDLE_FILE,
    build_inputs_archive,
    stage_inputs_archive,
    verify_staged_inputs,
)

logger = logging.getLogger(__name__)


def main() -> None:
    """Pack the E1-SFT inputs into one archive, or stage and verify the archive on a runner."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
        stream=sys.stdout,
        force=True,
    )
    parser = argparse.ArgumentParser(description=main.__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="Pack the inputs from a checkout with a base run.")
    build.add_argument("--root", type=Path, required=True, help="Checkout with data and base run.")
    build.add_argument("--base-config", type=Path, default=Path("config/transition-quality.toml"))
    build.add_argument("--split", default="test")
    build.add_argument("--structured-beliefs", type=Path, required=True)
    build.add_argument("--output", type=Path, required=True)
    stage = commands.add_parser("stage", help="Extract and verify the archive in a checkout.")
    stage.add_argument("--archive", type=Path, required=True)
    stage.add_argument("--archive-sha256", required=True)
    stage.add_argument("--destination", type=Path, default=Path.cwd())
    stage.add_argument("--base-config", type=Path, default=Path("config/transition-quality.toml"))
    stage.add_argument("--split", default="test")
    args = parser.parse_args()
    if args.command == "build":
        bundle = build_inputs_archive(
            args.root.resolve(),
            args.base_config,
            args.split,
            args.structured_beliefs,
            args.output.resolve(),
        )
        logger.info("Archive SHA-256 %s", bundle["archive_sha256"])
        logger.info("Counts: %s", json.dumps(bundle["counts"], indent=2))
        return
    bundle = stage_inputs_archive(args.archive, args.destination.resolve(), args.archive_sha256)
    counts = verify_staged_inputs(args.destination.resolve(), args.base_config, args.split, bundle)
    logger.info("Staged %s; counts %s", STAGED_BUNDLE_FILE, json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
