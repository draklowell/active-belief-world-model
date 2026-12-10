import argparse
import json
import logging
import sys
from pathlib import Path

from training.config import load_data_preparation_config
from training.preparation import prepare_transition_dataset

logger = logging.getLogger(__name__)


def main() -> None:
    """Build the canonical CUWM transition manifest, validation report, and trajectory splits."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
        stream=sys.stdout,
        force=True,
    )
    parser = argparse.ArgumentParser(
        description="Prepare the shared transition dataset for CUWM training."
    )
    parser.add_argument("--config", type=Path, default=Path("config/training/data.toml"))
    parser.add_argument(
        "--overwrite", action="store_true", help="Replace an existing prepared dataset."
    )
    args = parser.parse_args()
    dataset_metadata = prepare_transition_dataset(
        load_data_preparation_config(args.config), args.overwrite
    )
    logger.info("Split counts: %s", json.dumps(dataset_metadata["split_counts"]))


if __name__ == "__main__":
    main()
