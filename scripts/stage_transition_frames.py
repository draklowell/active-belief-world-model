import argparse
import base64
import logging
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import polars as pl
from PIL import Image

from agentnet import DATA_DIR, IMAGES_DIR, SUBSET_FILES
from agents.qwen3vl_common import process_image
from transition_eval.steps import load_trajectory_steps, read_export_sample_ids

logger = logging.getLogger(__name__)

EDIT_IMAGE_SIZE = (1360, 768)


def list_frames(export_root: Path, output: Path) -> None:
    """Write the AgentNet frames that history replay and manifest validation need.

    Every step up to and including the step after each sample's own step is listed, so the
    screenshot before every executed action and the one after it are available.

    Args:
        export_root: Directory holding the CUWM export label files.
        output: Parquet file receiving `task_id`, `domain`, `image` and `next_image` rows in the
            layout that `download_agentnet_images.py --transitions` reads.
    """
    samples = read_export_sample_ids(export_root)
    steps = load_trajectory_steps(
        DATA_DIR / SUBSET_FILES["ubuntu"], samples["trajectory_id"].unique().to_list()
    )
    needed = (
        steps.join(
            samples.group_by("trajectory_id").agg(pl.col("step_id").max().alias("last_step")),
            on="trajectory_id",
        )
        .with_columns(pl.col("image").shift(-1).over("trajectory_id").alias("next_image"))
        .filter(pl.col("index") <= pl.col("last_step"))
        .with_columns(pl.col("next_image").fill_null(pl.col("image")))
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    needed.select(
        pl.col("trajectory_id").alias("task_id"), "domain", "image", "next_image"
    ).write_parquet(output)
    logger.info(
        "Listed %d steps of %d trajectories", needed.height, needed["trajectory_id"].n_unique()
    )


def write_processed_frame(names: tuple[Path, Path]) -> None:
    """Write the agent's processed version of one AgentNet frame unless it exists.

    Args:
        names: Source AgentNet frame and destination file.
    """
    source, target = names
    if not target.exists():
        target.write_bytes(base64.b64decode(process_image(source.read_bytes())))


def materialize_frames(export_root: Path, frames: Path, image_root: Path, workers: int) -> None:
    """Recreate the export's screenshots and the history frames from AgentNet frames.

    Every listed frame is processed with the agent's `process_image`, which gives the 1920x1088
    frames the CUWM agent sends to Qwen3-VL and equals the export's textual frames. The
    image-edit frames are used only to validate the manifest, so they are resized to the
    export's 1360x768 without matching its unknown resize recipe.

    Args:
        export_root: Directory holding the CUWM export label files.
        frames: Parquet file written by the `list` stage.
        image_root: Directory receiving `text_images/` and `edit_images/`.
        workers: Number of processes encoding frames.
    """
    for directory in ("text_images", "edit_images"):
        (image_root / directory).mkdir(parents=True, exist_ok=True)
    listed = pl.read_parquet(frames)
    names = pl.concat([listed["image"], listed["next_image"]]).unique().sort()
    with ProcessPoolExecutor(workers) as pool:
        list(
            pool.map(
                write_processed_frame,
                [(IMAGES_DIR / name, image_root / "text_images" / name) for name in names],
                chunksize=16,
            )
        )
    samples = read_export_sample_ids(export_root)
    following = listed.select(
        pl.col("task_id").alias("trajectory_id"), pl.col("image"), "next_image"
    ).unique()
    exported = samples.join(following, on=["trajectory_id", "image"], how="left")
    for name in pl.concat([exported["image"], exported["next_image"].drop_nulls()]).unique():
        target = image_root / "edit_images" / name
        if not target.exists():
            with Image.open(IMAGES_DIR / name) as frame:
                frame.resize(EDIT_IMAGE_SIZE).save(target)
    logger.info("Materialized %d processed frames under %s", names.len(), image_root)


def main() -> None:
    """Stage the screenshots of the CUWM export's validation and test splits."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
        stream=sys.stdout,
        force=True,
    )
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("stage", choices=["list", "materialize"])
    parser.add_argument("--export-root", type=Path, default=Path("data/raw/cuwm_updated"))
    parser.add_argument(
        "--frames", type=Path, default=Path("data/interim/transition_eval/frames.parquet")
    )
    parser.add_argument("--image-root", type=Path, default=Path("data/raw/cuwm"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.stage == "list":
        list_frames(args.export_root, args.frames)
    else:
        materialize_frames(args.export_root, args.frames, args.image_root, args.workers)


if __name__ == "__main__":
    main()
