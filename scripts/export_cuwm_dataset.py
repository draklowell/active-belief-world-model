#!/usr/bin/env python
"""Export labelled CUWM transitions as model-ready training records for both stages.

Reads the labels written by label_cuwm_transitions.py with their transitions and screenshots, and
writes one JSON Lines file per stage and split, resized screenshots, and export_info.json with the
settings and counts. The text records hold the screenshot and prompt that CUWM sends to its text
model at inference with the cleaned label as the response. The image records hold the current and
next screenshot with the image editing prompt that CUWM renders from the same label. Screenshots
that are already resized are kept, so a rerun with new labels writes only the records.
"""

import argparse
import base64
import json
import logging
import re
import sys
import tomllib
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import polars as pl
from PIL import Image

from agents.qwen3vl_common import process_image, smart_resize
from agents.qwen3vl_cuwm import PROMPT_SET
from prompts import render
from world_models.cuwm import IMAGE_ATTACHMENT_MARKER

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
    stream=sys.stdout,
    force=True,
)
logger = logging.getLogger(__name__)

TEXT_IMAGES = "text_images"
EDIT_IMAGES = "edit_images"
EDIT_IMAGE_FACTOR = 16
TOP_BAR_ROWS = 40
CHANNEL_DIFFERENCE = 24
OPENER_PATTERN = (
    r"(?:In the Next UI Screenshot, |In the resulting state, "
    r"|Based on the transition from the first to the second screenshot, )(\S)"
)
LABEL_REWRITES = {
    r"\s*\n\s*": " ",
    r"The Next UI Screenshot will": "The UI will",
    r" in the Next UI Screenshot\b": "",
    r"\bthe first screenshot\b": "the current UI",
    r"\bopen in the first image\b": "open in the current UI",
}
LEAK_PATTERN = (
    r"(?i)next ui screenshot|resulting state|(?:first|second|next) screenshot|second image"
)


def clean_label(label: str) -> str:
    """Join the paragraphs of a label and remove references to the second screenshot.

    Args:
        label: Label text written by the teacher.

    Returns:
        Label as one paragraph that describes the next state without naming its screenshot.
    """
    for pattern, replacement in LABEL_REWRITES.items():
        label = re.sub(pattern, replacement, label)
    return re.sub(OPENER_PATTERN, lambda match: match[1].upper(), label).strip()


def read_labels(path: Path) -> pl.DataFrame:
    """Read the cleaned labels and the checkpoint and template that wrote them.

    Args:
        path: JSON Lines file written by label_cuwm_transitions.py.

    Returns:
        Frame with task_id, index, response, is_rewritten, checkpoint and template.
    """
    with path.open() as lines:
        records = [json.loads(line) for line in lines if line.strip()]
    return pl.DataFrame(
        [
            {
                "task_id": record["task_id"],
                "index": record["index"],
                "response": clean_label(record["label"]),
                "is_rewritten": clean_label(record["label"]) != record["label"],
                "checkpoint": record["teacher"]["checkpoint"],
                "template": record["teacher"]["template"],
            }
            for record in records
        ]
    )


def select_labelled(
    transitions: pl.DataFrame, labels: pl.DataFrame, excluded: list[str]
) -> tuple[pl.DataFrame, dict[str, list[str]]]:
    """Join the labels to their transitions and drop the unlabelled and excluded ones.

    A label without a transition and an excluded transition that is not in the sample raise a
    ValueError, because both mean that the files do not belong together.

    Args:
        transitions: Sample with task_id, index and the transition columns.
        labels: Labels returned by `read_labels`.
        excluded: Transitions to leave out, each as task id, slash and step index.

    Returns:
        Exported transitions with an `id` column in task id and step index order, and the ids of
        the `unlabelled` and `excluded` transitions that were dropped.
    """
    identifier = pl.format("{}/{}", "task_id", "index").alias("id")
    sample = transitions.with_columns(identifier).sort("task_id", "index")
    labelled = labels.with_columns(identifier)
    unknown = (set(labelled["id"]) | set(excluded)) - set(sample["id"])
    if unknown:
        raise ValueError(f"{len(unknown)} ids are not in the sample, such as {min(unknown)}.")
    joined = sample.join(
        labelled.drop("task_id", "index"), on="id", how="left", maintain_order="left"
    )
    is_labelled = pl.col("response").is_not_null()
    is_excluded = pl.col("id").is_in(excluded)
    dropped = {
        "unlabelled": joined.filter(~is_labelled)["id"].to_list(),
        "excluded": joined.filter(is_labelled, is_excluded)["id"].to_list(),
    }
    return joined.filter(is_labelled, ~is_excluded), dropped


def measure_change(names: tuple[str, str], images_dir: Path) -> float:
    """Measure the share of pixels that change between two screenshots below the top bar.

    Args:
        names: File names of the current and next screenshot.
        images_dir: Directory holding the screenshots.

    Returns:
        Fraction of all pixels whose largest channel difference exceeds CHANNEL_DIFFERENCE, with
        the rows of the top bar counted as unchanged.
    """
    current, following = (
        np.asarray(Image.open(images_dir / name).convert("RGB"), dtype=np.int16) for name in names
    )
    difference = np.abs(current - following).max(axis=2)
    difference[:TOP_BAR_ROWS] = 0
    return float((difference > CHANNEL_DIFFERENCE).mean())


def write_text_image(name: str, images_dir: Path, output_dir: Path) -> None:
    """Write a screenshot as the agent processes it before passing it to CUWM.

    Args:
        name: File name of the screenshot.
        images_dir: Directory holding the screenshots.
        output_dir: Directory of the export.
    """
    target = output_dir / TEXT_IMAGES / name
    if not target.exists():
        partial_target = target.with_suffix(".partial")
        partial_target.write_bytes(
            base64.b64decode(process_image((images_dir / name).read_bytes()))
        )
        partial_target.replace(target)


def write_edit_image(name: str, images_dir: Path, output_dir: Path, max_pixels: int) -> None:
    """Write a screenshot within the pixel budget of the image editing model.

    Args:
        name: File name of the screenshot.
        images_dir: Directory holding the screenshots.
        output_dir: Directory of the export.
        max_pixels: Maximum number of pixels of the written screenshot.
    """
    target = output_dir / EDIT_IMAGES / name
    if not target.exists():
        partial_target = target.with_suffix(".partial")
        with Image.open(images_dir / name) as source:
            height, width = smart_resize(
                source.height, source.width, EDIT_IMAGE_FACTOR, max_pixels=max_pixels
            )
            resized = source.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
        resized.save(partial_target, format="PNG")
        partial_target.replace(target)


def build_text_record(row: dict) -> dict:
    """Build the training record of the text model from an exported transition.

    Args:
        row: Transition with its response and changed fraction.

    Returns:
        Record with the screenshot path, the inference prompt and the response.
    """
    prompt = render(
        f"{PROMPT_SET}/textual_state_transition.j2",
        image=IMAGE_ATTACHMENT_MARKER,
        action=row["tool_call"],
        gui_description=row["gui_description"],
        belief=None,
    )
    return {
        "id": row["id"],
        "domain": row["domain"],
        "image": f"{TEXT_IMAGES}/{row['image']}",
        "prompt": prompt,
        "response": row["response"],
        "changed_fraction": row["changed_fraction"],
    }


def build_image_record(row: dict) -> dict:
    """Build the training record of the image editing model from an exported transition.

    Args:
        row: Transition with its response and changed fraction.

    Returns:
        Record with the paths of the current and next screenshot and the inference prompt.
    """
    prompt = render(f"{PROMPT_SET}/image_preservation.j2", text_description=row["response"])
    return {
        "id": row["id"],
        "domain": row["domain"],
        "source_image": f"{EDIT_IMAGES}/{row['image']}",
        "target_image": f"{EDIT_IMAGES}/{row['next_image']}",
        "prompt": prompt,
        "changed_fraction": row["changed_fraction"],
    }


def write_records(path: Path, records: Iterable[dict]) -> None:
    """Write records as JSON Lines, replacing an earlier file.

    Args:
        path: Output file, whose directory is created.
        records: Records to write.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as output:
        output.writelines(json.dumps(record) + "\n" for record in records)


def main() -> None:
    """Export the labelled transitions, their resized screenshots and the export summary.

    Every screenshot must be on disk and no label may still name the second screenshot before
    anything is written.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/cuwm-export.toml"))
    args = parser.parse_args()
    with args.config.open("rb") as config_file:
        settings = tomllib.load(config_file)
    images_dir = Path(settings["images_dir"])
    output_dir = Path(settings["output_dir"])

    labels = read_labels(Path(settings["labels"]))
    transitions = pl.read_parquet(settings["transitions"])
    exported, dropped = select_labelled(transitions, labels, settings["excluded"])
    leaking = exported.filter(pl.col("response").str.contains(LEAK_PATTERN))["id"].to_list()
    if leaking:
        raise ValueError(f"{len(leaking)} labels name the second screenshot: {leaking[:5]}.")
    names = sorted(set(exported["image"]) | set(exported["next_image"]))
    missing = [name for name in names if not (images_dir / name).exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} screenshots are missing from {images_dir}.")

    for directory in (TEXT_IMAGES, EDIT_IMAGES):
        (output_dir / directory).mkdir(parents=True, exist_ok=True)
    logger.info("Exporting %d transitions with %d screenshots", exported.height, len(names))
    with ProcessPoolExecutor() as pool:
        pairs = list(zip(exported["image"], exported["next_image"]))
        changes = list(pool.map(partial(measure_change, images_dir=images_dir), pairs, chunksize=8))
        write_text = partial(write_text_image, images_dir=images_dir, output_dir=output_dir)
        list(pool.map(write_text, sorted(set(exported["image"])), chunksize=8))
        write_edit = partial(
            write_edit_image,
            images_dir=images_dir,
            output_dir=output_dir,
            max_pixels=settings["image_max_pixels"],
        )
        list(pool.map(write_edit, names, chunksize=8))

    exported = exported.with_columns(pl.Series("changed_fraction", changes, dtype=pl.Float64))
    for split in transitions["split"].unique():
        records = exported.filter(pl.col("split") == split).to_dicts()
        write_records(output_dir / f"text/{split}.jsonl", map(build_text_record, records))
        write_records(output_dir / f"image/{split}.jsonl", map(build_image_record, records))
    info = {
        "settings": settings,
        "dropped": dropped,
        "rows": exported.group_by("split").len("rows").sort("split").to_dicts(),
        "rewritten_labels": exported["is_rewritten"].sum(),
        "teachers": exported.group_by("checkpoint", "template")
        .len("rows")
        .sort("checkpoint", "template")
        .to_dicts(),
    }
    (output_dir / "export_info.json").write_text(json.dumps(info, indent=2) + "\n")
    logger.info(
        "Exported %d transitions to %s, dropped %d unlabelled and %d excluded",
        exported.height,
        output_dir,
        len(dropped["unlabelled"]),
        len(dropped["excluded"]),
    )


if __name__ == "__main__":
    main()
