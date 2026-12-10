import logging

import polars as pl

from experiment_log import format_timestamp, write_json
from training.config import DataPreparationConfig
from training.manifest import (
    DATASET_METADATA_FILE,
    INVALID_RECORDS_FILE,
    MANIFEST_FILE,
    REPORT_FILE,
    SPLITS_FILE,
    summarize_validation,
    validate_transitions,
)
from training.runs import collect_environment, fingerprint_frame
from training.sources import load_source_transitions
from training.splits import assign_trajectory_splits

logger = logging.getLogger(__name__)


def prepare_transition_dataset(
    config: DataPreparationConfig, should_overwrite: bool = False
) -> dict:
    """Build the canonical transition manifest, its validation report, and trajectory splits.

    Load transitions through the configured source adapter, validate records and screenshots,
    assign every valid trajectory to one split or preserve the export splits, and write
    `manifest.parquet` with valid
    transitions, `invalid_records.parquet` with rejected records and their issues,
    `splits.jsonl`, `validation_report.json`, and `dataset.json` with version metadata and
    fingerprints. An existing manifest is kept unless `should_overwrite` is set.

    Args:
        config: Data preparation configuration.
        should_overwrite: Replace an existing prepared dataset in the output directory.

    Returns:
        Dataset metadata written to `dataset.json`.
    """
    output_dir = config.output_dir
    if (output_dir / MANIFEST_FILE).exists() and not should_overwrite:
        raise FileExistsError(f"{output_dir / MANIFEST_FILE} exists; pass --overwrite to replace.")
    transitions, source_statistics = load_source_transitions(config.source)
    if "split" in transitions.columns:
        splits = transitions.select("trajectory_id", "split").unique().sort("trajectory_id")
        if splits["trajectory_id"].is_duplicated().any():
            raise ValueError("The source export assigns some trajectories to multiple splits.")
    else:
        splits = None
    logger.info("Validating %d transitions and their screenshots", transitions.height)
    validated = validate_transitions(
        transitions, config.image_root, config.decode_images, config.workers
    )
    report = summarize_validation(validated) | {"source": source_statistics}
    is_valid = pl.col("issues").list.len() == 0
    valid = validated.filter(is_valid).drop("issues")
    if splits is None:
        splits = assign_trajectory_splits(
            valid["trajectory_id"].to_list(), config.splits, config.seed
        )
        valid = valid.join(splits, on="trajectory_id", how="left")
    manifest = valid.sort("sample_id")
    split_counts = {
        split: {"trajectories": trajectory_count, "transitions": transition_count}
        for split, trajectory_count, transition_count in manifest.group_by("split")
        .agg(pl.col("trajectory_id").n_unique(), pl.len())
        .sort("split")
        .iter_rows()
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest.write_parquet(output_dir / MANIFEST_FILE)
    validated.filter(~is_valid).write_parquet(output_dir / INVALID_RECORDS_FILE)
    splits.write_ndjson(output_dir / SPLITS_FILE)
    write_json(output_dir / REPORT_FILE, report)
    dataset_metadata = {
        "created_at": format_timestamp(),
        "config": config.model_dump(mode="json"),
        "records": report["records"],
        "valid_records": report["valid_records"],
        "split_counts": split_counts,
        "manifest_fingerprint": fingerprint_frame(manifest),
        "splits_fingerprint": fingerprint_frame(splits),
        "environment": collect_environment(),
    }
    write_json(output_dir / DATASET_METADATA_FILE, dataset_metadata)
    logger.info(
        "Wrote %d valid of %d records to %s",
        report["valid_records"],
        report["records"],
        output_dir,
    )
    return dataset_metadata
