import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

import polars as pl
from PIL import Image

from training.config import CANONICAL_COLUMNS, LABEL_QUALITY_LEVELS, QualityFilter

MANIFEST_SCHEMA = pl.Schema(
    {
        "sample_id": pl.String(),
        "trajectory_id": pl.String(),
        "step_id": pl.Int64(),
        "current_screenshot": pl.String(),
        "next_screenshot": pl.String(),
        "action": pl.String(),
        "gui_description": pl.String(),
        "text_description": pl.String(),
        "app_name": pl.String(),
        "label_quality": pl.String(),
        "label_verified": pl.Boolean(),
        "label_confidence": pl.Float64(),
        "source": pl.String(),
        "label_source": pl.String(),
    }
)
REQUIRED_COLUMNS = ("trajectory_id", "step_id", "current_screenshot", "next_screenshot", "action")
OPTIONAL_TEXT_COLUMNS = (
    "gui_description",
    "text_description",
    "app_name",
    "source",
    "label_source",
)
MANIFEST_FILE = "manifest.parquet"
INVALID_RECORDS_FILE = "invalid_records.parquet"
SPLITS_FILE = "splits.jsonl"
REPORT_FILE = "validation_report.json"
DATASET_METADATA_FILE = "dataset.json"
INVALID_EXAMPLE_LIMIT = 20


def read_records(path: Path) -> pl.DataFrame:
    """Read source records from JSON Lines or Parquet.

    JSON objects and arrays nested in JSON Lines values, such as structured actions, are kept
    as JSON text serialized like the CUWM agent serializes tool calls, so no fields are added
    or dropped. Invalid JSON lines fail with their line number.

    Args:
        path: `.jsonl`, `.ndjson`, or `.parquet` file with one record per row.

    Returns:
        Frame with one row per record and the source column names.
    """
    if path.suffix == ".parquet":
        return pl.read_parquet(path)
    if path.suffix not in {".jsonl", ".ndjson"}:
        raise ValueError(f"Unsupported record file {path}; use JSON Lines or Parquet.")
    rows = []
    with path.open(encoding="utf-8") as records_file:
        for line_number, line in enumerate(records_file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number} is not valid JSON: {error.msg}.") from error
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{line_number} is not a JSON object.")
            rows.append(
                {
                    key: json.dumps(value) if isinstance(value, dict | list) else value
                    for key, value in record.items()
                }
            )
    return pl.DataFrame(rows, infer_schema_length=None, strict=False)


def blank_to_null(column: str) -> pl.Expr:
    """Build an expression replacing whitespace-only strings with null.

    Args:
        column: String column name.

    Returns:
        Expression named after the column.
    """
    return (
        pl.when(pl.col(column).str.strip_chars() == "")
        .then(None)
        .otherwise(pl.col(column))
        .alias(column)
    )


def canonicalize_records(
    records: pl.DataFrame, columns: dict[str, str], source_name: str | None = None
) -> pl.DataFrame:
    """Rename and cast source records to the canonical transition schema.

    Values that cannot be cast become null and are reported by validation. Blank optional
    text becomes null, `source` falls back to `source_name`, and a missing `sample_id` is
    derived as `{trajectory_id}:{step_id}`. Absent required columns fail immediately.

    Args:
        records: Source records.
        columns: Canonical column names mapped to source column names; unmapped canonical
            columns are read under their own names when present.
        source_name: Provenance used where records do not provide `source`.

    Returns:
        Frame with exactly the canonical columns in schema order.
    """
    sources = {canonical: columns.get(canonical, canonical) for canonical in CANONICAL_COLUMNS}
    missing = [name for name in REQUIRED_COLUMNS if sources[name] not in records.columns]
    if missing:
        raise ValueError(f"Source records lack required columns {missing}.")
    canonical = records.select(
        (
            pl.col(sources[name]).cast(dtype, strict=False)
            if sources[name] in records.columns
            else pl.lit(None, dtype)
        ).alias(name)
        for name, dtype in MANIFEST_SCHEMA.items()
    )
    return canonical.with_columns(
        *(blank_to_null(name) for name in OPTIONAL_TEXT_COLUMNS),
        pl.coalesce(
            pl.col("sample_id"), pl.format("{}:{}", pl.col("trajectory_id"), pl.col("step_id"))
        ).alias("sample_id"),
    ).with_columns(pl.col("source").fill_null(pl.lit(source_name, pl.String())))


def inspect_image(
    path: Path, should_decode: bool
) -> tuple[str | None, int | None, int | None, str | None]:
    """Check that a screenshot exists, is nonempty, and can be read, and digest its bytes.

    Args:
        path: Screenshot file.
        should_decode: Decode all pixel data instead of reading only the header.

    Returns:
        Issue name or None, followed by the width, height, and SHA-256 digest when readable.
    """
    if not path.is_file():
        return "missing_file", None, None, None
    content = path.read_bytes()
    if not content:
        return "empty_file", None, None, None
    try:
        with Image.open(BytesIO(content)) as image:
            if should_decode:
                image.load()
            return None, image.width, image.height, hashlib.sha256(content).hexdigest()
    except OSError, SyntaxError, ValueError:
        return "unreadable_image", None, None, None


def inspect_images(
    paths: list[str], image_root: Path, should_decode: bool, workers: int
) -> pl.DataFrame:
    """Inspect screenshots concurrently.

    Args:
        paths: Screenshot paths, relative to `image_root` unless absolute.
        image_root: Directory against which relative paths are resolved.
        should_decode: Decode all pixel data instead of reading only the header.
        workers: Number of inspection threads.

    Returns:
        Frame with `path`, `image_issue`, `width`, `height`, and `sha256` for each path.
    """
    with ThreadPoolExecutor(workers) as pool:
        results = list(
            pool.map(lambda path: inspect_image(image_root / path, should_decode), paths)
        )
    return pl.DataFrame(
        results,
        schema={
            "image_issue": pl.String(),
            "width": pl.Int64(),
            "height": pl.Int64(),
            "sha256": pl.String(),
        },
        orient="row",
    ).insert_column(0, pl.Series("path", paths, pl.String()))


def is_blank(column: str) -> pl.Expr:
    """Build an expression that is true for null or whitespace-only strings.

    Args:
        column: String column name.

    Returns:
        Boolean expression.
    """
    return pl.col(column).is_null() | (pl.col(column).str.strip_chars() == "")


def validate_transitions(
    transitions: pl.DataFrame, image_root: Path, should_decode_images: bool, workers: int
) -> pl.DataFrame:
    """Annotate canonical transitions with screenshot sizes and structural issues.

    Each row receives the width, height, and SHA-256 digest of both screenshots and an
    `issues` list that is empty for valid rows. Besides missing, blank, malformed, and
    duplicate values, the check reports screenshots that are missing, empty, or unreadable,
    and a `next_screenshot` that differs from the `current_screenshot` of the following step
    of the same trajectory. Identical current and next screenshots are valid no-change
    transitions.

    Args:
        transitions: Canonical transitions from canonicalize_records or a source adapter.
        image_root: Directory against which relative screenshot paths are resolved.
        should_decode_images: Decode all pixel data instead of reading only the header.
        workers: Number of screenshot inspection threads.

    Returns:
        Transitions with screenshot sizes and issues.
    """
    following = (
        transitions.select(
            "trajectory_id",
            (pl.col("step_id") - 1).alias("step_id"),
            pl.col("current_screenshot").alias("following_screenshot"),
        )
        .drop_nulls(["trajectory_id", "step_id"])
        .unique(["trajectory_id", "step_id"], keep="first", maintain_order=True)
    )
    paths = sorted(
        set(transitions["current_screenshot"].drop_nulls())
        | set(transitions["next_screenshot"].drop_nulls())
    )
    images = inspect_images(paths, image_root, should_decode_images, workers)
    annotated = (
        transitions.join(following, on=["trajectory_id", "step_id"], how="left")
        .join(
            images.select(
                pl.col("path").alias("current_screenshot"),
                pl.col("image_issue").alias("current_image_issue"),
                pl.col("width").alias("current_width"),
                pl.col("height").alias("current_height"),
                pl.col("sha256").alias("current_sha256"),
            ),
            on="current_screenshot",
            how="left",
        )
        .join(
            images.select(
                pl.col("path").alias("next_screenshot"),
                pl.col("image_issue").alias("next_image_issue"),
                pl.col("width").alias("next_width"),
                pl.col("height").alias("next_height"),
                pl.col("sha256").alias("next_sha256"),
            ),
            on="next_screenshot",
            how="left",
        )
    )
    checks = {
        "missing_sample_id": pl.col("sample_id").is_null(),
        "missing_trajectory_id": is_blank("trajectory_id"),
        "missing_step_id": pl.col("step_id").is_null(),
        "negative_step_id": pl.col("step_id") < 0,
        "missing_current_screenshot": is_blank("current_screenshot"),
        "missing_next_screenshot": is_blank("next_screenshot"),
        "missing_action": is_blank("action"),
        "duplicate_sample_id": pl.col("sample_id").is_not_null()
        & pl.col("sample_id").is_duplicated(),
        "duplicate_step": pl.col("step_id").is_not_null()
        & pl.struct("trajectory_id", "step_id").is_duplicated(),
        "invalid_label_quality": pl.col("label_quality").is_not_null()
        & ~pl.col("label_quality").is_in(LABEL_QUALITY_LEVELS),
        "invalid_label_confidence": pl.col("label_confidence").is_not_null()
        & ~pl.col("label_confidence").is_between(0.0, 1.0),
        "inconsistent_next_screenshot": pl.col("following_screenshot").is_not_null()
        & (pl.col("following_screenshot") != pl.col("next_screenshot")),
    }
    issues = pl.concat_list(
        *(pl.when(condition).then(pl.lit(name)) for name, condition in checks.items()),
        pl.format("current_screenshot_{}", pl.col("current_image_issue")),
        pl.format("next_screenshot_{}", pl.col("next_image_issue")),
    ).list.drop_nulls()
    return annotated.with_columns(issues.alias("issues")).drop(
        "following_screenshot", "current_image_issue", "next_image_issue"
    )


def count_values(frame: pl.DataFrame, column: str) -> dict[str, int]:
    """Count the values of a column, naming nulls `null`.

    Args:
        frame: Frame containing the column.
        column: Column to count.

    Returns:
        Values in sorted order mapped to their counts.
    """
    counts = frame.group_by(column).len().sort(column, nulls_last=True)
    return {"null" if value is None else str(value): count for value, count in counts.iter_rows()}


def summarize_validation(validated: pl.DataFrame) -> dict:
    """Summarize a validated transition frame as a JSON-compatible report.

    Args:
        validated: Output of validate_transitions.

    Returns:
        Record counts, issue counts, label coverage and quality, no-change and size-mismatch
        counts, screenshot sizes, and examples of invalid records.
    """
    is_valid = pl.col("issues").list.len() == 0
    valid = validated.filter(is_valid)
    invalid = validated.filter(~is_valid)
    issue_counts = (
        validated.select(pl.col("issues").explode().drop_nulls()).group_by("issues").len()
    )
    return {
        "records": validated.height,
        "valid_records": valid.height,
        "invalid_records": invalid.height,
        "issues": {issue: count for issue, count in issue_counts.sort("issues").iter_rows()},
        "valid_trajectories": valid["trajectory_id"].n_unique(),
        "labels": {
            "with_text_description": valid["text_description"].count(),
            "with_gui_description": valid["gui_description"].count(),
            "with_app_name": valid["app_name"].count(),
            "label_quality": count_values(valid, "label_quality"),
            "verified": valid["label_verified"].fill_null(False).sum(),
            "with_confidence": valid["label_confidence"].count(),
        },
        "identical_screenshot_paths": valid.filter(
            pl.col("current_screenshot") == pl.col("next_screenshot")
        ).height,
        "size_mismatches": valid.filter(
            (pl.col("current_width") != pl.col("next_width"))
            | (pl.col("current_height") != pl.col("next_height"))
        ).height,
        "screenshot_sizes": [
            {"width": width, "height": height, "records": count}
            for width, height, count in valid.group_by("current_width", "current_height")
            .len()
            .sort("len", descending=True)
            .iter_rows()
        ],
        "invalid_examples": [
            {"sample_id": sample_id, "issues": issues}
            for sample_id, issues in invalid.select("sample_id", "issues")
            .head(INVALID_EXAMPLE_LIMIT)
            .iter_rows()
        ],
    }


def filter_label_quality(frame: pl.DataFrame, criteria: QualityFilter) -> pl.DataFrame:
    """Keep transitions whose label metadata satisfies the configured criteria.

    Missing metadata passes criteria that are not configured. An allow-list, a verification
    requirement, or a confidence threshold drops rows lacking the corresponding metadata.

    Args:
        frame: Canonical transitions.
        criteria: Label-quality criteria.

    Returns:
        Transitions satisfying every criterion.
    """
    condition = pl.lit(True)
    if criteria.allowed_quality is not None:
        condition &= pl.col("label_quality").is_in(criteria.allowed_quality).fill_null(False)
    if criteria.excluded_quality:
        condition &= ~pl.col("label_quality").is_in(criteria.excluded_quality).fill_null(False)
    if criteria.require_verified:
        condition &= pl.col("label_verified").fill_null(False)
    if criteria.min_confidence is not None:
        condition &= (pl.col("label_confidence") >= criteria.min_confidence).fill_null(False)
    return frame.filter(condition)


def select_samples(
    manifest: pl.DataFrame,
    split: str,
    criteria: QualityFilter,
    required_columns: tuple[str, ...],
    should_require_equal_sizes: bool = False,
) -> tuple[pl.DataFrame, dict[str, int]]:
    """Select the transitions of one split that a training stage can use.

    Args:
        manifest: Prepared manifest with a `split` column.
        split: Split name, such as `train`.
        criteria: Label-quality criteria for this split.
        required_columns: Optional canonical columns the stage needs, such as
            `text_description`.
        should_require_equal_sizes: Drop transitions whose screenshots differ in size.

    Returns:
        Selected transitions sorted by `sample_id`, and counts of records in the split, records
        dropped for each missing column, size mismatch, or label quality, and selected records.
    """
    rows = manifest.filter(pl.col("split") == split)
    counts = {"split_records": rows.height}
    for column in required_columns:
        kept = rows.filter(pl.col(column).is_not_null())
        counts[f"missing_{column}"] = rows.height - kept.height
        rows = kept
    if should_require_equal_sizes:
        kept = rows.filter(
            (pl.col("current_width") == pl.col("next_width"))
            & (pl.col("current_height") == pl.col("next_height"))
        )
        counts["size_mismatch"] = rows.height - kept.height
        rows = kept
    selected = filter_label_quality(rows, criteria)
    counts["label_quality_filtered"] = rows.height - selected.height
    counts["selected"] = selected.height
    return selected.sort("sample_id"), counts


def load_manifest(dataset_dir: Path) -> pl.DataFrame:
    """Read the prepared manifest of valid transitions.

    Args:
        dataset_dir: Directory written by the data preparation script.

    Returns:
        Valid canonical transitions with screenshot sizes and their `split`.
    """
    return pl.read_parquet(dataset_dir / MANIFEST_FILE)


def load_dataset_metadata(dataset_dir: Path) -> dict:
    """Read the version metadata of a prepared dataset.

    Args:
        dataset_dir: Directory written by the data preparation script.

    Returns:
        Dataset metadata including source settings, seed, counts, and fingerprints.
    """
    return json.loads((dataset_dir / DATASET_METADATA_FILE).read_text(encoding="utf-8"))
