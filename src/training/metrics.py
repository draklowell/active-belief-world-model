import math

import numpy as np
import polars as pl
import polars.selectors as cs
from PIL import Image
from skimage.metrics import structural_similarity


def to_unit_array(image: Image.Image) -> np.ndarray:
    """Convert an image to an RGB float array with values in [0, 1].

    Args:
        image: Image of any mode.

    Returns:
        Array of shape (height, width, 3).
    """
    return np.asarray(image.convert("RGB"), dtype=np.float64) / 255.0


def change_mask(current: np.ndarray, expected: np.ndarray, threshold: float) -> np.ndarray:
    """Find pixels that change between the current and the expected next screenshot.

    Args:
        current: Current screenshot as a unit RGB array.
        expected: Expected next screenshot as a unit RGB array of the same shape.
        threshold: Largest per-channel absolute difference treated as unchanged.

    Returns:
        Boolean array of shape (height, width) that is true for changed pixels.
    """
    return (np.abs(current - expected) > threshold).any(axis=-1)


def compare_to_expected(prediction: np.ndarray, expected: np.ndarray, mask: np.ndarray) -> dict:
    """Measure reconstruction errors of a prediction globally and inside and outside a mask.

    Region errors are None when the region is empty, because no pixels are measured there.

    Args:
        prediction: Predicted screenshot as a unit RGB array.
        expected: Expected screenshot as a unit RGB array of the same shape.
        mask: Changed-pixel mask from change_mask.

    Returns:
        Mean absolute error, PSNR in decibels (infinite for identical images), SSIM, and mean
        absolute errors on changed and unchanged pixels.
    """
    pixel_error = np.abs(prediction - expected).mean(axis=-1)
    squared_error = float(np.square(prediction - expected).mean())
    return {
        "mae": float(pixel_error.mean()),
        "psnr": 10 * math.log10(1 / squared_error) if squared_error > 0 else math.inf,
        "ssim": float(structural_similarity(prediction, expected, channel_axis=-1, data_range=1.0)),
        "changed_mae": float(pixel_error[mask].mean()) if mask.any() else None,
        "unchanged_mae": float(pixel_error[~mask].mean()) if (~mask).any() else None,
    }


def realization_metrics(
    generated: Image.Image, expected: Image.Image, current: Image.Image, threshold: float
) -> dict:
    """Compare a generated screenshot and the unchanged-input baseline with the expected one.

    The unchanged-input baseline predicts the current screenshot, which is exact outside the
    changed region by construction. Region errors are diagnostics based on pixel differences
    between the current and expected screenshots, not a semantic evaluation.

    Args:
        generated: Screenshot produced by the visual model.
        expected: Ground-truth next screenshot.
        current: Current screenshot given to the visual model.
        threshold: Largest per-channel absolute difference treated as unchanged.

    Returns:
        Changed pixel share and the metrics of compare_to_expected for `generated` and
        `unchanged_input`.
    """
    expected_array = to_unit_array(expected)
    current_array = to_unit_array(current)
    mask = change_mask(current_array, expected_array, threshold)
    return {
        "changed_fraction": float(mask.mean()),
        "generated": compare_to_expected(to_unit_array(generated), expected_array, mask),
        "unchanged_input": compare_to_expected(current_array, expected_array, mask),
    }


def aggregate_metrics(records: list[dict]) -> dict[str, float | int | None]:
    """Average numeric sample metrics, flattening nested metric groups.

    Null values are skipped, and infinite values are excluded from the mean and counted
    separately, so identical images do not dominate PSNR.

    Args:
        records: Sample-level metric records with numeric or nested numeric values.

    Returns:
        Sample count, mean of each metric named by its dotted path, and the count of infinite
        values of each metric that has any.
    """
    frame = pl.DataFrame(records, infer_schema_length=None)
    while any(isinstance(dtype, pl.Struct) for dtype in frame.dtypes):
        frame = frame.unnest(cs.struct(), separator=".")
    numeric = frame.select((cs.numeric() | cs.by_dtype(pl.Null)).cast(pl.Float64))
    summary: dict[str, float | int | None] = {"samples": frame.height}
    for name in numeric.columns:
        values = pl.col(name).drop_nulls()
        mean, infinite = numeric.select(
            values.filter(values.is_finite()).mean().alias("mean"),
            (~values.is_finite()).sum().alias("infinite"),
        ).row(0)
        summary[name] = mean
        if infinite:
            summary[f"{name}.infinite"] = infinite
    return summary
