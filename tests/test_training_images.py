import math

import numpy as np
import pytest
from PIL import Image

from training.images import pad_to_multiple, prepare_edit_pair, resize_within
from training.metrics import aggregate_metrics, change_mask, realization_metrics


def test_resize_within_preserves_aspect_ratio_and_never_upscales() -> None:
    """Cap the longest side like the image client and leave small images unchanged."""
    image = Image.new("RGB", (1920, 1080))
    assert resize_within(image, 1344).size == (1344, 756)
    assert resize_within(image, None) is image
    assert resize_within(image, 4096) is image


def test_pad_to_multiple_adds_white_right_and_bottom_edges() -> None:
    """Align both sides without moving or stretching the content."""
    image = Image.new("RGB", (30, 17), (10, 20, 30))
    padded = pad_to_multiple(image, 16)
    assert padded.size == (32, 32)
    assert padded.getpixel((0, 0)) == (10, 20, 30)
    assert padded.getpixel((29, 16)) == (10, 20, 30)
    assert padded.getpixel((31, 31)) == (255, 255, 255)
    assert pad_to_multiple(Image.new("RGB", (32, 16)), 16).size == (32, 16)


def test_prepare_edit_pair_applies_identical_geometry() -> None:
    """Give source and target the same size and report the unpadded content size."""
    current = Image.new("RGB", (1920, 1080), "black")
    target = Image.new("RGB", (1920, 1080), "red")
    prepared_current, prepared_target, content_size = prepare_edit_pair(current, target, 1344, 16)
    assert content_size == (1344, 756)
    assert prepared_current.size == prepared_target.size == (1344, 768)
    assert prepared_target.getpixel((0, 0)) == (255, 0, 0)


def test_prepare_edit_pair_rejects_different_sizes() -> None:
    """Refuse pairs whose resizing would change GUI coordinates differently."""
    with pytest.raises(ValueError, match="differ in size"):
        prepare_edit_pair(Image.new("RGB", (64, 32)), Image.new("RGB", (64, 48)), None, 16)


def screenshot_pair() -> tuple[Image.Image, Image.Image]:
    """Build a current screenshot and a next screenshot with one changed region.

    Returns:
        Current and expected next screenshots.
    """
    current = np.full((32, 32, 3), 200, dtype=np.uint8)
    expected = current.copy()
    expected[:8, :8] = 0
    return Image.fromarray(current), Image.fromarray(expected)


def test_change_mask_marks_only_changed_pixels() -> None:
    """Separate the changed region from unchanged pixels."""
    current, expected = screenshot_pair()
    mask = change_mask(
        np.asarray(current, dtype=np.float64) / 255,
        np.asarray(expected, dtype=np.float64) / 255,
        0.01,
    )
    assert mask.sum() == 64
    assert mask[:8, :8].all()


def test_realization_metrics_compare_generation_and_unchanged_baseline() -> None:
    """Score a perfect generation and the unchanged-input baseline on both regions."""
    current, expected = screenshot_pair()
    metrics = realization_metrics(expected, expected, current, 0.01)
    assert metrics["changed_fraction"] == pytest.approx(64 / 1024)
    assert metrics["generated"]["mae"] == 0
    assert math.isinf(metrics["generated"]["psnr"])
    assert metrics["generated"]["ssim"] == pytest.approx(1.0)
    baseline = metrics["unchanged_input"]
    assert baseline["unchanged_mae"] == 0
    assert baseline["changed_mae"] == pytest.approx(200 / 255)
    assert baseline["psnr"] < 100


def test_realization_metrics_handle_no_change_transitions() -> None:
    """Report no changed-region error when the next screenshot equals the current one."""
    current, _ = screenshot_pair()
    metrics = realization_metrics(current, current, current, 0.01)
    assert metrics["changed_fraction"] == 0
    assert metrics["generated"]["changed_mae"] is None
    assert metrics["generated"]["unchanged_mae"] == 0


def test_aggregate_metrics_skips_missing_and_counts_infinite_values() -> None:
    """Average finite values per dotted metric name and count infinite PSNR separately."""
    summary = aggregate_metrics(
        [
            {"changed_fraction": 0.5, "generated": {"psnr": math.inf, "changed_mae": None}},
            {"changed_fraction": 0.1, "generated": {"psnr": 20.0, "changed_mae": 0.2}},
        ]
    )
    assert summary["samples"] == 2
    assert summary["changed_fraction"] == pytest.approx(0.3)
    assert summary["generated.psnr"] == 20.0
    assert summary["generated.psnr.infinite"] == 1
    assert summary["generated.changed_mae"] == pytest.approx(0.2)


def test_aggregate_metrics_keeps_metrics_missing_for_every_sample() -> None:
    """Report a metric that is null for every sample as None instead of dropping it."""
    summary = aggregate_metrics(
        [
            {"generated": {"changed_mae": None, "mae": 0.1}},
            {"generated": {"changed_mae": None, "mae": 0.3}},
        ]
    )
    assert summary["generated.changed_mae"] is None
    assert summary["generated.mae"] == pytest.approx(0.2)
