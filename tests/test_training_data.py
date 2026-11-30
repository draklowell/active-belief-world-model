import json
from pathlib import Path

import polars as pl
import pytest
from PIL import Image

from training.config import DataPreparationConfig, QualityFilter, SplitFractions
from training.manifest import (
    canonicalize_records,
    filter_label_quality,
    load_dataset_metadata,
    load_manifest,
    read_records,
    select_samples,
    summarize_validation,
    validate_transitions,
)
from training.preparation import prepare_transition_dataset
from training.sources import attach_labels, build_agentnet_transitions
from training.splits import assign_trajectory_splits, order_deterministically


def write_jsonl(path: Path, records: list[dict]) -> Path:
    """Write records as JSON Lines.

    Args:
        path: Destination file.
        records: JSON objects to write.

    Returns:
        The destination file.
    """
    path.write_text("\n".join(json.dumps(record) for record in records) + "\n", encoding="utf-8")
    return path


def make_images(directory: Path, names: list[str], size: tuple[int, int] = (64, 32)) -> None:
    """Create small distinct PNG screenshots.

    Args:
        directory: Image directory.
        names: File names to create.
        size: Width and height of every image.
    """
    directory.mkdir(parents=True, exist_ok=True)
    for index, name in enumerate(names):
        Image.new("RGB", size, (index * 40 % 256, 0, 0)).save(directory / name)


def transition(
    sample_id: str, trajectory_id: str, step_id: int, current: str, following: str
) -> dict:
    """Build a canonical source record.

    Args:
        sample_id: Sample identifier.
        trajectory_id: Trajectory identifier.
        step_id: Step position.
        current: Current screenshot name.
        following: Next screenshot name.

    Returns:
        Record with the canonical required fields and a label.
    """
    return {
        "sample_id": sample_id,
        "trajectory_id": trajectory_id,
        "step_id": step_id,
        "current_screenshot": current,
        "next_screenshot": following,
        "action": '{"name": "left_click", "arguments": {"coordinate": [1, 2]}}',
        "gui_description": "Click the button.",
        "text_description": "A dialog opens.",
    }


def test_read_records_keeps_structured_actions_verbatim(tmp_path: Path) -> None:
    """Serialize nested actions without adding keys from other records."""
    path = write_jsonl(
        tmp_path / "records.jsonl",
        [
            {"action": {"name": "left_click", "arguments": {"coordinate": [5, 7]}}},
            {"action": {"name": "type", "arguments": {"text": "hello"}}},
        ],
    )
    actions = read_records(path)["action"].to_list()
    assert actions[0] == '{"name": "left_click", "arguments": {"coordinate": [5, 7]}}'
    assert json.loads(actions[1]) == {"name": "type", "arguments": {"text": "hello"}}


def test_read_records_reports_malformed_lines(tmp_path: Path) -> None:
    """Fail with the line number of invalid JSON."""
    path = tmp_path / "records.jsonl"
    path.write_text('{"a": 1}\n{"a": \n', encoding="utf-8")
    with pytest.raises(ValueError, match=r"records\.jsonl:2"):
        read_records(path)


def test_canonicalize_records_maps_columns_and_normalizes_values() -> None:
    """Rename mapped columns, derive identifiers, and turn blank optional text into nulls."""
    records = pl.DataFrame(
        {
            "episode": ["e1", "e1"],
            "index": ["0", "x"],
            "before": ["a.png", "b.png"],
            "after": ["b.png", "c.png"],
            "action": ["click", "type"],
            "label": ["Opens a menu.", "   "],
        }
    )
    columns = {
        "trajectory_id": "episode",
        "step_id": "index",
        "current_screenshot": "before",
        "next_screenshot": "after",
        "text_description": "label",
    }
    canonical = canonicalize_records(records, columns, "unit-test")
    assert canonical["sample_id"].to_list() == ["e1:0", None]
    assert canonical["step_id"].to_list() == [0, None]
    assert canonical["text_description"].to_list() == ["Opens a menu.", None]
    assert canonical["source"].to_list() == ["unit-test", "unit-test"]
    assert canonical["gui_description"].null_count() == 2


def test_canonicalize_records_requires_core_columns() -> None:
    """Fail when a required column is absent from the source."""
    with pytest.raises(ValueError, match="next_screenshot"):
        canonicalize_records(
            pl.DataFrame(
                {
                    "trajectory_id": ["t"],
                    "step_id": [0],
                    "current_screenshot": ["a"],
                    "action": ["x"],
                }
            ),
            {},
        )


def test_validate_transitions_reports_structural_and_image_issues(tmp_path: Path) -> None:
    """Flag missing, empty, unreadable, duplicate, and misaligned records, not no-change ones."""
    images = tmp_path / "images"
    make_images(images, ["a.png", "b.png", "c.png"])
    (images / "empty.png").write_bytes(b"")
    (images / "bad.png").write_bytes(b"not an image")
    records = [
        transition("t1:0", "t1", 0, "a.png", "b.png"),
        transition("t1:1", "t1", 1, "c.png", "c.png"),
        transition("t2:0", "t2", 0, "a.png", "missing.png"),
        transition("t3:0", "t3", 0, "empty.png", "bad.png"),
        transition("t4:0", "t4", 0, "a.png", "b.png"),
        transition("t4:0", "t4", 1, "b.png", "c.png"),
    ]
    records[4] |= {"label_quality": "excellent", "label_confidence": 1.5}
    canonical = canonicalize_records(pl.DataFrame(records), {})
    validated = validate_transitions(canonical, images, should_decode_images=True, workers=2)
    issues = dict(
        zip(validated["sample_id"].to_list(), validated["issues"].to_list(), strict=False)
    )
    assert (
        "inconsistent_next_screenshot"
        in validated.filter(pl.col("step_id") == 0).filter(pl.col("trajectory_id") == "t1")[
            "issues"
        ][0]
    )
    assert validated.filter(pl.col("sample_id") == "t1:1")["issues"][0].to_list() == []
    assert issues["t2:0"] == ["next_screenshot_missing_file"]
    assert issues["t3:0"] == ["current_screenshot_empty_file", "next_screenshot_unreadable_image"]
    t4_issues = validated.filter(pl.col("trajectory_id") == "t4")["issues"].to_list()
    assert all("duplicate_sample_id" in row for row in t4_issues)
    assert {"invalid_label_quality", "invalid_label_confidence"} <= set(t4_issues[0])
    report = summarize_validation(validated)
    assert report["records"] == 6
    assert report["valid_records"] == 1
    assert report["identical_screenshot_paths"] == 1
    assert report["issues"]["duplicate_sample_id"] == 2
    assert report["labels"]["label_quality"] == {"null": 1}


def test_agentnet_pairs_each_step_with_the_following_screenshot() -> None:
    """Pair step t with step t+1 inside a trajectory and never across trajectories or gaps."""
    trajectories = pl.LazyFrame(
        {
            "task_id": ["t1", "t2"],
            "traj": [
                [
                    {"index": 1, "image": "b.png", "value": {"code": "press('a')", "action": "B"}},
                    {
                        "index": 0,
                        "image": "a.png",
                        "value": {"code": "click(x=0.1)", "action": "A"},
                    },
                    {"index": 2, "image": "c.png", "value": {"code": "terminate()", "action": "C"}},
                ],
                [
                    {"index": 0, "image": "d.png", "value": {"code": "write('x')", "action": "D"}},
                    {"index": 2, "image": "f.png", "value": {"code": "scroll(3)", "action": "F"}},
                    {"index": 3, "image": "g.png", "value": {"code": "terminate()", "action": "G"}},
                ],
            ],
        }
    )
    pairs = build_agentnet_transitions(trajectories)
    assert pairs.select(
        "trajectory_id", "step_id", "current_screenshot", "next_screenshot", "action"
    ).rows() == [
        ("t1", 0, "a.png", "b.png", "click(x=0.1)"),
        ("t1", 1, "b.png", "c.png", "press('a')"),
        ("t2", 2, "f.png", "g.png", "scroll(3)"),
    ]
    assert pairs["gui_description"].to_list() == ["A", "B", "F"]


def test_attach_labels_reports_unmatched_and_duplicate_keys() -> None:
    """Join labels by transition identity without fabricating missing labels."""
    records = [transition("t1:0", "t1", 0, "a", "b"), transition("t1:1", "t1", 1, "b", "c")]
    transitions = canonicalize_records(pl.DataFrame(records), {}).with_columns(
        pl.lit(None, pl.String).alias("text_description")
    )
    labels = pl.DataFrame(
        {
            "task": ["t1", "t9", "t9"],
            "step": [0, 0, 0],
            "description": ["Menu opens.", "orphan", "orphan"],
            "quality": ["high", None, None],
        }
    )
    columns = {
        "trajectory_id": "task",
        "step_id": "step",
        "text_description": "description",
        "label_quality": "quality",
    }
    labeled, statistics = attach_labels(transitions, labels, columns, ["trajectory_id", "step_id"])
    assert labeled["text_description"].to_list() == ["Menu opens.", None]
    assert labeled["label_quality"].to_list() == ["high", None]
    assert statistics == {"label_records": 3, "unmatched_labels": 2, "duplicate_label_keys": 2}


def test_trajectory_splits_are_deterministic_and_stable() -> None:
    """Assign whole trajectories reproducibly and keep assignments when data grows."""
    fractions = SplitFractions(train=0.8, validation=0.1, test=0.1)
    identifiers = [f"trajectory-{index}" for index in range(2000)]
    splits = assign_trajectory_splits(identifiers + identifiers[:10], fractions, seed=2026)
    assert splits.height == 2000
    assert splits.equals(assign_trajectory_splits(identifiers, fractions, seed=2026))
    grown = assign_trajectory_splits(identifiers + ["new-1", "new-2"], fractions, seed=2026)
    assert (
        grown.join(splits, on="trajectory_id")
        .filter(pl.col("split") != pl.col("split_right"))
        .is_empty()
    )
    shares = splits.group_by("split").len().with_columns(pl.col("len") / splits.height)
    assert dict(shares.iter_rows()) == pytest.approx(
        {"train": 0.8, "validation": 0.1, "test": 0.1}, abs=0.03
    )
    assert not splits.equals(assign_trajectory_splits(identifiers, fractions, seed=7))
    only_train = assign_trajectory_splits(
        identifiers, SplitFractions(train=1, validation=0, test=0), 1
    )
    assert set(only_train["split"]) == {"train"}


def test_order_deterministically_limits_reproducibly() -> None:
    """Choose the same evaluation subset for the same seed."""
    samples = pl.DataFrame({"sample_id": [f"s{index}" for index in range(50)]})
    first = order_deterministically(samples, 2026, 10)
    assert first.height == 10
    assert first.equals(order_deterministically(samples.reverse(), 2026, 10))
    assert order_deterministically(samples, 2026, None).height == 50


def quality_frame() -> pl.DataFrame:
    """Build transitions covering every label metadata combination.

    Returns:
        Frame with label quality, verification, and confidence columns.
    """
    return pl.DataFrame(
        {
            "sample_id": ["a", "b", "c", "d", "e"],
            "label_quality": ["high", "partial", "incorrect", None, "high"],
            "label_verified": [True, None, False, None, False],
            "label_confidence": [0.9, 0.5, 0.95, None, 0.7],
        }
    )


@pytest.mark.parametrize(
    ("criteria", "expected"),
    [
        (QualityFilter(), ["a", "b", "d", "e"]),
        (QualityFilter(excluded_quality=[]), ["a", "b", "c", "d", "e"]),
        (QualityFilter(allowed_quality=["high"]), ["a", "e"]),
        (QualityFilter(require_verified=True), ["a"]),
        (QualityFilter(min_confidence=0.8), ["a"]),
    ],
)
def test_filter_label_quality(criteria: QualityFilter, expected: list[str]) -> None:
    """Keep rows by explicit metadata and treat absent metadata as unconstrained by default."""
    assert filter_label_quality(quality_frame(), criteria)["sample_id"].to_list() == expected


def test_filter_label_quality_without_metadata_keeps_everything() -> None:
    """Train on all labeled samples when quality metadata is entirely absent."""
    frame = quality_frame().with_columns(
        pl.lit(None, pl.String).alias("label_quality"),
        pl.lit(None, pl.Boolean).alias("label_verified"),
        pl.lit(None, pl.Float64).alias("label_confidence"),
    )
    assert filter_label_quality(frame, QualityFilter()).height == 5


def test_select_samples_counts_each_exclusion() -> None:
    """Report why transitions of a split are excluded for a stage."""
    manifest = quality_frame().with_columns(
        pl.Series("split", ["train", "train", "train", "train", "test"]),
        pl.Series("text_description", ["x", "y", "z", None, "w"]),
        pl.Series("current_width", [10, 10, 10, 10, 10]),
        pl.Series("next_width", [10, 12, 10, 10, 10]),
        pl.Series("current_height", [5, 5, 5, 5, 5]),
        pl.Series("next_height", [5, 5, 5, 5, 5]),
    )
    selected, counts = select_samples(
        manifest, "train", QualityFilter(), ("text_description",), should_require_equal_sizes=True
    )
    assert selected["sample_id"].to_list() == ["a"]
    assert counts == {
        "split_records": 4,
        "missing_text_description": 1,
        "size_mismatch": 1,
        "label_quality_filtered": 1,
        "selected": 1,
    }


def test_prepare_transition_dataset_writes_versioned_outputs(tmp_path: Path) -> None:
    """Write a manifest, report, splits, and metadata, and refuse accidental overwrites."""
    images = tmp_path / "images"
    make_images(images, [f"{index}.png" for index in range(8)])
    records = [
        transition(
            f"t{trajectory}:{step}",
            f"t{trajectory}",
            step,
            f"{2 * trajectory + step}.png",
            f"{2 * trajectory + step + 1}.png",
        )
        for trajectory in range(3)
        for step in range(1)
    ] + [
        {
            "trajectory_id": "broken",
            "step_id": 0,
            "current_screenshot": "0.png",
            "next_screenshot": "nothing.png",
            "action": "x",
        }
    ]
    source = write_jsonl(tmp_path / "manifest.jsonl", records)
    config = DataPreparationConfig.model_validate(
        {
            "output_dir": str(tmp_path / "prepared"),
            "image_root": str(images),
            "source": {"format": "manifest", "path": str(source), "source_name": "unit-test"},
        }
    )
    metadata = prepare_transition_dataset(config)
    manifest = load_manifest(config.output_dir)
    assert manifest.height == 3
    assert manifest["split"].null_count() == 0
    assert manifest["current_sha256"].null_count() == 0
    assert metadata == load_dataset_metadata(config.output_dir)
    report = json.loads((config.output_dir / "validation_report.json").read_text())
    assert report["invalid_records"] == 1
    assert (
        pl.read_parquet(config.output_dir / "invalid_records.parquet")["trajectory_id"][0]
        == "broken"
    )
    with pytest.raises(FileExistsError):
        prepare_transition_dataset(config)
    rerun = prepare_transition_dataset(config, should_overwrite=True)
    assert rerun["manifest_fingerprint"] == metadata["manifest_fingerprint"]
    assert rerun["splits_fingerprint"] == metadata["splits_fingerprint"]
