import json
from pathlib import Path

import polars as pl
import pytest
from PIL import Image

import training.visual as visual
from scripts import compare_visual_conditions
from training.config import VisualTrainingConfig, load_visual_config
from training.splits import order_deterministically

ROOT = Path(__file__).resolve().parents[1]


class FakeResult:
    """Pipeline output holding the generated images."""

    def __init__(self, image: Image.Image) -> None:
        self.images = [image]


class FakePipeline:
    """FLUX.2-klein stand-in that returns the source image and records adapter loads."""

    def __init__(self, failing_call: int | None = None) -> None:
        self.config = {"is_distilled": True}
        self.loaded_adapters: list[str] = []
        self.calls = 0
        self.failing_call = failing_call

    def load_lora_weights(self, path: str, **options: object) -> None:
        """Record the adapter directory."""
        self.loaded_adapters.append(path)

    def enable_model_cpu_offload(self) -> None:
        """Keep the pipeline where it is."""

    def to(self, device: str) -> "FakePipeline":
        """Keep the pipeline where it is."""
        return self

    def __call__(self, **inputs: object) -> FakeResult:
        self.calls += 1
        if self.calls == self.failing_call:
            raise RuntimeError("Simulated interruption.")
        image = inputs["image"]
        if not isinstance(image, Image.Image):
            raise TypeError("Expected a source image.")
        return FakeResult(image.copy())


def write_transitions(image_root: Path, sizes: list[tuple[int, int]]) -> pl.DataFrame:
    """Write solid-color screenshot pairs and return their selected manifest rows."""
    image_root.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, size in enumerate(sizes):
        Image.new("RGB", size, "white").save(image_root / f"{index}-current.png")
        Image.new("RGB", size, "black").save(image_root / f"{index}-next.png")
        rows.append(
            {
                "sample_id": f"trajectory-{index % 2}/{index}",
                "trajectory_id": f"trajectory-{index % 2}",
                "current_screenshot": f"{index}-current.png",
                "next_screenshot": f"{index}-next.png",
                "text_description": "A dialog opens.",
            }
        )
    return pl.DataFrame(rows)


@pytest.fixture
def visual_setup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[VisualTrainingConfig, list[str], list[FakePipeline]]:
    """Patch CUDA, the split selection, and FLUX.2 loading around three small transitions."""
    config = load_visual_config(ROOT / "config/training/visual.toml")
    config = config.model_copy(
        update={"data": config.data.model_copy(update={"image_root": tmp_path / "images"})}
    )
    samples = write_transitions(tmp_path / "images", [(40, 24)] * 3)
    requested_splits: list[str] = []
    pipelines: list[FakePipeline] = []

    def select_split(settings: VisualTrainingConfig, split: str) -> tuple[pl.DataFrame, dict]:
        requested_splits.append(split)
        return samples, {"selected": samples.height}

    def load_pipeline(*arguments: object, **options: object) -> FakePipeline:
        return pipelines.pop(0)

    monkeypatch.setattr(visual, "require_cuda", lambda precision: {})
    monkeypatch.setattr(visual, "select_visual_split", select_split)
    monkeypatch.setattr(visual.Flux2KleinPipeline, "from_pretrained", load_pipeline)
    return config, requested_splits, pipelines


def test_base_evaluation_renders_without_an_adapter(
    tmp_path: Path, visual_setup: tuple[VisualTrainingConfig, list[str], list[FakePipeline]]
) -> None:
    """Render the base condition without loading LoRA weights and record trajectories."""
    config, _, pipelines = visual_setup
    pipeline = FakePipeline()
    pipelines.append(pipeline)
    summary = visual.evaluate_visual_model(config, None, tmp_path / "base", limit=2)
    records = [json.loads(line) for line in (tmp_path / "base/samples.jsonl").open()]
    assert pipeline.loaded_adapters == []
    assert summary["condition"] == "base"
    assert summary["adapter"] is None
    assert summary["item_count"] == 2
    assert [record["trajectory_id"] for record in records] == [
        record["sample_id"].split("/")[0] for record in records
    ]


def test_evaluation_selects_the_requested_split_and_limit(
    tmp_path: Path, visual_setup: tuple[VisualTrainingConfig, list[str], list[FakePipeline]]
) -> None:
    """Render the first deterministically ordered items of the requested split."""
    config, requested_splits, pipelines = visual_setup
    pipeline = FakePipeline()
    pipelines.append(pipeline)
    adapter = tmp_path / "adapter"
    summary = visual.evaluate_visual_model(
        config, adapter, tmp_path / "lora", split="test", limit=2
    )
    records = [json.loads(line) for line in (tmp_path / "lora/samples.jsonl").open()]
    samples, _ = visual.select_visual_split(config, "test")
    expected = order_deterministically(samples, config.runtime.seed, 2)["sample_id"].to_list()
    assert requested_splits[0] == "test"
    assert summary["split"] == "test"
    assert summary["condition"] == "lora"
    assert pipeline.loaded_adapters == [str(adapter)]
    assert [record["sample_id"] for record in records] == expected
    assert [record["seed"] for record in records] == [2026, 2027]


def test_resumed_evaluation_skips_recorded_samples(
    tmp_path: Path, visual_setup: tuple[VisualTrainingConfig, list[str], list[FakePipeline]]
) -> None:
    """Keep records written before an interruption and render only the missing items."""
    config, _, pipelines = visual_setup
    output_dir = tmp_path / "base"
    pipelines.extend([FakePipeline(failing_call=3), FakePipeline()])
    with pytest.raises(RuntimeError, match="Simulated interruption"):
        visual.evaluate_visual_model(config, None, output_dir, limit=3)
    results = output_dir / "samples.jsonl"
    first_ids = [json.loads(line)["sample_id"] for line in results.open()]
    with results.open("a") as results_file:
        results_file.write('{"sample_id": "partial')
    resumed = pipelines[0]
    summary = visual.evaluate_visual_model(config, None, output_dir, limit=3, should_resume=True)
    records = [json.loads(line) for line in results.open()]
    assert len(first_ids) == 2
    assert resumed.calls == 1
    assert summary["resumed_items"] == 2
    assert summary["metrics"]["samples"] == 3
    assert [record["sample_id"] for record in records][:2] == first_ids
    assert [record["seed"] for record in records] == [2026, 2027, 2028]
    pipelines.append(FakePipeline())
    with pytest.raises(ValueError, match="other settings"):
        visual.evaluate_visual_model(config, None, output_dir, limit=2, should_resume=True)


def test_preflight_names_sources_above_the_reference_area_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fail on a 1360x800 source, whose padded area exceeds 1,048,576 pixels."""
    config = load_visual_config(ROOT / "config/training/visual.toml")
    config = config.model_copy(
        update={"data": config.data.model_copy(update={"image_root": tmp_path})}
    )
    samples = write_transitions(tmp_path, [(1920, 1080), (1360, 800)])
    monkeypatch.setattr(
        visual, "select_visual_split", lambda settings, split: (samples, {"selected": 2})
    )
    with pytest.raises(ValueError, match=r"area_limit.*trajectory-1/1"):
        visual.check_visual_split(config, "test", expected_items=2)
    passing = samples.head(1)
    monkeypatch.setattr(
        visual, "select_visual_split", lambda settings, split: (passing, {"selected": 1})
    )
    report = visual.check_visual_split(config, "test", expected_items=1)
    assert report["padded_sizes"] == {"1360x768": 1}
    assert report["trajectories"] == 1
    with pytest.raises(ValueError, match="selected 1, expected 317"):
        visual.check_visual_split(config, "test", expected_items=317)


def write_condition(
    directory: Path, condition: str, changed_mae: list[float], identity_mae: list[float]
) -> Path:
    """Write a synthetic evaluation with two items per trajectory."""
    directory.mkdir(parents=True)
    records = [
        {
            "sample_id": f"trajectory-{index // 2}/{index}",
            "trajectory_id": f"trajectory-{index // 2}",
            "seed": 2026 + index,
            "metrics": {
                "changed_fraction": 0.1,
                "generated": {
                    "mae": 0.05,
                    "psnr": 30.0,
                    "ssim": 0.9,
                    "changed_mae": value,
                    "unchanged_mae": 0.01,
                },
                "unchanged_input": {
                    "mae": 0.02,
                    "psnr": float("inf"),
                    "ssim": 0.95,
                    "changed_mae": identity,
                    "unchanged_mae": None,
                },
            },
        }
        for index, (value, identity) in enumerate(zip(changed_mae, identity_mae, strict=True))
    ]
    (directory / "samples.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records))
    (directory / "evaluation.json").write_text(
        json.dumps({"condition": condition, "adapter": None, "split": "test", "item_count": 6})
    )
    return directory / "samples.jsonl"


def test_comparison_pairs_items_and_applies_the_decision_rule(tmp_path: Path) -> None:
    """Compute paired differences, sign counts, and choose the adapter only when not worse."""
    identity = [0.3] * 6
    base = write_condition(tmp_path / "base", "base", [0.2, 0.2, 0.2, 0.2, 0.2, 0.2], identity)
    lora = write_condition(tmp_path / "lora", "lora", [0.1, 0.1, 0.3, 0.2, 0.1, 0.1], identity)
    comparison = compare_visual_conditions.compare_visual_conditions(
        {"base": base, "lora": lora}, resamples=200, seed=2026
    )
    differences = {
        (row["treatment"], row["baseline"], row["metric"]): row
        for row in comparison["paired_differences"]
    }
    adapter_effect = differences["lora", "base", "changed_mae"]
    assert comparison["pairs"] == [
        ("lora", "base"),
        ("base", "unedited_input"),
        ("lora", "unedited_input"),
    ]
    assert comparison["item_count"] == 6
    assert comparison["trajectories"] == 3
    assert adapter_effect["mean"] == pytest.approx(-0.05)
    assert (adapter_effect["negative"], adapter_effect["positive"], adapter_effect["ties"]) == (
        4,
        1,
        1,
    )
    assert adapter_effect["p_value"] == pytest.approx(0.375)
    assert adapter_effect["clusters"] == 3
    assert differences["base", "unedited_input", "psnr"]["n"] == 0
    assert comparison["decision"]["chosen"] == "lora"
    assert "| lora − base |" in compare_visual_conditions.render_tables(comparison)
    worse = write_condition(tmp_path / "worse", "lora", [0.25] * 6, identity)
    rejected = compare_visual_conditions.compare_visual_conditions(
        {"base": base, "lora": worse}, resamples=200, seed=2026
    )
    assert rejected["decision"]["chosen"] == "base"


def test_comparison_rejects_conditions_on_other_items(tmp_path: Path) -> None:
    """Refuse to pair evaluations whose unedited inputs or sample sets differ."""
    base = write_condition(tmp_path / "base", "base", [0.2] * 6, [0.3] * 6)
    shifted = write_condition(tmp_path / "shifted", "lora", [0.2] * 6, [0.3] * 5 + [0.4])
    with pytest.raises(ValueError, match=r"seed or inputs: \['trajectory-2/5'\]"):
        compare_visual_conditions.compare_visual_conditions(
            {"base": base, "lora": shifted}, resamples=10, seed=2026
        )
    shorter = write_condition(tmp_path / "shorter", "lora", [0.2] * 4, [0.3] * 4)
    with pytest.raises(ValueError, match="different sample sets"):
        compare_visual_conditions.compare_visual_conditions(
            {"base": base, "lora": shorter}, resamples=10, seed=2026
        )
