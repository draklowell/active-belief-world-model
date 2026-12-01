import json
import random
from pathlib import Path

import polars as pl
import pytest

from training.config import FlowMatchingSettings, TextualTrainingConfig, load_toml
from training.flow_matching import sample_noise_level, shift_noise_level
from training.latent_cache import cache_entry_path, fingerprint_values, transition_cache_key
from training.runs import (
    REPOSITORY_ROOT,
    RUN_METADATA_FILE,
    append_metrics,
    check_resume_compatibility,
    check_run_directory,
    collect_environment,
    describe_run,
    fingerprint_frame,
    latest_checkpoint,
    prepare_run_directory,
    record_run_metadata,
)


def run_metadata(train_fingerprint: str = "train-a") -> dict:
    """Build run metadata with the fields checked on resumption.

    Args:
        train_fingerprint: Fingerprint of the selected training samples.

    Returns:
        Metadata of a textual run.
    """
    return {
        "stage": "textual",
        "base_model": {"model_id": "Qwen/Qwen3-VL-2B-Instruct", "revision": "abc"},
        "lora": {"rank": 16},
        "dataset": {"train": {"fingerprint": train_fingerprint}},
        "prompt_templates": {"cuwm-qwen3vl/textual_state_transition.j2": "digest"},
        "config": {"output": {"save_steps": 100}},
    }


def test_new_runs_never_reuse_nonempty_directories(tmp_path: Path) -> None:
    """Create a run directory once and require explicit resumption afterwards."""
    run_dir = prepare_run_directory(tmp_path, "run", should_resume=False)
    assert (run_dir / "checkpoints").is_dir()
    with pytest.raises(FileExistsError, match="--resume"):
        prepare_run_directory(tmp_path, "run", should_resume=False)
    with pytest.raises(FileNotFoundError):
        prepare_run_directory(tmp_path, "run", should_resume=True)
    record_run_metadata(run_dir, run_metadata(), None)
    assert prepare_run_directory(tmp_path, "run", should_resume=True) == run_dir


def test_run_directory_checks_have_no_side_effects(tmp_path: Path) -> None:
    """Check a run on every process before the main process creates anything."""
    assert check_run_directory(tmp_path, "run", should_resume=False) == tmp_path / "run"
    assert not (tmp_path / "run").exists()
    with pytest.raises(FileNotFoundError):
        check_run_directory(tmp_path, "run", should_resume=True)
    check_resume_compatibility(tmp_path / "run", run_metadata())
    run_dir = prepare_run_directory(tmp_path, "run", should_resume=False)
    record_run_metadata(run_dir, run_metadata(), None)
    check_resume_compatibility(run_dir, run_metadata())
    with pytest.raises(ValueError, match="base_model"):
        check_resume_compatibility(
            run_dir, run_metadata() | {"base_model": {"model_id": "other", "revision": "abc"}}
        )


def test_resumption_requires_unchanged_data_and_model(tmp_path: Path) -> None:
    """Append compatible resumptions and reject changed training data."""
    run_dir = prepare_run_directory(tmp_path, "run", should_resume=False)
    record_run_metadata(run_dir, run_metadata(), None)
    changed_cadence = run_metadata() | {"config": {"output": {"save_steps": 50}}}
    record_run_metadata(run_dir, changed_cadence, run_dir / "checkpoints" / "checkpoint-10")
    recorded = json.loads((run_dir / RUN_METADATA_FILE).read_text())
    assert recorded["resumes"][0]["checkpoint"].endswith("checkpoint-10")
    assert recorded["config"] == {"output": {"save_steps": 100}}
    with pytest.raises(ValueError, match="dataset"):
        record_run_metadata(run_dir, run_metadata("train-b"), None)


def test_latest_checkpoint_uses_the_numeric_step_of_complete_checkpoints(tmp_path: Path) -> None:
    """Select the highest complete step and skip checkpoints interrupted while saving."""
    assert latest_checkpoint(tmp_path / "missing", "state.json") is None
    for name in ["checkpoint-9", "checkpoint-100", "checkpoint-20", "checkpoint-x", "notes"]:
        (tmp_path / name).mkdir()
        (tmp_path / name / "state.json").write_text("{}")
    (tmp_path / "checkpoint-300").mkdir()
    assert latest_checkpoint(tmp_path, "state.json") == tmp_path / "checkpoint-100"


def test_fingerprint_frame_detects_content_and_order_changes() -> None:
    """Change the fingerprint when any value or the row order changes."""
    frame = pl.DataFrame({"sample_id": ["a", "b"], "text_description": ["x", "y"]})
    assert fingerprint_frame(frame) == fingerprint_frame(frame.clone())
    assert fingerprint_frame(frame) != fingerprint_frame(frame.reverse())
    assert fingerprint_frame(frame) != fingerprint_frame(
        frame.with_columns(pl.lit("z").alias("text_description"))
    )


def test_append_metrics_writes_timestamped_lines(tmp_path: Path) -> None:
    """Append one JSON object per metric record."""
    path = tmp_path / "metrics.jsonl"
    append_metrics(path, {"step": 1, "loss": 0.5})
    append_metrics(path, {"step": 2, "loss": 0.4})
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert [line["step"] for line in lines] == [1, 2]
    assert all("time" in line for line in lines)


def test_collect_environment_lists_tracked_packages() -> None:
    """Record versions of installed packages and None for absent ones."""
    environment = collect_environment()
    assert environment["packages"]["polars"] == pl.__version__
    assert "torch" in environment["packages"]
    assert "commit" in environment["git"]


def test_cache_keys_change_with_every_determining_input() -> None:
    """Invalidate cached encodings when the model, label, or screenshots change."""
    record = {"current_sha256": "c" * 64, "next_sha256": "n" * 64}
    key = transition_cache_key("encoder", record, "instruction")
    assert key == transition_cache_key("encoder", dict(record), "instruction")
    assert key != transition_cache_key("other-encoder", record, "instruction")
    assert key != transition_cache_key("encoder", record, "new label")
    assert key != transition_cache_key("encoder", record | {"next_sha256": "m" * 64}, "instruction")
    assert cache_entry_path(Path("cache"), key) == Path("cache") / key[:2] / f"{key}.safetensors"
    assert fingerprint_values({"a": 1, "b": 2}) == fingerprint_values({"b": 2, "a": 1})


def test_noise_levels_follow_the_static_shift() -> None:
    """Map base levels with the Mage-Flow shift and sample reproducibly in the unit interval."""
    assert shift_noise_level(0.5, 6.0) == pytest.approx(6 / 7)
    assert shift_noise_level(1.0, 6.0) == pytest.approx(1.0)
    assert shift_noise_level(0.3, 1.0) == pytest.approx(0.3)
    for sampling in ("uniform", "logit_normal"):
        settings = FlowMatchingSettings(timestep_sampling=sampling)
        random.seed(2026)
        first = [sample_noise_level(settings) for _ in range(100)]
        random.seed(2026)
        assert first == [sample_noise_level(settings) for _ in range(100)]
        assert all(0.0 <= sigma < 1.0 for sigma in first)


def test_describe_run_records_model_data_and_prompt_identity(tmp_path: Path) -> None:
    """Describe a run by its base model, adapter, selections, prompt, and dataset version."""
    (tmp_path / "dataset.json").write_text(
        json.dumps({"manifest_fingerprint": "manifest", "splits_fingerprint": "splits"})
    )
    settings = load_toml(REPOSITORY_ROOT / "config" / "training" / "textual.toml")
    settings["data"]["dataset_dir"] = str(tmp_path)
    config = TextualTrainingConfig.model_validate(settings)
    samples = pl.DataFrame({"sample_id": ["a"], "text_description": ["x"]})
    template = "cuwm-qwen3vl/textual_state_transition.j2"
    metadata = describe_run("textual", config, {"train": (samples, {"selected": 1})}, template)
    assert metadata["base_model"] == {
        "model_id": "Qwen/Qwen3-VL-2B-Instruct",
        "revision": config.model.revision,
    }
    assert metadata["lora"]["rank"] == config.lora.rank
    assert metadata["dataset"]["manifest_fingerprint"] == "manifest"
    assert metadata["dataset"]["train"] == {
        "fingerprint": fingerprint_frame(samples),
        "counts": {"selected": 1},
    }
    assert set(metadata["prompt_templates"]) == {template}
    json.dumps(metadata)
