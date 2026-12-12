import hashlib
import json
from pathlib import Path

import polars as pl
import pytest

from training.beliefs import attach_beliefs, condition_on_beliefs, omit_beliefs
from training.config import BeliefSettings, TextualTrainingConfig, load_textual_config, load_toml
from training.runs import REPOSITORY_ROOT
from training.transition_text import build_transition_messages
from transition_eval.evaluation import build_condition_messages
from transition_eval.steps import EvaluationItem, FrameStore
from world_models.cuwm import render_transition_prompt

CONFIG_DIR = REPOSITORY_ROOT / "config" / "training"
ACTION = '{"name": "left_click", "arguments": {"coordinate": [10, 20]}}'
GUI_DESCRIPTION = "Click the Paste button."
BELIEF = (
    'Clipboard: holds the text "Quarterly Report" copied at step 2.\n'
    "Unsaved changes: the document was edited after the last save."
)


def build_sample(sample_id: str, split: str = "train") -> dict:
    trajectory_id, step_id = sample_id.split("/")
    return {
        "sample_id": sample_id,
        "trajectory_id": trajectory_id,
        "step_id": int(step_id),
        "split": split,
        "current_screenshot": f"text_images/{trajectory_id}-{step_id}.png",
        "action": ACTION,
        "gui_description": GUI_DESCRIPTION,
        "text_description": "The text is pasted.",
        "app_name": None,
    }


def build_export_record(
    sample_id: str,
    split: str = "train",
    belief: str = BELIEF,
    is_parsed: bool = True,
    mode: str = "structured",
) -> dict:
    step_id = int(sample_id.split("/")[1])
    return {
        "sample_id": sample_id,
        "split": split,
        "mode": mode,
        "step_id": step_id,
        "position": step_id,
        "belief": belief,
        "is_parsed": is_parsed,
        "num_claims": belief.count("\n") + 1 if belief else 0,
    }


def write_export(path: Path, records: list[dict]) -> BeliefSettings:
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    return BeliefSettings(export_path=path)


def prompt_text(messages: list[dict]) -> str:
    return messages[1]["content"][-1]["text"]


def test_prompt_with_belief_equals_the_e1_structured_prompt(tmp_path: Path) -> None:
    """Render the training prompt with b_t exactly as E1's C3 request for the same item."""
    sample = build_sample("trajectory-a/3")
    screenshot = tmp_path / sample["current_screenshot"]
    screenshot.parent.mkdir(parents=True)
    screenshot.write_bytes(b"png")
    item = EvaluationItem(
        sample_id=sample["sample_id"],
        trajectory_id=sample["trajectory_id"],
        step_id=sample["step_id"],
        position=3,
        domain="libreoffice_writer",
        instruction="Paste the title.",
        current_screenshot=sample["current_screenshot"],
        action=sample["action"],
        gui_description=sample["gui_description"],
        label=sample["text_description"],
    )
    beliefs = {("trajectory-a", "structured", 3): BELIEF}
    e1_messages, _, _ = build_condition_messages(
        "structured", item, {}, FrameStore(tmp_path), beliefs, 4
    )
    samples = attach_beliefs(
        pl.DataFrame([sample]), pl.DataFrame([build_export_record(sample["sample_id"])])
    )
    training_messages = build_transition_messages(samples.row(0, named=True), "cuwm-qwen3vl")
    assert prompt_text(training_messages) == prompt_text(e1_messages)
    assert f"Belief About Environment State:\n{BELIEF}\n" in prompt_text(training_messages)


@pytest.mark.parametrize("belief", [None, ""])
def test_prompt_without_belief_equals_the_t1_prompt(belief: str | None) -> None:
    """Render an omitted or empty b_t as the prompt of the model trained without beliefs."""
    sample = build_sample("trajectory-a/0")
    t1_prompt = prompt_text(build_transition_messages(sample, "cuwm-qwen3vl"))
    prompt = prompt_text(build_transition_messages(sample | {"belief": belief}, "cuwm-qwen3vl"))
    assert prompt == t1_prompt
    assert prompt == render_transition_prompt(
        "cuwm-qwen3vl", ACTION, gui_description=GUI_DESCRIPTION
    )
    assert "Belief" not in prompt


def test_belief_dropout_is_deterministic_and_close_to_the_probability() -> None:
    """Choose omitted samples from their identifiers alone, about half of them."""
    samples = pl.DataFrame(
        [build_sample(f"trajectory-{index // 10}/{index % 10}") for index in range(2698)]
    ).with_columns(pl.lit(BELIEF).alias("belief"))
    omitted = omit_beliefs(samples, 0.5, 2026)
    repeated = omit_beliefs(samples.reverse(), 0.5, 2026).reverse()
    subset = omit_beliefs(samples.head(100), 0.5, 2026)
    fraction = omitted["is_belief_omitted"].mean()
    assert isinstance(fraction, float) and 0.47 < fraction < 0.53
    assert omitted["is_belief_omitted"].equals(repeated["is_belief_omitted"])
    assert subset["is_belief_omitted"].equals(omitted["is_belief_omitted"].head(100))
    assert omitted.filter(pl.col("is_belief_omitted"))["belief"].is_null().all()
    assert (omitted.filter(~pl.col("is_belief_omitted"))["belief"] == BELIEF).all()
    reseeded = omit_beliefs(samples, 0.5, 2027)
    assert not reseeded["is_belief_omitted"].equals(omitted["is_belief_omitted"])
    assert not omit_beliefs(samples, 0.0, 2026)["is_belief_omitted"].any()
    assert omit_beliefs(samples, 1.0, 2026)["is_belief_omitted"].all()


def test_missing_beliefs_fail_and_name_the_samples(tmp_path: Path) -> None:
    """Refuse to train a selected sample without its belief record of the configured mode."""
    settings = write_export(
        tmp_path / "belief_export.jsonl",
        [
            build_export_record("trajectory-a/0"),
            build_export_record("trajectory-a/1", mode="evu"),
        ],
    )
    train = pl.DataFrame([build_sample(f"trajectory-a/{step}") for step in range(3)])
    validation = pl.DataFrame([build_sample("trajectory-b/0", "validation")])
    with pytest.raises(ValueError, match="2 selected samples: trajectory-a/1, trajectory-a/2"):
        condition_on_beliefs(settings, train, validation, 2026)
    with pytest.raises(ValueError, match="1 selected samples: trajectory-b/0"):
        condition_on_beliefs(settings, train.head(1), validation, 2026)


def test_beliefs_of_another_split_or_duplicated_samples_fail(tmp_path: Path) -> None:
    """Reject beliefs replayed for another split and several records of one sample."""
    train = pl.DataFrame([build_sample("trajectory-a/0")])
    validation = pl.DataFrame([build_sample("trajectory-b/0", "validation")])
    mismatched = write_export(
        tmp_path / "mismatched.jsonl",
        [build_export_record("trajectory-a/0"), build_export_record("trajectory-b/0")],
    )
    with pytest.raises(ValueError, match="another split: trajectory-b/0"):
        condition_on_beliefs(mismatched, train, validation, 2026)
    duplicated = write_export(
        tmp_path / "duplicated.jsonl",
        [build_export_record("trajectory-a/0"), build_export_record("trajectory-a/0")],
    )
    with pytest.raises(ValueError, match="several structured records for samples: trajectory-a/0"):
        condition_on_beliefs(duplicated, train, validation, 2026)


def test_belief_metadata_records_the_export_and_belief_states(tmp_path: Path) -> None:
    """Record the export digest, mode, dropout, omitted fraction, and empty and unparsed counts."""
    train_ids = [f"trajectory-{index}/{step}" for index in range(20) for step in range(5)]
    records = [
        build_export_record(
            sample_id,
            belief="" if sample_id.endswith("/0") else BELIEF,
            is_parsed=not sample_id.endswith("/4"),
        )
        for sample_id in train_ids
    ] + [
        build_export_record("trajectory-v/0", "validation", belief=""),
        build_export_record("trajectory-v/1", "validation", is_parsed=False),
        build_export_record("trajectory-v/2", "validation"),
        build_export_record("trajectory-t/0", "test"),
    ]
    settings = write_export(tmp_path / "belief_export.jsonl", records)
    train = pl.DataFrame([build_sample(sample_id) for sample_id in train_ids])
    validation = pl.DataFrame(
        [build_sample(f"trajectory-v/{step}", "validation") for step in range(3)]
    )
    conditioned_train, conditioned_validation, metadata = condition_on_beliefs(
        settings, train, validation, 2026
    )
    omitted = conditioned_train.filter(pl.col("is_belief_omitted")).height
    assert metadata == {
        "export_path": str(settings.export_path),
        "export_sha256": hashlib.sha256(settings.export_path.read_bytes()).hexdigest(),
        "mode": "structured",
        "dropout": 0.5,
        "train": {
            "samples": 100,
            "empty_beliefs": 20,
            "unparsed_beliefs": 20,
            "omitted_beliefs": omitted,
            "omitted_fraction": omitted / 100,
        },
        "validation": {"samples": 3, "empty_beliefs": 1, "unparsed_beliefs": 1},
    }
    assert 0 < omitted < 100
    assert conditioned_train["sample_id"].equals(train["sample_id"])
    assert conditioned_validation["belief"].to_list() == ["", BELIEF, BELIEF]
    assert "is_belief_omitted" not in conditioned_validation.columns


def test_configuration_without_belief_table_keeps_the_t1_behavior() -> None:
    """Load the T1 template without beliefs and the T2 template as its belief-conditioned copy."""
    t1 = load_textual_config(CONFIG_DIR / "textual.toml")
    t2 = load_textual_config(CONFIG_DIR / "textual_belief.toml")
    assert t1.belief is None
    assert t2.belief == BeliefSettings(
        export_path=Path("/content/drive/MyDrive/cuwm/beliefs/belief_export.jsonl"),
        mode="structured",
        dropout=0.5,
    )
    assert t2.model == t1.model.model_copy(update={"max_sequence_length": 8192})
    assert t2.lora == t1.lora
    assert t2.data == t1.data
    assert t2.evaluation == t1.evaluation
    assert t2.optimization == t1.optimization.model_copy(update={"epochs": 2})
    assert t2.runtime == t1.runtime.model_copy(update={"max_runtime_seconds": 12000})
    assert t2.output.run_name == "textual-cuwm-belief-r16"
    assert t2.output.persistent_dir == Path("/content/drive/MyDrive/cuwm/runs")
    assert t2.output.checkpoint_interval_seconds == 900


def test_belief_conditioning_requires_a_prompt_with_a_belief_input() -> None:
    """Reject beliefs for the paper prompt set, whose transition template has no belief."""
    settings = load_toml(CONFIG_DIR / "textual_belief.toml")
    settings["model"]["prompt_set"] = "cuwm"
    with pytest.raises(ValueError, match="no belief input"):
        TextualTrainingConfig.model_validate(settings)
    settings = load_toml(CONFIG_DIR / "textual_belief.toml")
    settings["belief"]["dropout"] = 1.5
    with pytest.raises(ValueError, match="less than or equal to 1"):
        TextualTrainingConfig.model_validate(settings)
