import json
from pathlib import Path

import pytest
from PIL import Image

from training.config import DataPreparationConfig
from training.preparation import prepare_transition_dataset
from training.sources import load_source_transitions
from world_models.cuwm import render_image_edit_prompt, render_transition_prompt


def export_config(tmp_path: Path) -> dict:
    """Create a two-row export with one complete AgentNet transition and one compound action."""
    export_root = tmp_path / "export"
    image_dir = export_root / "image"
    text_dir = export_root / "text"
    image_dir.mkdir(parents=True)
    text_dir.mkdir()
    trajectory = {
        "task_id": "task-a",
        "traj": [
            {
                "index": 0,
                "image": "a.png",
                "value": {"code": "pyautogui.click(x=0.5, y=0.25)", "action": "Open the menu"},
            },
            {
                "index": 1,
                "image": "b.png",
                "value": {
                    "code": "pyautogui.click(0.5, 0.5)\npyautogui.press('enter')",
                    "action": "Click and confirm",
                },
            },
            {"index": 2, "image": "c.png", "value": {"code": "", "action": ""}},
        ],
    }
    trajectories = tmp_path / "agentnet.jsonl"
    trajectories.write_text(json.dumps(trajectory) + "\n")
    for split in ("train", "validation", "test"):
        rows = [
            {
                "id": f"task-a/{step}",
                "domain": "MultiApp",
                "source_image": f"edit_images/{before}.png",
                "target_image": f"edit_images/{after}.png",
                "prompt": render_image_edit_prompt("cuwm-qwen3vl", "The menu opens."),
            }
            for step, before, after in ((0, "a", "b"), (1, "b", "c"))
            if split == "test"
        ]
        (image_dir / f"{split}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        text_rows = [
            {
                "id": row["id"],
                "domain": row["domain"],
                "image": row["source_image"].replace("edit_images/", "text_images/"),
                "prompt": render_transition_prompt(
                    "cuwm-qwen3vl",
                    json.dumps({"name": "left_click", "arguments": {"coordinate": [500, 250]}}),
                    gui_description=("Open the menu" if index == 0 else "Click and confirm"),
                ),
                "response": "The menu opens.",
            }
            for index, row in enumerate(rows)
        ]
        (text_dir / f"{split}.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in text_rows)
        )
    return {
        "image_root": export_root,
        "output_dir": tmp_path / "prepared",
        "source": {
            "format": "cuwm_export",
            "export_root": export_root,
            "trajectories": trajectories,
            "image_variant": "text",
            "source_name": "AgentNet@pinned",
            "label_source": "CUWM export@pinned",
        },
    }


def test_export_preserves_split_and_uses_verified_agentnet_context(tmp_path: Path) -> None:
    """Recover original supervision while declining to approximate compound actions."""
    settings = DataPreparationConfig.model_validate(export_config(tmp_path))
    transitions, _ = load_source_transitions(settings.source)
    first, second = transitions.sort("step_id").to_dicts()
    assert first["sample_id"] == "task-a/0"
    assert first["split"] == "test"
    assert first["current_screenshot"] == "text_images/a.png"
    assert first["next_screenshot"] == "text_images/b.png"
    assert first["gui_description"] == "Open the menu"
    assert json.loads(first["action"]) == {
        "name": "left_click",
        "arguments": {"coordinate": [500, 250]},
    }
    assert first["text_description"] == "The menu opens."
    assert first["app_name"] is None and first["label_quality"] is None
    assert first["label_source"] == "CUWM export@pinned"
    assert second["next_screenshot"] == "edit_images/c.png"
    assert second["action"] is None


def test_export_rejects_screenshot_identity_mismatch(tmp_path: Path) -> None:
    """Reject rows whose claimed target does not equal the next AgentNet frame."""
    settings = export_config(tmp_path)
    path = tmp_path / "export/image/test.jsonl"
    path.write_text(path.read_text().replace("edit_images/c.png", "edit_images/wrong.png"))
    with pytest.raises(ValueError, match="screenshot identity"):
        load_source_transitions(DataPreparationConfig.model_validate(settings).source)


def test_export_rejects_unrecognized_image_prompt(tmp_path: Path) -> None:
    """Reject visual prompts that cannot be separated into known instructions and label."""
    settings = export_config(tmp_path)
    path = tmp_path / "export/image/test.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0]["prompt"] = "The menu opens. Preserve nothing."
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="Text and image labels disagree"):
        load_source_transitions(DataPreparationConfig.model_validate(settings).source)


def test_export_rejects_missing_text_label(tmp_path: Path) -> None:
    """Require each visual transition to have its original textual label in the same split."""
    settings = export_config(tmp_path)
    path = tmp_path / "export/text/test.jsonl"
    path.write_text(path.read_text().splitlines()[0] + "\n")
    with pytest.raises(ValueError, match="Text and image sample IDs differ"):
        load_source_transitions(DataPreparationConfig.model_validate(settings).source)


def test_export_rejects_trajectory_leakage(tmp_path: Path) -> None:
    """Reject trajectories that appear in both training and test."""
    settings = export_config(tmp_path)
    for kind in ("image", "text"):
        source_dir = tmp_path / "export" / kind
        first, second = (source_dir / "test.jsonl").read_text().splitlines()
        (source_dir / "test.jsonl").write_text(first + "\n")
        (source_dir / "train.jsonl").write_text(second + "\n")
    with pytest.raises(ValueError, match="multiple splits"):
        prepare_transition_dataset(DataPreparationConfig.model_validate(settings))


def test_export_preserves_held_out_trajectory_in_prepared_manifest(tmp_path: Path) -> None:
    """Keep the source holdout even when the default hash would assign it to training."""
    settings = export_config(tmp_path)
    for name in ("text_images/a.png", "text_images/b.png", "edit_images/c.png"):
        path = tmp_path / "export" / name
        path.parent.mkdir(exist_ok=True)
        Image.new("RGB", (16, 16)).save(path)
    report = prepare_transition_dataset(DataPreparationConfig.model_validate(settings))
    assert report["split_counts"] == {"test": {"trajectories": 1, "transitions": 1}}
