import json
import sys
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock

import polars as pl
import pytest
from PIL import Image

from agents.qwen3vl_cuwm import PROMPT_SET
from scripts import export_cuwm_dataset
from world_models.cuwm import CUWM

CLICK = '{"name": "left_click", "arguments": {"coordinate": [407, 530]}}'
LABEL = "This is GIMP. The user clicks.\n\nIn the Next UI Screenshot, the menu will open."


@pytest.mark.parametrize(
    ("label", "cleaned"),
    [
        (LABEL, "This is GIMP. The user clicks. The menu will open."),
        ('In the resulting state, "A" will close.', '"A" will close.'),
        ("The Next UI Screenshot will show it.", "The UI will show it."),
        ("It will stay unchanged in the Next UI Screenshot.", "It will stay unchanged."),
        ("The icons of the first screenshot will go.", "The icons of the current UI will go."),
        ("The list open in the first image closes.", "The list open in the current UI closes."),
        (
            "Wait. Based on the transition from the first to the second screenshot, it will open.",
            "Wait. It will open.",
        ),
        (
            'The "Screenshot" menu of the current screenshot will open.',
            'The "Screenshot" menu of the current screenshot will open.',
        ),
    ],
)
def test_clean_label(label: str, cleaned: str) -> None:
    """Check the rewrites and that screenshots shown in the UI keep their name."""
    assert export_cuwm_dataset.clean_label(label) == cleaned


def build_transition(task_id: str, index: int, split: str) -> dict:
    """Build a transition row whose screenshots are named after its task and steps."""
    return {
        "task_id": task_id,
        "index": index,
        "split": split,
        "domain": "Gimp",
        "image": f"{task_id}{index}.png",
        "next_image": f"{task_id}{index + 1}.png",
        "tool_call": CLICK,
        "gui_description": "Click the menu.",
    }


def build_label(task_id: str, index: int, label: str = LABEL) -> dict:
    """Build a label record in the format of label_cuwm_transitions.py."""
    teacher = {"checkpoint": "org/teacher", "template": "template.j2"}
    return {"task_id": task_id, "index": index, "label": label, "teacher": teacher}


def write_labels(workspace: Path, labels: list[dict]) -> None:
    """Write the label file of the workspace."""
    lines = "".join(json.dumps(label) + "\n" for label in labels)
    (workspace / "labels.jsonl").write_text(lines)


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    """Create four transitions, of which one is excluded and one has no label."""
    transitions = [
        build_transition("b", 0, "train"),
        build_transition("a", 1, "train"),
        build_transition("c", 0, "test"),
        build_transition("d", 0, "train"),
    ]
    pl.DataFrame(transitions).write_parquet(tmp_path / "sample.parquet")
    (tmp_path / "images").mkdir()
    for transition in transitions:
        Image.new("RGB", (1920, 1080)).save(tmp_path / "images" / transition["image"])
        following = Image.new("RGB", (1920, 1080))
        following.paste((255, 255, 255), (0, 0, 1920, 540))
        following.save(tmp_path / "images" / transition["next_image"])
    write_labels(tmp_path, [build_label("b", 0), build_label("c", 0), build_label("d", 0)])
    (tmp_path / "config.toml").write_text(
        f'labels = "{tmp_path}/labels.jsonl"\n'
        f'transitions = "{tmp_path}/sample.parquet"\n'
        f'images_dir = "{tmp_path}/images"\n'
        f'output_dir = "{tmp_path}/out"\n'
        "image_max_pixels = 1048576\n"
        'excluded = ["d/0"]\n'
    )
    return tmp_path


def run_main(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run the export with the configuration of the workspace."""
    arguments = ["export_cuwm_dataset.py", "--config", str(workspace / "config.toml")]
    monkeypatch.setattr(sys, "argv", arguments)
    export_cuwm_dataset.main()


def read_records(path: Path) -> list[dict]:
    """Read the records of an exported file."""
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_main_exports_records_that_match_inference(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check records, prompts, screenshot sizes and the summary of an export."""
    run_main(workspace, monkeypatch)
    out = workspace / "out"

    (text,) = read_records(out / "text/train.jsonl")
    (image,) = read_records(out / "image/train.jsonl")
    assert [record["id"] for record in read_records(out / "text/test.jsonl")] == ["c/0"]
    assert text["id"] == image["id"] == "b/0"
    assert text["response"] == "This is GIMP. The user clicks. The menu will open."
    assert text["changed_fraction"] == pytest.approx(500 / 1080)

    text_model, image_model = Mock(), Mock()
    text_model.generate.return_value = text["response"]
    cuwm = CUWM(text_model, image_model, PROMPT_SET)
    screenshot = (out / text["image"]).read_bytes()
    cuwm.predict(screenshot, CLICK, gui_description="Click the menu.")
    assert text_model.generate.call_args.args == (screenshot, text["prompt"])
    assert image_model.generate.call_args.args == (screenshot, image["prompt"])

    assert Image.open(BytesIO(screenshot)).size == (1920, 1088)
    assert Image.open(out / image["source_image"]).size == (1360, 768)
    assert Image.open(out / image["target_image"]).size == (1360, 768)
    info = json.loads((out / "export_info.json").read_text())
    assert info["dropped"] == {"unlabelled": ["a/1"], "excluded": ["d/0"]}
    assert info["rows"] == [{"split": "test", "rows": 1}, {"split": "train", "rows": 1}]
    assert info["rewritten_labels"] == 2


def test_main_keeps_screenshots_and_replaces_records_on_rerun(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check that new labels reuse resized screenshots and leave no record of old labels."""
    run_main(workspace, monkeypatch)
    image = workspace / "out/text_images/b0.png"
    modified = image.stat().st_mtime_ns
    write_labels(workspace, [build_label("b", 0, "New label.")])
    run_main(workspace, monkeypatch)
    (text,) = read_records(workspace / "out/text/train.jsonl")
    assert text["response"] == "New label."
    assert read_records(workspace / "out/text/test.jsonl") == []
    assert image.stat().st_mtime_ns == modified


@pytest.mark.parametrize(
    ("label", "message"),
    [
        (build_label("b", 0, "As the second image shows, it opens."), "second screenshot"),
        (build_label("z", 0), "not in the sample"),
    ],
)
def test_main_rejects_labels_it_cannot_export(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, label: dict, message: str
) -> None:
    """Reject labels that still name the second screenshot or have no transition."""
    write_labels(workspace, [label])
    with pytest.raises(ValueError, match=message):
        run_main(workspace, monkeypatch)
    assert not (workspace / "out").exists()


def test_main_requires_screenshots(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject an export whose screenshots are not on disk."""
    (workspace / "images/b1.png").unlink()
    with pytest.raises(FileNotFoundError):
        run_main(workspace, monkeypatch)
