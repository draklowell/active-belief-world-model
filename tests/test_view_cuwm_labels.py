import json
import re
import sys
from pathlib import Path

import polars as pl
import pytest

from scripts import view_cuwm_labels

CLICK = '{"name": "left_click", "arguments": {"coordinate": [999, 333]}}'
TYPE = '{"name": "type", "arguments": {"text": "10"}}'


def build_transition(task_id: str, index: int, tool_call: str = CLICK) -> dict:
    """Build a transition row with the columns shown on the page."""
    return {
        "task_id": task_id,
        "index": index,
        "domain": "Gimp",
        "action_name": json.loads(tool_call)["name"],
        "image": f"{task_id}{index}.png",
        "next_image": f"{task_id}{index + 1}.png",
        "tool_call": tool_call,
        "gui_description": "Click the menu.",
        "next_observation": "The menu is open.",
    }


def write_labels(path: Path, labels: dict[tuple[str, int], str], has_hint: bool) -> None:
    """Write a label file in the format of label_cuwm_transitions.py."""
    records = [
        {
            "task_id": task_id,
            "index": index,
            "label": label,
            "has_next_observation_hint": has_hint,
            "teacher": {"checkpoint": "org/teacher", "gpu": "G4"},
        }
        for (task_id, index), label in labels.items()
    ]
    path.write_text("".join(json.dumps(record) + "\n" for record in records))


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    """Create transitions, screenshots and two label files that overlap in one transition."""
    transitions = [build_transition("b", 0), build_transition("a", 1, TYPE)]
    pl.DataFrame(transitions).write_parquet(tmp_path / "sample.parquet")
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    for transition in transitions:
        for name in (transition["image"], transition["next_image"]):
            (images_dir / name).write_bytes(b"")
    (tmp_path / "labels").mkdir()
    plain_labels = {("b", 0): "Opens <b>&</b>.", ("a", 1): "Shows 10."}
    write_labels(tmp_path / "labels/plain.jsonl", plain_labels, False)
    write_labels(tmp_path / "labels/hint.jsonl", {("b", 0): "Opens a menu."}, True)
    return tmp_path


def run_main(workspace: Path, monkeypatch: pytest.MonkeyPatch, *arguments: str) -> None:
    """Run the script on the files of the workspace."""
    defaults = ["--transitions", str(workspace / "sample.parquet")]
    defaults += ["--images-dir", str(workspace / "images")]
    monkeypatch.setattr(sys, "argv", ["view_cuwm_labels.py", *arguments, *defaults])
    view_cuwm_labels.main()


def test_read_run_summarizes_teacher_and_hint(workspace: Path) -> None:
    """Check the run metadata and that records are keyed by transition."""
    run = view_cuwm_labels.read_run(workspace / "labels/hint.jsonl")
    assert (run["name"], run["teachers"], run["gpus"]) == ("hint", "org/teacher", "G4")
    assert run["hints"] == "yes"
    assert list(run["records"]) == [("b", 0)]


@pytest.mark.parametrize(
    ("tool_call", "marker"), [(CLICK, [100.0, pytest.approx(100 / 3)]), (TYPE, None)]
)
def test_locate_marker(tool_call: str, marker: list[float] | None) -> None:
    """Check that relative coordinates become percentages and other actions have no marker."""
    assert view_cuwm_labels.locate_marker(tool_call) == marker


def test_select_labelled_rejects_label_without_transition() -> None:
    """Check that a label of an unknown transition is reported."""
    transitions = pl.DataFrame([build_transition("a", 1)])
    with pytest.raises(ValueError, match="1 labels have no transition"):
        view_cuwm_labels.select_labelled(transitions, [{"records": {("z", 9): {}}}])


def test_main_shows_one_run(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check the order, escaping, marker and screenshot links of a single run page."""
    run_main(workspace, monkeypatch, str(workspace / "labels/plain.jsonl"))
    output = workspace / "labels/plain.html"
    page = output.read_text()
    assert page.index('id="a-1"') < page.index('id="b-0"')
    assert "Opens &lt;b&gt;&amp;&lt;/b&gt;." in page
    assert page.count('class="marker"') == 1
    assert "No label" not in page
    sources = re.findall(r'src="([^"]+)"', page)
    assert sources and all((output.parent / source).exists() for source in sources)


def test_main_compares_two_runs(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check that both labels of a transition are shown and a missing label is marked."""
    labels = [str(workspace / f"labels/{name}.jsonl") for name in ("plain", "hint")]
    run_main(workspace, monkeypatch, *labels)
    page = (workspace / "labels/plain_vs_hint.html").read_text()
    assert "Opens a menu." in page
    assert page.count("Opens ") == 2
    assert page.count("No label") == 1


def test_main_writes_requested_output(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check that the output option creates its directory and replaces the default path."""
    output = workspace / "pages/review.html"
    run_main(workspace, monkeypatch, str(workspace / "labels/plain.jsonl"), "--output", str(output))
    assert output.exists()
    assert not (workspace / "labels/plain.html").exists()
