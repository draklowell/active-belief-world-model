import hashlib
import json
import shutil
import tarfile
from pathlib import Path

import polars as pl
import pytest

from transition_eval.endpoint import read_jsonl
from transition_eval.sft_inputs import (
    BASE_RUN_FILES,
    BUNDLE_FILE,
    STAGED_BUNDLE_FILE,
    STRUCTURED_4096_FILE,
    build_inputs_archive,
    fingerprint_labels,
    read_inputs_bundle,
    select_trajectory_lines,
    stage_inputs_archive,
    verify_staged_inputs,
)
from transition_eval.sft_runs import (
    find_incomplete_stage,
    find_summary_differences,
    merge_structured_beliefs,
    prepare_run_dir,
    read_control_judgments,
    repair_jsonl,
)
from transition_eval.steps import EvaluationItem

REPO_ROOT = Path(__file__).resolve().parents[1]
BASE_CONFIG = Path("config/transition-quality.toml")
MODES = ("freeform", "structured", "evu")
CONDITION_NAMES = ("no_history", "raw_history", *MODES)
ITEMS = (("tra", 1), ("tra", 2), ("trb", 1))
CLICK = json.dumps({"name": "left_click", "arguments": {"coordinate": [1, 2]}})


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")


def build_belief_records(modes: tuple[str, ...], suffix: str) -> list[dict]:
    return [
        {
            "trajectory_id": trajectory,
            "mode": mode,
            "step": step,
            "rendered_belief": f"{mode} belief {suffix} of {trajectory} at {step}",
        }
        for trajectory in ("tra", "trb")
        for mode in modes
        for step in range(3)
    ]


def build_workspace(root: Path) -> Path:
    """Build a small checkout with a prepared dataset, AgentNet lines and a finished base run."""
    for name in ("config/training/textual.toml", "config/transition-quality.toml"):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(REPO_ROOT / name, root / name)
    frames = root / "data/raw/cuwm/text_images"
    frames.mkdir(parents=True)
    for trajectory in ("tra", "trb", "trc"):
        for index in range(3):
            (frames / f"{trajectory}-{index}.png").write_bytes(f"{trajectory}-{index}".encode())
    (frames / "unused.png").write_bytes(b"unused")
    write_jsonl(
        root / "data/raw/agentnet/agentnet_ubuntu_5k.jsonl",
        [
            {
                "task_id": trajectory,
                "domain": "Chrome",
                "instruction": f"Do {trajectory}.",
                "traj": [
                    {
                        "index": index,
                        "value": {
                            "image": f"{trajectory}-{index}.png",
                            "code": "pyautogui.click(x=0.1, y=0.2)",
                            "action": f"Click {index}",
                        },
                    }
                    for index in range(3)
                ],
            }
            for trajectory in ("tra", "trb", "trc")
        ],
    )
    dataset = root / "data/processed/cuwm_export_text"
    dataset.mkdir(parents=True)
    pl.DataFrame(
        [
            {
                "sample_id": f"{trajectory}/{step}",
                "trajectory_id": trajectory,
                "step_id": step,
                "current_screenshot": f"text_images/{trajectory}-{step}.png",
                "next_screenshot": f"text_images/{trajectory}-{step + 1}.png",
                "action": CLICK,
                "gui_description": f"Click {step}",
                "text_description": f"Label of {trajectory}/{step}.",
                "app_name": "Chrome",
                "label_quality": None,
                "split": "train" if trajectory == "trc" else "test",
            }
            for trajectory, step in (*ITEMS, ("trc", 1))
        ],
        schema_overrides={"label_quality": pl.String},
    ).write_parquet(dataset / "manifest.parquet")
    for name in ("dataset.json", "splits.jsonl", "validation_report.json"):
        (dataset / name).write_text("{}\n")
    (root / "data/raw/agentnet/REVISION.txt").write_text("revision\n")
    run = root / ".artifacts/transition-quality/test"
    write_jsonl(run / "beliefs.jsonl", build_belief_records(MODES, "base"))
    write_jsonl(
        run / "predictions.jsonl",
        [
            {
                "condition": condition,
                "sample_id": f"{trajectory}/{step}",
                "trajectory_id": trajectory,
                "step_id": step,
            }
            for condition in CONDITION_NAMES
            for trajectory, step in ITEMS
        ],
    )
    sample_ids = [f"{trajectory}/{step}" for trajectory, step in ITEMS]
    write_jsonl(
        run / "judgments.jsonl",
        [
            {"condition": condition, "sample_id": sample_id, "score": 1.0}
            for condition in (*CONDITION_NAMES, "label_self", "label_other")
            for sample_id in sample_ids
        ],
    )
    write_jsonl(run / "requests.json", [{}])
    write_jsonl(run / "analysis/summary.json", [{"items": 3}])
    write_jsonl(
        root / STRUCTURED_4096_FILE.parent / "source.jsonl",
        build_belief_records(("structured",), "4096"),
    )
    return root


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    return build_workspace(tmp_path / "checkout")


@pytest.fixture
def structured_source(workspace: Path) -> Path:
    return workspace / STRUCTURED_4096_FILE.parent / "source.jsonl"


def test_archive_holds_only_the_files_the_requests_read(
    workspace: Path, structured_source: Path, tmp_path: Path
) -> None:
    output = tmp_path / "out/inputs.tar"

    bundle = build_inputs_archive(workspace, BASE_CONFIG, "test", structured_source, output)

    with tarfile.open(output) as archive:
        names = set(archive.getnames())
    frames = {name for name in names if name.startswith("data/raw/cuwm/text_images/")}
    assert frames == {
        f"data/raw/cuwm/text_images/{name}.png"
        for name in ("tra-0", "tra-1", "tra-2", "trb-0", "trb-1")
    }
    assert names == {
        BUNDLE_FILE,
        *frames,
        *(
            f"data/processed/cuwm_export_text/{name}"
            for name in (
                "dataset.json",
                "manifest.parquet",
                "splits.jsonl",
                "validation_report.json",
            )
        ),
        "data/raw/agentnet/agentnet_ubuntu_5k.jsonl",
        "data/raw/agentnet/REVISION.txt",
        *(f".artifacts/transition-quality/test/{name}" for name in BASE_RUN_FILES),
        STRUCTURED_4096_FILE.as_posix(),
    }
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    assert output.with_suffix(".tar.sha256").read_text() == f"{digest}  inputs.tar\n"
    assert bundle["archive_sha256"] == digest


def test_manifest_records_the_counts_and_the_trajectory_subset(
    workspace: Path, structured_source: Path, tmp_path: Path
) -> None:
    output = tmp_path / "inputs.tar"

    bundle = build_inputs_archive(workspace, BASE_CONFIG, "test", structured_source, output)

    assert bundle["counts"] == {
        "items": 3,
        "trajectories": 2,
        "frames": 5,
        "label_fingerprint": bundle["counts"]["label_fingerprint"],
        "base_belief_records": 18,
        "base_beliefs_per_mode": {"freeform": 6, "structured": 6, "evu": 6},
        "structured_4096_belief_records": 6,
        "base_predictions": 15,
        "base_judgments": 21,
        "base_control_judgments": 6,
    }
    with tarfile.open(output) as archive:
        member = archive.extractfile("data/raw/agentnet/agentnet_ubuntu_5k.jsonl")
        assert member is not None
        kept = [json.loads(line)["task_id"] for line in member]
        inventory_member = archive.extractfile(BUNDLE_FILE)
        assert inventory_member is not None
        inventory = read_inputs_bundle(inventory_member.read())
    assert kept == ["tra", "trb"]
    assert inventory["files"].keys() == bundle["files"].keys()
    assert inventory["counts"] == bundle["counts"]


def test_trajectory_lines_are_kept_byte_for_byte(workspace: Path) -> None:
    path = workspace / "data/raw/agentnet/agentnet_ubuntu_5k.jsonl"

    lines = select_trajectory_lines(path, {"trb"})

    assert lines == [path.read_bytes().splitlines(keepends=True)[1]]


def test_label_fingerprint_depends_on_every_label() -> None:
    def item(label: str) -> EvaluationItem:
        return EvaluationItem("s", "t", 0, 0, "d", "i", "c", "a", "g", label)

    assert (
        fingerprint_labels([item("A")])
        == hashlib.sha256(f"s\t{hashlib.sha256(b'A').hexdigest()}".encode()).hexdigest()
    )
    assert fingerprint_labels([item("A")]) != fingerprint_labels([item("B")])


def test_missing_frame_stops_the_build_before_any_archive_is_written(
    workspace: Path, structured_source: Path, tmp_path: Path
) -> None:
    (workspace / "data/raw/cuwm/text_images/tra-0.png").unlink()
    output = tmp_path / "inputs.tar"

    with pytest.raises(FileNotFoundError):
        build_inputs_archive(workspace, BASE_CONFIG, "test", structured_source, output)

    assert not output.exists()


def test_missing_belief_stops_the_build(
    workspace: Path, structured_source: Path, tmp_path: Path
) -> None:
    records = [
        record
        for record in read_jsonl(structured_source)
        if not (record["trajectory_id"] == "tra" and record["step"] == 2)
    ]
    structured_source.write_text("".join(json.dumps(record) + "\n" for record in records))

    with pytest.raises(KeyError):
        build_inputs_archive(workspace, BASE_CONFIG, "test", structured_source, tmp_path / "x.tar")


def test_incomplete_base_run_stops_the_build(
    workspace: Path, structured_source: Path, tmp_path: Path
) -> None:
    path = workspace / ".artifacts/transition-quality/test/predictions.jsonl"
    path.write_text("".join(path.read_text().splitlines(keepends=True)[:-1]))

    with pytest.raises(ValueError, match="incomplete"):
        build_inputs_archive(workspace, BASE_CONFIG, "test", structured_source, tmp_path / "x.tar")


def test_stage_verifies_extracts_and_rebuilds_every_request(
    workspace: Path, structured_source: Path, tmp_path: Path
) -> None:
    output = tmp_path / "inputs.tar"
    bundle = build_inputs_archive(workspace, BASE_CONFIG, "test", structured_source, output)
    runner = tmp_path / "runner"
    for name in ("config/training/textual.toml", "config/transition-quality.toml"):
        (runner / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(REPO_ROOT / name, runner / name)

    staged = stage_inputs_archive(output, runner, bundle["archive_sha256"])
    again = stage_inputs_archive(output, runner, bundle["archive_sha256"])

    assert staged == again
    assert (runner / STAGED_BUNDLE_FILE).is_file()
    assert verify_staged_inputs(runner, BASE_CONFIG, "test", staged) == staged["counts"]
    for name, digest in staged["files"].items():
        assert hashlib.sha256((runner / name).read_bytes()).hexdigest() == digest


def test_stage_rejects_a_wrong_digest_and_a_different_staged_archive(
    workspace: Path, structured_source: Path, tmp_path: Path
) -> None:
    output = tmp_path / "inputs.tar"
    bundle = build_inputs_archive(workspace, BASE_CONFIG, "test", structured_source, output)

    with pytest.raises(ValueError, match="SHA-256"):
        stage_inputs_archive(output, tmp_path / "wrong", "0" * 64)
    stage_inputs_archive(output, tmp_path / "right", bundle["archive_sha256"])
    with pytest.raises(FileExistsError):
        stage_inputs_archive(output, tmp_path / "right", "1" * 64)


def test_merge_keeps_other_modes_and_replaces_structured_records(
    workspace: Path, structured_source: Path, tmp_path: Path
) -> None:
    base = workspace / ".artifacts/transition-quality/test/beliefs.jsonl"
    merged = tmp_path / "merged.jsonl"

    count = merge_structured_beliefs(base, structured_source, merged)

    records = read_jsonl(merged)
    assert count == len(records) == 18
    structured = [record for record in records if record["mode"] == "structured"]
    assert {record["rendered_belief"].split()[2] for record in structured} == {"4096"}
    assert {
        record["rendered_belief"].split()[2] for record in records if record not in structured
    } == {"base"}
    with pytest.raises(ValueError, match="only structured"):
        merge_structured_beliefs(base, base, tmp_path / "bad.jsonl")


def test_prepare_run_dir_copies_beliefs_once_and_controls_without_duplicates(
    workspace: Path, tmp_path: Path
) -> None:
    base = workspace / ".artifacts/transition-quality/test"
    controls = read_control_judgments(base)
    run_dir = tmp_path / "arm/test"

    first = prepare_run_dir(run_dir, base / "beliefs.jsonl", controls)
    again = prepare_run_dir(run_dir, base / "beliefs.jsonl", controls)

    assert first == {"belief_records": 18, "controls_added": 6}
    assert again == {"belief_records": 18, "controls_added": 0}
    assert len(read_jsonl(run_dir / "judgments.jsonl")) == 6
    other = tmp_path / "other.jsonl"
    other.write_text('{"mode": "evu"}\n')
    with pytest.raises(FileExistsError):
        prepare_run_dir(run_dir, other, controls)


def test_repair_drops_only_a_torn_final_record(tmp_path: Path) -> None:
    path = tmp_path / "predictions.jsonl"
    path.write_bytes(b'{"a": 1}\n{"a": 2}\n{"a": ')

    assert repair_jsonl(path) == 1
    assert path.read_bytes() == b'{"a": 1}\n{"a": 2}\n'
    assert repair_jsonl(path) == 0
    assert repair_jsonl(tmp_path / "missing.jsonl") == 0


def test_find_incomplete_stage_counts_distinct_records(tmp_path: Path) -> None:
    records = [{"condition": "no_history", "sample_id": f"s{index}"} for index in range(3)]
    write_jsonl(tmp_path / "predictions.jsonl", records)

    assert find_incomplete_stage(tmp_path, "predict", 3) is None
    assert "holds 3 records" in (find_incomplete_stage(tmp_path, "predict", 5) or "")
    write_jsonl(tmp_path / "predictions.jsonl", [*records, records[0]])
    assert "3 distinct" in (find_incomplete_stage(tmp_path, "predict", 4) or "")


def test_summary_differences_name_the_value_and_tolerate_rounding() -> None:
    reference = {"conditions": {"a": {"mean": 0.5, "n": 3}}, "paired": [{"p": 0.25}]}

    assert find_summary_differences(reference, json.loads(json.dumps(reference))) == []
    assert (
        find_summary_differences(
            reference, {"conditions": {"a": {"mean": 0.5 + 1e-12, "n": 3}}, "paired": [{"p": 0.25}]}
        )
        == []
    )
    assert find_summary_differences(
        reference, {"conditions": {"a": {"mean": 0.6, "n": 3}}, "paired": [{"p": 0.25}]}
    ) == ["/conditions/a/mean: 0.5 against 0.6"]
