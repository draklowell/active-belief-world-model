import argparse
import json
import sys
import tomllib
from contextlib import suppress
from pathlib import Path
from types import ModuleType
from typing import cast
from unittest.mock import MagicMock, call

import pytest

from agents.base import Agent
from experiment_log import ExperimentLog, TaskLog
from scripts import benchmark

AGENT_CONFIG_TOML = """model = "qwen3-vl"
temperature = 0
top_p = 0.9
max_tokens = 32768
coord = "relative"
add_thought_prefix = false
actions = ["DONE"]
"""
AGENT_CONFIG = {
    "model": "qwen3-vl",
    "temperature": 0,
    "top_p": 0.9,
    "max_tokens": 32768,
    "coord": "relative",
    "add_thought_prefix": False,
    "actions": ["DONE"],
}


class DummyAgent(Agent):
    """Deterministic agent that returns configured actions."""

    def reset(self) -> None:
        """Reset task history."""

    def predict(self, instruction: str, observation: dict) -> tuple[str, list[str]]:
        """Return the configured response and actions.

        Args:
            instruction: Task instruction.
            observation: Current screenshot observation.

        Returns:
            Fixed response text and configured actions.
        """
        return "response", self.config["actions"]


@pytest.fixture
def settings(args: argparse.Namespace) -> benchmark.SettingsDict:
    """Provide benchmark settings in the current worker interface."""
    return cast(
        benchmark.SettingsDict,
        {
            "max_steps": args.max_steps,
            "sleep_after_execution": args.sleep_after_execution,
            "provider_name": args.provider_name,
            "aws_region": args.aws_region,
            "path_to_vm": args.path_to_vm,
            "headless": args.headless,
            "enable_proxy": args.enable_proxy,
            "password": args.password,
        },
    )


@pytest.fixture
def args(tmp_path: Path) -> argparse.Namespace:
    """Provide benchmark settings using temporary output paths."""
    return argparse.Namespace(
        agent_config=tmp_path / "agent.toml",
        agent_path="tests.test_benchmark.DummyAgent",
        provider_name="docker",
        password="test-password",
        aws_region="us-east-1",
        num_envs=1,
        tasks=tmp_path / "tasks.json",
        headless=True,
        path_to_vm=None,
        max_steps=3,
        sleep_after_execution=0.25,
        enable_proxy=True,
        experiment_name=None,
        experiment_tags=[],
        output_dir=tmp_path / "experiments",
        inference_backend=None,
        inference_config=Path("config/inference-server.toml"),
        resume=None,
    )


@pytest.fixture
def experiment(tmp_path: Path) -> ExperimentLog:
    """Provide an experiment log in a temporary directory."""
    return ExperimentLog(tmp_path / "experiment")


def read_spans(task_log: TaskLog) -> list[dict]:
    """Read the finished spans of a task.

    Args:
        task_log: Log of the task.

    Returns:
        Span records in completion order.
    """
    lines = (task_log.directory / "spans.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


@pytest.fixture
def task() -> dict:
    """Provide a minimal task with a deterministic instruction."""
    return {"id": "task-1", "snapshot": "chrome", "instruction": "Complete the task"}


@pytest.fixture
def env() -> MagicMock:
    """Provide a desktop environment without starting a VM."""
    environment = MagicMock()
    environment.reset.return_value = {"screenshot": b"initial"}
    environment.step.return_value = ({"screenshot": b"final"}, 0, True, {})
    environment.evaluate.return_value = 1.0
    return environment


def test_parse_args(monkeypatch: pytest.MonkeyPatch) -> None:
    """Parse the requested CLI names and leave model settings in JSON."""
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark.py",
            "--agent-config",
            "agent.toml",
            "--agent-path",
            "agents.example.ExampleAgent",
            "--provider-name",
            "aws",
            "--password",
            "secret",
            "--aws-region",
            "ap-east-1",
            "--num-envs",
            "2",
            "--tasks",
            "evaluation_examples/test.json",
            "--headless",
            "--path-to-vm",
            "machine.vmx",
            "--max-steps",
            "5",
            "--sleep-after-execution",
            "0.5",
            "--enable-proxy",
        ],
    )
    settings = benchmark.parse_args()
    assert settings.agent_config == Path("agent.toml")
    assert settings.agent_path == "agents.example.ExampleAgent"
    assert settings.provider_name == "aws"
    assert settings.password == "secret"
    assert settings.aws_region == "ap-east-1"
    assert settings.num_envs == 2
    assert settings.tasks == Path("evaluation_examples/test.json")
    assert settings.headless is True
    assert settings.path_to_vm == "machine.vmx"
    assert settings.max_steps == 5
    assert settings.sleep_after_execution == 0.5
    assert settings.enable_proxy is True
    assert "model" not in vars(settings)
    assert "action_space" not in vars(settings)
    assert "observation_type" not in vars(settings)


@pytest.mark.parametrize(
    ("option", "value"),
    [("--num-envs", "0"), ("--max-steps", "0"), ("--sleep-after-execution", "-1")],
)
def test_parse_args_rejects_invalid_limits(
    monkeypatch: pytest.MonkeyPatch, option: str, value: str
) -> None:
    """Reject invalid execution limits before provisioning environments."""
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark.py",
            "--agent-config",
            "a.toml",
            "--agent-path",
            "a.A",
            "--tasks",
            "t.json",
            option,
            value,
        ],
    )
    with pytest.raises(SystemExit):
        benchmark.parse_args()


def test_load_agent_class() -> None:
    """Resolve agent subclasses from dotted import paths."""
    assert benchmark.load_agent_class("tests.test_benchmark.DummyAgent") is DummyAgent


@pytest.mark.parametrize("agent_path", ["pathlib.Path", "tests.test_benchmark.AGENT_CONFIG"])
def test_load_agent_class_rejects_other_objects(agent_path: str) -> None:
    """Reject classes and values that do not implement Agent."""
    with pytest.raises(TypeError, match="must inherit"):
        benchmark.load_agent_class(agent_path)


def test_load_agent_class_requires_dotted_path() -> None:
    """Require a module and class name."""
    with pytest.raises(ValueError, match="module.Class"):
        benchmark.load_agent_class("DummyAgent")


def test_run_task_tracks_actions_and_stops_when_done(
    args: argparse.Namespace,
    env: MagicMock,
    task: dict,
    settings: benchmark.SettingsDict,
    experiment: ExperimentLog,
) -> None:
    """Preserve action steps and stop as soon as the environment marks the task complete."""
    agent = DummyAgent({"actions": ["pyautogui.click()", "DONE", "unused"]})
    env.step.side_effect = [
        ({"screenshot": b"clicked"}, 0, False, {}),
        ({"screenshot": b"done"}, 0, True, {"done": True}),
    ]
    with experiment.start_task("chrome", "task-1") as task_log:
        result = benchmark.run_task(agent, env, task, settings, task_log)
    assert result == {"score": 1.0, "steps": 1}
    env.reset.assert_called_once_with(task_config=task)
    assert env.step.call_args_list == [
        call("pyautogui.click()", 0.25),
        call("DONE", 0.25),
    ]
    env.controller.start_recording.assert_called_once_with()
    env.controller.end_recording.assert_called_once_with(str(task_log.directory / "recording.mp4"))
    env.evaluate.assert_called_once_with()


def test_run_task_records_span_tree_with_shared_images(
    env: MagicMock, task: dict, settings: benchmark.SettingsDict, experiment: ExperimentLog
) -> None:
    """Record the nested span tree and store each distinct screenshot once."""
    with experiment.start_task("chrome", "task-1") as task_log:
        benchmark.run_task(DummyAgent(AGENT_CONFIG), env, task, settings, task_log)
    spans = {record["name"]: record for record in read_spans(task_log)}
    assert list(spans) == ["reset", "predict", "action_1", "step_1", "record_video"]
    assert spans["reset"]["parent_id"] is None
    assert spans["predict"]["parent_id"] == spans["step_1"]["span_id"]
    assert spans["action_1"]["parent_id"] == spans["step_1"]["span_id"]
    assert spans["predict"]["outputs"] == {"response": "response", "actions": ["DONE"]}
    initial_image = spans["reset"]["outputs"]["observation"]
    assert spans["predict"]["inputs"]["observation"] == initial_image
    assert (experiment.root / initial_image["image"]).read_bytes() == b"initial"
    assert spans["action_1"]["outputs"]["observation"] != initial_image
    assert len(list((experiment.root / "images").iterdir())) == 2
    assert spans["record_video"]["outputs"] == {"video": "recording.mp4"}


def test_run_task_respects_prediction_limit(
    args: argparse.Namespace,
    env: MagicMock,
    task: dict,
    settings: benchmark.SettingsDict,
    experiment: ExperimentLog,
) -> None:
    """Evaluate after the prediction budget is exhausted."""
    env.step.return_value = ({"screenshot": b"step"}, 0, False, {})
    agent = DummyAgent({"actions": ["WAIT"]})
    with experiment.start_task("chrome", "task-1") as task_log:
        benchmark.run_task(agent, env, task, settings, task_log)
    assert env.step.call_count == args.max_steps
    env.evaluate.assert_called_once_with()


@pytest.mark.parametrize("failing_method", ["step", "evaluate"])
def test_run_task_ends_recording_on_error(
    args: argparse.Namespace,
    env: MagicMock,
    task: dict,
    settings: benchmark.SettingsDict,
    experiment: ExperimentLog,
    failing_method: str,
) -> None:
    """Close recordings without marking failed tasks complete."""
    getattr(env, failing_method).side_effect = RuntimeError("failed")
    with (
        pytest.raises(RuntimeError, match="failed"),
        experiment.start_task("chrome", "task-1") as task_log,
    ):
        benchmark.run_task(DummyAgent(AGENT_CONFIG), env, task, settings, task_log)
    env.controller.end_recording.assert_called_once()
    task_record = json.loads((task_log.directory / "task.json").read_text(encoding="utf-8"))
    assert task_record["status"] == "ERROR"
    assert "RuntimeError: failed" in task_record["error"]


@pytest.mark.parametrize("provider_name", ["docker", "aws"])
def test_run_tasks_reuses_environment_and_continues_after_error(
    args: argparse.Namespace,
    env: MagicMock,
    task: dict,
    monkeypatch: pytest.MonkeyPatch,
    provider_name: str,
    settings: benchmark.SettingsDict,
    experiment: ExperimentLog,
) -> None:
    """Reuse the VM and record each task's result or error in its task.json."""
    environment_class = MagicMock(return_value=env)
    monkeypatch.setattr(benchmark, "DesktopEnv", environment_class)
    aws_module = ModuleType("desktop_env.providers.aws.manager")
    setattr(aws_module, "IMAGE_ID_MAP", {"us-east-1": {(1920, 1080): "test-ami"}})
    monkeypatch.setitem(sys.modules, "desktop_env.providers.aws.manager", aws_module)
    monkeypatch.setenv("AWS_REGION", "previous-region")
    args.provider_name = provider_name
    settings["provider_name"] = provider_name

    env.reset.side_effect = [RuntimeError("task setup failed"), {"screenshot": b"initial"}]
    benchmark.run_tasks(
        settings,
        DummyAgent,
        AGENT_CONFIG,
        [("chrome", "failed", task), ("chrome", "passed", task)],
        experiment.root,
    )
    failed, passed = experiment.read_task_records()
    assert (failed["task_id"], failed["status"]) == ("failed", "ERROR")
    assert "score" not in failed
    assert (passed["task_id"], passed["status"]) == ("passed", "OK")
    assert (passed["score"], passed["steps"]) == (1.0, 1)
    environment_class.assert_called_once_with(
        provider_name=provider_name,
        region="us-east-1",
        path_to_vm=None,
        snapshot_name="test-ami" if provider_name == "aws" else "init_state",
        action_space="pyautogui",
        headless=True,
        require_a11y_tree=False,
        enable_proxy=True,
        client_password="test-password",
    )
    env.close.assert_called_once_with()


def test_main_distributes_tasks_across_workers(
    args: argparse.Namespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Load configuration unchanged and assign each selected task to one worker."""
    args.agent_config.write_text(AGENT_CONFIG_TOML)
    args.tasks.write_text(json.dumps({"chrome": ["a", "b", "c"]}))
    task_dir = args.tasks.parent / "examples/chrome"
    task_dir.mkdir(parents=True)
    for task_id in ["a", "b", "c"]:
        (task_dir / f"{task_id}.json").write_text(json.dumps({"id": task_id, "snapshot": "chrome"}))
    args.num_envs = 2
    monkeypatch.setattr(benchmark, "parse_args", lambda: args)
    executor_class = MagicMock()
    executor = executor_class.return_value.__enter__.return_value
    monkeypatch.setattr(benchmark, "ProcessPoolExecutor", executor_class)
    benchmark.main()
    assert executor_class.call_args.kwargs["max_workers"] == 2
    submissions = executor.submit.call_args_list
    assert len(submissions) == 2
    assert [task_id for _, task_id, _ in submissions[0].args[4]] == ["a", "c"]
    assert [task_id for _, task_id, _ in submissions[1].args[4]] == ["b"]
    assert submissions[0].args[1] is not None
    assert submissions[0].args[2] is DummyAgent
    assert submissions[0].args[3] == AGENT_CONFIG
    experiment_root = submissions[0].args[5]
    assert experiment_root.parent == args.output_dir
    metadata = json.loads((experiment_root / "experiment.json").read_text(encoding="utf-8"))
    assert metadata["tags"] == {"agent": args.agent_path}
    assert metadata["tasks"] == {"chrome": ["a", "b", "c"]}
    summary = json.loads((experiment_root / "summary.json").read_text(encoding="utf-8"))
    assert summary["metrics"]["num_tasks"] == 3
    assert summary["metrics"]["num_missing"] == 3
    assert [result["task_id"] for result in summary["task_results"]] == ["a", "b", "c"]


def write_task_files(args: argparse.Namespace, task_ids: list[str]) -> None:
    """Write the agent configuration, a chrome manifest, and its task definitions.

    Args:
        args: Benchmark arguments whose agent configuration and manifest paths are written.
        task_ids: Task identifiers listed in the manifest.
    """
    args.agent_config.write_text(AGENT_CONFIG_TOML)
    args.tasks.write_text(json.dumps({"chrome": task_ids}))
    task_dir = args.tasks.parent / "examples/chrome"
    task_dir.mkdir(parents=True, exist_ok=True)
    for task_id in task_ids:
        (task_dir / f"{task_id}.json").write_text(json.dumps({"id": task_id, "snapshot": "chrome"}))


def record_task(experiment: ExperimentLog, task_id: str, result: dict | None) -> None:
    """Record a finished task, or a failed task when no result is given.

    Args:
        experiment: Experiment that receives the task record.
        task_id: Identifier of the recorded task.
        result: Score and steps of a finished task, or None to record a failure.
    """
    with suppress(RuntimeError), experiment.start_task("chrome", task_id) as task_log:
        if result is None:
            raise RuntimeError("failed")
        task_log.result = result


def read_summary(experiment_root: Path) -> dict:
    """Read the summary of an experiment.

    Args:
        experiment_root: Experiment directory containing `summary.json`.

    Returns:
        Summary with metrics and per-task results.
    """
    return json.loads((experiment_root / "summary.json").read_text(encoding="utf-8"))


def test_write_experiment_summary_scores_failed_and_missing_tasks_as_zero(
    experiment: ExperimentLog,
) -> None:
    """Average the score over the whole manifest and the steps over completed tasks."""
    record_task(experiment, "a", {"score": 1.0, "steps": 4})
    record_task(experiment, "b", None)
    benchmark.write_experiment_summary(
        experiment, [("chrome", "a"), ("multi_apps", "b"), ("os", "c")]
    )
    summary = read_summary(experiment.root)
    assert summary["metrics"] == {
        "average_score": pytest.approx(1 / 3),
        "average_steps": 4.0,
        "minimum_steps": 4,
        "num_tasks": 3,
        "num_completed": 1,
        "num_failed": 1,
        "num_missing": 1,
    }
    assert [
        (result["domain"], result["status"], result["score"]) for result in summary["task_results"]
    ] == [("chrome", "OK", 1.0), ("multi_apps", "ERROR", 0.0), ("os", "MISSING", 0.0)]


def test_write_experiment_summary_without_finished_tasks(experiment: ExperimentLog) -> None:
    """Report zero metrics instead of failing when no task finished."""
    record_task(experiment, "a", None)
    benchmark.write_experiment_summary(experiment, [("chrome", "a"), ("chrome", "b")])
    metrics = read_summary(experiment.root)["metrics"]
    assert metrics["average_score"] == 0.0
    assert metrics["average_steps"] == 0.0
    assert metrics["minimum_steps"] == 0
    assert (metrics["num_failed"], metrics["num_missing"]) == (1, 1)


def test_main_summarizes_after_worker_failure(
    args: argparse.Namespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep the summary when a worker process stops, counting its tasks as missing."""
    write_task_files(args, ["a", "b"])
    monkeypatch.setattr(benchmark, "parse_args", lambda: args)
    executor_class = MagicMock()
    executor = executor_class.return_value.__enter__.return_value
    executor.submit.return_value.result.side_effect = RuntimeError("worker crashed")
    monkeypatch.setattr(benchmark, "ProcessPoolExecutor", executor_class)
    benchmark.main()
    (experiment_root,) = args.output_dir.iterdir()
    assert read_summary(experiment_root)["metrics"]["num_missing"] == 2


def test_main_resume_runs_only_unfinished_tasks(
    args: argparse.Namespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rerun failed and missing tasks of an experiment and summarize all its tasks."""
    write_task_files(args, ["a", "b", "c"])
    monkeypatch.setattr(benchmark, "parse_args", lambda: args)
    executor_class = MagicMock()
    monkeypatch.setattr(benchmark, "ProcessPoolExecutor", executor_class)
    benchmark.main()
    (experiment_root,) = args.output_dir.iterdir()
    experiment = ExperimentLog(experiment_root)
    record_task(experiment, "a", {"score": 1.0, "steps": 2})
    record_task(experiment, "b", None)

    args.resume = experiment_root
    executor = executor_class.return_value.__enter__.return_value
    executor.reset_mock()
    benchmark.main()
    (submission,) = executor.submit.call_args_list
    assert [task_id for _, task_id, _ in submission.args[4]] == ["b", "c"]
    assert submission.args[5] == experiment_root
    assert list(args.output_dir.iterdir()) == [experiment_root]
    metrics = read_summary(experiment_root)["metrics"]
    assert (metrics["num_completed"], metrics["num_failed"], metrics["num_missing"]) == (1, 1, 1)


def test_main_resume_skips_workers_when_all_tasks_finished(
    args: argparse.Namespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rewrite the summary without starting environments when nothing is left to run."""
    write_task_files(args, ["a"])
    monkeypatch.setattr(benchmark, "parse_args", lambda: args)
    executor_class = MagicMock()
    monkeypatch.setattr(benchmark, "ProcessPoolExecutor", executor_class)
    benchmark.main()
    (experiment_root,) = args.output_dir.iterdir()
    record_task(ExperimentLog(experiment_root), "a", {"score": 0.5, "steps": 3})

    args.resume = experiment_root
    executor_class.reset_mock()
    benchmark.main()
    executor_class.assert_not_called()
    assert read_summary(experiment_root)["metrics"]["average_score"] == 0.5


def test_main_resume_rejects_changed_run(
    args: argparse.Namespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Refuse to mix results of different settings in one experiment."""
    write_task_files(args, ["a"])
    monkeypatch.setattr(benchmark, "parse_args", lambda: args)
    executor_class = MagicMock()
    monkeypatch.setattr(benchmark, "ProcessPoolExecutor", executor_class)
    benchmark.main()
    (experiment_root,) = args.output_dir.iterdir()

    args.resume = experiment_root
    args.max_steps = 50
    executor_class.reset_mock()
    with pytest.raises(ValueError, match="settings differ"):
        benchmark.main()
    executor_class.assert_not_called()


def test_main_records_the_inference_deployment_and_its_gpu_usage(
    args: argparse.Namespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Record the backend and GPUs in experiment.json and price the GPU time in the summary."""
    write_task_files(args, ["a"])
    args.inference_backend = "modal"
    args.inference_config = args.tasks.parent / "inference-server.toml"
    args.inference_config.write_text(
        Path("config/inference-server.toml")
        .read_text()
        .replace("[modal]\n", "[modal]\ngpu_hourly_usd = 1.95\n")
    )
    monkeypatch.setattr(benchmark, "parse_args", lambda: args)
    executor_class = MagicMock()
    monkeypatch.setattr(benchmark, "ProcessPoolExecutor", executor_class)
    benchmark.main()
    (experiment_root,) = args.output_dir.iterdir()
    metadata = json.loads((experiment_root / "experiment.json").read_text(encoding="utf-8"))
    inference = metadata["inference"]
    assert (inference["backend"], inference["gpu_hourly_usd"]) == ("modal", 1.95)
    assert {name: server["gpu"] for name, server in inference["servers"].items()} == {
        "vlm": "L40S",
        "diffusion": "L40S",
    }
    gpu_usage = read_summary(experiment_root)["gpu_usage"]
    assert gpu_usage["estimated_cost_usd"] == 0.0
    assert gpu_usage["is_lower_bound"] is True


def test_main_without_inference_backend_estimates_no_gpu_usage(
    args: argparse.Namespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Record an unknown deployment and leave the GPU estimate out of the summary."""
    write_task_files(args, ["a"])
    monkeypatch.setattr(benchmark, "parse_args", lambda: args)
    monkeypatch.setattr(benchmark, "ProcessPoolExecutor", MagicMock())
    benchmark.main()
    (experiment_root,) = args.output_dir.iterdir()
    metadata = json.loads((experiment_root / "experiment.json").read_text(encoding="utf-8"))
    assert metadata["inference"] is None
    summary = read_summary(experiment_root)
    assert summary["model_usage"]["requests"] == 0
    assert "gpu_usage" not in summary


def test_main_resumes_an_experiment_recorded_before_inference_metadata(
    args: argparse.Namespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Resume older experiments whose experiment.json has no inference deployment."""
    write_task_files(args, ["a"])
    monkeypatch.setattr(benchmark, "parse_args", lambda: args)
    executor_class = MagicMock()
    monkeypatch.setattr(benchmark, "ProcessPoolExecutor", executor_class)
    benchmark.main()
    (experiment_root,) = args.output_dir.iterdir()
    metadata_path = experiment_root / "experiment.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    del metadata["inference"]
    metadata_path.write_text(json.dumps(metadata))

    args.resume = experiment_root
    executor = executor_class.return_value.__enter__.return_value
    executor.reset_mock()
    benchmark.main()
    (submission,) = executor.submit.call_args_list
    assert [task_id for _, task_id, _ in submission.args[4]] == ["a"]


def test_main_resume_rejects_changed_inference_backend(
    args: argparse.Namespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Refuse to resume on a deployment that would change the GPU estimate."""
    write_task_files(args, ["a"])
    args.inference_backend = "modal"
    monkeypatch.setattr(benchmark, "parse_args", lambda: args)
    monkeypatch.setattr(benchmark, "ProcessPoolExecutor", MagicMock())
    benchmark.main()
    (experiment_root,) = args.output_dir.iterdir()

    args.resume = experiment_root
    args.inference_backend = "vastai"
    with pytest.raises(ValueError, match="inference differ"):
        benchmark.main()


def test_main_skips_environment_for_empty_manifest(
    args: argparse.Namespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Finish empty selections without allocating VMs or dividing by zero."""
    args.agent_config.write_text(AGENT_CONFIG_TOML)
    args.tasks.write_text("{}")
    monkeypatch.setattr(benchmark, "parse_args", lambda: args)
    executor = MagicMock()
    monkeypatch.setattr(benchmark, "ProcessPoolExecutor", executor)
    benchmark.main()
    executor.assert_not_called()


def test_main_rejects_malformed_configuration(
    args: argparse.Namespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject invalid agent configuration before creating workers."""
    args.agent_config.write_text('model = "qwen3-vl"\nstop_token = null\n')
    monkeypatch.setattr(benchmark, "parse_args", lambda: args)
    executor = MagicMock()
    monkeypatch.setattr(benchmark, "ProcessPoolExecutor", executor)
    with pytest.raises(tomllib.TOMLDecodeError):
        benchmark.main()
    executor.assert_not_called()


@pytest.mark.parametrize("name", ["agent-qwen3vl", "agent-qwen3vl-cuwm"])
def test_repository_agent_configurations_are_toml(name: str) -> None:
    """Keep the supplied agent configurations loadable by the benchmark."""
    with (Path("config") / f"{name}.toml").open("rb") as config_file:
        settings = tomllib.load(config_file)
    assert settings["model"] == "qwen3-vl"
    assert settings["coordinate_type"] == "relative"
