import base64
import datetime as dt
import json
from io import BytesIO
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from openai.types import CompletionUsage, Image, ImagesResponse
from openai.types.chat import ChatCompletion
from PIL import Image as PILImage
from pydantic import BaseModel

from agents.qwen3vl_common import request_chat_completion
from belief.config import build_belief_tracker
from experiment_log import (
    ExperimentLog,
    SpanType,
    TaskLog,
    estimate_gpu_usage,
    read_model_requests,
    span,
)
from world_models.backends.openai_text import OpenAITextModel
from world_models.backends.vllm_omni_image import VLLMOmniImageModel

START = dt.datetime(2026, 1, 1, tzinfo=dt.UTC)
MODAL_SERVERS = {
    "vlm": {"roles": ["policy", "cuwm_text", "belief"], "instance": "vlm", "gpu": "L40S"},
    "diffusion": {"roles": ["cuwm_image"], "instance": "diffusion", "gpu": "L40S"},
}
MODAL_DEPLOYMENT = {"backend": "modal", "servers": MODAL_SERVERS}


class Usage(BaseModel):
    """Token usage returned by a model endpoint."""

    prompt_tokens: int
    completion_tokens: int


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


def test_store_image_deduplicates_by_content(experiment: ExperimentLog) -> None:
    """Write identical images once and keep distinct images apart."""
    first = experiment.store_image(b"screenshot")
    assert experiment.store_image(b"screenshot") == first
    second = experiment.store_image(b"other")
    assert second != first
    assert first.startswith("images/") and first.endswith(".png")
    assert (experiment.root / first).read_bytes() == b"screenshot"
    assert len(list((experiment.root / "images").iterdir())) == 2


def test_serialize_replaces_images_and_dumps_models(experiment: ExperimentLog) -> None:
    """Store bytes and data URLs as shared image references and dump Pydantic models."""
    data_url = f"data:image/png;base64,{base64.b64encode(b'screenshot').decode('ascii')}"
    serialized = experiment.serialize(
        {
            "messages": [{"image_url": {"url": data_url}}],
            "image": ("screenshot.png", b"screenshot", "image/png"),
            "usage": Usage(prompt_tokens=3, completion_tokens=2),
            "path": Path("recording.mp4"),
            "text": "plain",
        }
    )
    reference = {"image": experiment.store_image(b"screenshot")}
    assert serialized == {
        "messages": [{"image_url": {"url": reference}}],
        "image": ["screenshot.png", reference, "image/png"],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2},
        "path": "recording.mp4",
        "text": "plain",
    }
    assert len(list((experiment.root / "images").iterdir())) == 1


def test_span_records_nested_parents_in_completion_order(experiment: ExperimentLog) -> None:
    """Link child spans to their parent and append each span when it finishes."""
    with experiment.start_task("chrome", "task-1") as task_log:
        with span("task", SpanType.CHAIN, inputs={"id": "task-1"}) as task_span:
            with span("predict", SpanType.AGENT) as predict_span:
                predict_span.outputs = {"actions": ["DONE"]}
            task_span.outputs = {"score": 1.0}
    child, parent = read_spans(task_log)
    assert (child["name"], parent["name"]) == ("predict", "task")
    assert parent["parent_id"] is None
    assert child["parent_id"] == parent["span_id"]
    assert child["span_type"] == "AGENT"
    assert child["outputs"] == {"actions": ["DONE"]}
    assert parent["inputs"] == {"id": "task-1"}
    assert parent["status"] == child["status"] == "OK"
    task_record = json.loads((task_log.directory / "task.json").read_text(encoding="utf-8"))
    assert task_record["domain"] == "chrome"
    assert task_record["task_id"] == "task-1"
    assert task_record["status"] == "OK"
    assert "error" not in task_record


def test_span_records_error_and_propagates(experiment: ExperimentLog) -> None:
    """Record the traceback of failed work on the span and task, then re-raise."""
    with (
        pytest.raises(ValueError, match="truncated"),
        experiment.start_task("chrome", "task-1") as task_log,
        span("chat_completion", SpanType.CHAT_MODEL),
    ):
        raise ValueError("truncated")
    (record,) = read_spans(task_log)
    assert record["status"] == "ERROR"
    assert "ValueError: truncated" in record["error"]
    task_record = json.loads((task_log.directory / "task.json").read_text(encoding="utf-8"))
    assert task_record["status"] == "ERROR"


def test_span_outside_task_writes_nothing(tmp_path: Path) -> None:
    """Allow agents and world models to run without an active benchmark task."""
    with span(
        "chat_completion", SpanType.CHAT_MODEL, inputs={"image": b"screenshot"}
    ) as model_span:
        model_span.outputs = "response"
    assert model_span.outputs == "response"
    assert list(tmp_path.iterdir()) == []


def test_write_metadata_and_summary(experiment: ExperimentLog) -> None:
    """Write experiment metadata and the aggregate summary as JSON."""
    experiment.write_metadata({"name": "benchmark", "tags": {"agent": "agents.A"}})
    experiment.write_summary(
        {"average_score": 0.5}, [{"domain": "chrome", "task_id": "a", "score": 0.5, "steps": 2}]
    )
    metadata = json.loads((experiment.root / "experiment.json").read_text(encoding="utf-8"))
    summary = json.loads((experiment.root / "summary.json").read_text(encoding="utf-8"))
    assert metadata["tags"] == {"agent": "agents.A"}
    assert summary["metrics"] == {"average_score": 0.5}
    assert summary["task_results"][0]["task_id"] == "a"


def test_start_task_records_result_and_discards_earlier_attempt(
    experiment: ExperimentLog,
) -> None:
    """Write the task result to task.json and restart the span file on a rerun."""
    with experiment.start_task("chrome", "task-1"), span("first_attempt", SpanType.CHAIN):
        pass
    with experiment.start_task("chrome", "task-1") as task_log:
        with span("second_attempt", SpanType.CHAIN):
            pass
        task_log.result = {"score": 1.0, "steps": 2}
    assert [record["name"] for record in read_spans(task_log)] == ["second_attempt"]
    (task_record,) = experiment.read_task_records()
    assert task_record["status"] == "OK"
    assert (task_record["score"], task_record["steps"]) == (1.0, 2)


def test_read_task_records_of_new_experiment(experiment: ExperimentLog) -> None:
    """Return no records before any task has run."""
    assert experiment.read_task_records() == []


def chat_completion(content: str, usage: CompletionUsage | None) -> ChatCompletion:
    """Build a finished chat completion with optional token usage.

    Args:
        content: Assistant message text.
        usage: Token usage reported by the endpoint, or None when it reports none.

    Returns:
        Chat completion of the served `qwen3-vl` model.
    """
    return ChatCompletion.model_validate(
        {
            "id": "completion",
            "object": "chat.completion",
            "created": 0,
            "model": "qwen3-vl",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": content},
                }
            ],
            "usage": usage,
        }
    )


def encode_png(size: tuple[int, int]) -> bytes:
    """Encode a white PNG of the given size.

    Args:
        size: Width and height in pixels.

    Returns:
        PNG bytes.
    """
    buffer = BytesIO()
    PILImage.new("RGB", size, color="white").save(buffer, format="PNG")
    return buffer.getvalue()


def append_request(
    task_log: TaskLog,
    role: str,
    seconds: tuple[float, float],
    status: str = "OK",
    usage: dict | None = None,
) -> None:
    """Append a model request span with fixed timestamps to a task.

    Args:
        task_log: Log of the task that receives the span.
        role: Request role attribute.
        seconds: Start and end of the request in seconds after `START`.
        status: Span status, `OK` or `ERROR`.
        usage: Token usage of the recorded response, or None when it reports none.
    """
    start, end = (START + dt.timedelta(seconds=offset) for offset in seconds)
    task_log.append_span(
        {
            "span_id": f"{role}-{seconds[0]}",
            "parent_id": None,
            "name": "chat_completion",
            "span_type": SpanType.CHAT_MODEL,
            "status": status,
            "start_time": start.isoformat(),
            "end_time": end.isoformat(),
            "attributes": {"role": role},
            "inputs": {"model": "flux2-klein" if role == "cuwm_image" else "qwen3-vl"},
            "outputs": {"usage": usage} if status == "OK" else None,
        }
    )


def read_task_record(task_log: TaskLog) -> dict:
    """Read the `task.json` record of a finished task.

    Args:
        task_log: Log of the finished task.

    Returns:
        Task record.
    """
    return json.loads((task_log.directory / "task.json").read_text(encoding="utf-8"))


def test_model_clients_record_role_model_and_token_usage(
    experiment: ExperimentLog, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Record the role of every model request beside its served model, timing, and usage."""
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:1/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("IMAGE_BASE_URL", "http://127.0.0.1:1/v1")
    monkeypatch.setenv("IMAGE_API_KEY", "test-key")
    screenshot = encode_png((16, 16))
    usage = CompletionUsage(prompt_tokens=120, completion_tokens=30, total_tokens=150)
    policy_client = MagicMock()
    policy_client.chat.completions.create.return_value = chat_completion("[]", usage)
    world_model_text = OpenAITextModel(model="cuwm-textual-lora")
    belief_tracker = build_belief_tracker({"mode": "freeform", "model": "qwen3-vl"})
    image_model = VLLMOmniImageModel(model="flux2-klein")
    image_response = ImagesResponse(
        created=0, data=[Image(b64_json=base64.b64encode(screenshot).decode("ascii"))]
    )
    with experiment.start_task("chrome", "task-1") as task_log:
        request_chat_completion(
            policy_client, [], model="qwen3-vl", max_tokens=8, temperature=0.0, top_p=0.9
        )
        for text_model in (world_model_text, belief_tracker._text_model):
            assert isinstance(text_model, OpenAITextModel)
            text_model.client = MagicMock()
            text_model.client.chat.completions.create.return_value = chat_completion(
                "The menu opens.", None
            )
        world_model_text.generate(screenshot, "Predict", system_prompt="")
        belief_tracker.initialize(screenshot, "Open the menu.")
        image_model.client = MagicMock()
        image_model.client.images.edit.return_value = image_response
        image_model.generate(screenshot, "Open the menu.")
    spans = read_spans(task_log)
    assert [record["attributes"] for record in spans] == [
        {"role": "policy"},
        {"role": "cuwm_text"},
        {"role": "belief"},
        {"role": "cuwm_image"},
    ]
    requests = read_model_requests([task_log.directory / "spans.jsonl"])
    assert requests.select("model", "role", "prompt_tokens", "completion_tokens").rows() == [
        ("qwen3-vl", "policy", 120, 30),
        ("cuwm-textual-lora", "cuwm_text", None, None),
        ("qwen3-vl", "belief", None, None),
        ("flux2-klein", "cuwm_image", None, None),
    ]
    assert (requests["seconds"] >= 0).all()
    assert read_task_record(task_log)["model_usage"]["requests"] == 4


def test_non_model_spans_carry_no_role(experiment: ExperimentLog) -> None:
    """Keep environment and agent spans out of the model request aggregates."""
    with (
        experiment.start_task("chrome", "task-1") as task_log,
        span("predict", SpanType.AGENT, attributes={"kind": "agent"}),
    ):
        pass
    assert read_spans(task_log)[0]["attributes"] == {"kind": "agent"}
    assert read_task_record(task_log)["model_usage"] == {
        "requests": 0,
        "failed_requests": 0,
        "requests_with_usage": 0,
        "request_seconds": 0.0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "by_model": [],
        "by_role": [],
    }


def test_task_record_aggregates_requests_by_model_and_role(experiment: ExperimentLog) -> None:
    """Count requests, seconds, and tokens of one task in total, per model, and per role."""
    with experiment.start_task("chrome", "task-1") as task_log:
        append_request(
            task_log, "policy", (0, 2), usage={"prompt_tokens": 100, "completion_tokens": 10}
        )
        append_request(
            task_log, "belief", (2, 3), usage={"prompt_tokens": 50, "completion_tokens": 5}
        )
        append_request(
            task_log, "cuwm_image", (3, 7), usage={"input_tokens": 7, "output_tokens": 1}
        )
        append_request(task_log, "policy", (7, 7.5), status="ERROR")
    usage = read_task_record(task_log)["model_usage"]
    assert {key: value for key, value in usage.items() if not key.startswith("by_")} == {
        "requests": 4,
        "failed_requests": 1,
        "requests_with_usage": 3,
        "request_seconds": 7.5,
        "prompt_tokens": 157,
        "completion_tokens": 16,
        "total_tokens": 173,
    }
    assert [(row["model"], row["requests"], row["total_tokens"]) for row in usage["by_model"]] == [
        ("flux2-klein", 1, 8),
        ("qwen3-vl", 3, 165),
    ]
    assert [(row["role"], row["requests"], row["request_seconds"]) for row in usage["by_role"]] == [
        ("belief", 1, 1.0),
        ("cuwm_image", 1, 4.0),
        ("policy", 2, 2.5),
    ]


def test_summary_aggregates_the_run_and_estimates_gpu_cost(experiment: ExperimentLog) -> None:
    """Sum every task's requests and price the union of request intervals per instance."""
    with experiment.start_task("chrome", "task-1") as task_log:
        append_request(
            task_log, "policy", (0, 10), usage={"prompt_tokens": 10, "completion_tokens": 1}
        )
        append_request(task_log, "cuwm_image", (0, 4))
    with experiment.start_task("os", "task-2") as task_log:
        append_request(
            task_log, "belief", (5, 12), usage={"prompt_tokens": 20, "completion_tokens": 2}
        )
        append_request(task_log, "cuwm_text", (20, 21))
        append_request(task_log, "policy", (30, 90), status="ERROR")
    experiment.write_summary({}, [], MODAL_DEPLOYMENT | {"gpu_hourly_usd": 3.6})
    summary = json.loads((experiment.root / "summary.json").read_text(encoding="utf-8"))
    assert summary["model_usage"]["requests"] == 5
    assert summary["model_usage"]["request_seconds"] == 82.0
    assert summary["model_usage"]["total_tokens"] == 33
    gpu_usage = summary["gpu_usage"]
    assert gpu_usage["basis"] == "busy_seconds"
    assert gpu_usage["is_lower_bound"] is True
    assert gpu_usage["gpu_hourly_usd"] == 3.6
    assert gpu_usage["instances"] == [
        {
            "instance": "vlm",
            "gpu": "L40S",
            "requests": 3,
            "request_seconds": 18.0,
            "busy_seconds": 13.0,
            "estimated_cost_usd": pytest.approx(0.013),
        },
        {
            "instance": "diffusion",
            "gpu": "L40S",
            "requests": 1,
            "request_seconds": 4.0,
            "busy_seconds": 4.0,
            "estimated_cost_usd": pytest.approx(0.004),
        },
    ]
    assert gpu_usage["estimated_cost_usd"] == pytest.approx(0.017)


def test_gpu_usage_without_rate_reports_no_cost(experiment: ExperimentLog) -> None:
    """Report busy time but never a dollar figure when no hourly rate is configured."""
    with experiment.start_task("chrome", "task-1") as task_log:
        append_request(task_log, "policy", (0, 3))
    requests = read_model_requests(experiment.root.glob("tasks/*/spans.jsonl"))
    gpu_usage = estimate_gpu_usage(requests, MODAL_DEPLOYMENT)
    assert "gpu_hourly_usd" not in gpu_usage
    assert "estimated_cost_usd" not in gpu_usage
    assert [(row["instance"], row["busy_seconds"]) for row in gpu_usage["instances"]] == [
        ("vlm", 3.0),
        ("diffusion", 0.0),
    ]
    assert all("estimated_cost_usd" not in row for row in gpu_usage["instances"])


def test_shared_instance_counts_concurrent_models_once(experiment: ExperimentLog) -> None:
    """Merge the requests of both servers when one machine serves every model."""
    with experiment.start_task("chrome", "task-1") as task_log:
        append_request(task_log, "policy", (0, 10))
        append_request(task_log, "cuwm_image", (5, 15))
    requests = read_model_requests(experiment.root.glob("tasks/*/spans.jsonl"))
    deployment = {
        "backend": "vastai",
        "gpu_hourly_usd": 0.72,
        "servers": {
            name: server | {"instance": "vastai", "gpu": "RTX_PRO_6000_WS"}
            for name, server in MODAL_SERVERS.items()
        },
    }
    gpu_usage = estimate_gpu_usage(requests, deployment)
    [instance] = gpu_usage["instances"]
    assert (instance["instance"], instance["busy_seconds"]) == ("vastai", 15.0)
    assert gpu_usage["estimated_cost_usd"] == pytest.approx(0.003)


def test_summary_without_deployment_omits_gpu_usage(experiment: ExperimentLog) -> None:
    """Aggregate requests without estimating GPU time for an unknown deployment."""
    with experiment.start_task("chrome", "task-1") as task_log:
        append_request(task_log, "policy", (0, 1))
    experiment.write_summary({}, [])
    summary = json.loads((experiment.root / "summary.json").read_text(encoding="utf-8"))
    assert summary["model_usage"]["requests"] == 1
    assert "gpu_usage" not in summary


def test_rerun_task_replaces_its_earlier_requests(experiment: ExperimentLog) -> None:
    """Count only the latest attempt of a resumed task in task.json and summary.json."""
    with (
        pytest.raises(RuntimeError, match="VM failed"),
        experiment.start_task("chrome", "task-1") as task_log,
    ):
        append_request(
            task_log, "policy", (0, 30), usage={"prompt_tokens": 9, "completion_tokens": 9}
        )
        append_request(task_log, "policy", (30, 60), status="ERROR")
        raise RuntimeError("VM failed to become ready")
    with experiment.start_task("chrome", "task-1") as task_log:
        append_request(
            task_log, "policy", (100, 102), usage={"prompt_tokens": 4, "completion_tokens": 1}
        )
    experiment.write_summary({}, [], MODAL_DEPLOYMENT | {"gpu_hourly_usd": 1.0})
    summary = json.loads((experiment.root / "summary.json").read_text(encoding="utf-8"))
    for usage in (read_task_record(task_log)["model_usage"], summary["model_usage"]):
        assert (usage["requests"], usage["request_seconds"], usage["total_tokens"]) == (1, 2.0, 5)
    assert summary["gpu_usage"]["instances"][0]["busy_seconds"] == 2.0
