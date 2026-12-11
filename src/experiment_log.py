import base64
import datetime as dt
import hashlib
import json
import traceback
import uuid
from collections.abc import Generator, Iterable
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

import polars as pl
from pydantic import BaseModel

MODEL_REQUEST_SCHEMA = {
    "task_id": pl.String,
    "model": pl.String,
    "role": pl.String,
    "status": pl.String,
    "start_time": pl.String,
    "end_time": pl.String,
    "prompt_tokens": pl.Int64,
    "completion_tokens": pl.Int64,
}


def write_json(path: Path, value: object) -> None:
    """Write a value as indented UTF-8 JSON, converting unsupported values to strings.

    Args:
        path: Destination file.
        value: JSON-compatible value to write.
    """
    path.write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")


def format_timestamp() -> str:
    """Return the current UTC time in ISO 8601 format.

    Returns:
        Current UTC timestamp.
    """
    return dt.datetime.now(dt.UTC).isoformat()


def format_error(error: BaseException) -> str:
    """Format an exception with its traceback.

    Args:
        error: Exception to format.

    Returns:
        Traceback text ending with the exception message.
    """
    return "".join(traceback.format_exception(error))


class ExperimentLog:
    """Directory of one benchmark experiment with per-task records and deduplicated images.

    The directory contains `experiment.json`, `summary.json`, `images/{sha256}.png`, and
    `tasks/{task_id}/` with `task.json`, `spans.jsonl`, and the task recording.

    Attributes:
        root: Experiment directory.

    Args:
        root: Experiment directory, created on first write.
    """

    def __init__(self, root: Path) -> None:
        self.root = root

    def write_metadata(self, metadata: dict) -> None:
        """Write the experiment metadata to `experiment.json`.

        Args:
            metadata: Experiment name, creation time, tags, settings, and agent configuration.
        """
        self.root.mkdir(parents=True, exist_ok=True)
        write_json(self.root / "experiment.json", metadata)

    def write_summary(
        self, metrics: dict, task_results: list[dict], inference: dict | None = None
    ) -> None:
        """Write aggregate metrics, per-task results, and model usage to `summary.json`.

        Model usage aggregates the model request spans of every task in the experiment. With
        an inference deployment, the summary also reports the GPU busy time of each serving
        instance and, when the deployment has an hourly rate, an estimated GPU cost.

        Args:
            metrics: Metric names mapped to their values.
            task_results: One result record per completed task.
            inference: Inference deployment recorded in `experiment.json`, or None when it is
                unknown.
        """
        self.root.mkdir(parents=True, exist_ok=True)
        requests = read_model_requests(self.root.glob("tasks/*/spans.jsonl"))
        summary = {
            "metrics": metrics,
            "task_results": task_results,
            "model_usage": summarize_model_requests(requests),
        }
        if inference is not None:
            summary["gpu_usage"] = estimate_gpu_usage(requests, inference)
        write_json(self.root / "summary.json", summary)

    def read_task_records(self) -> list[dict]:
        """Read the `task.json` record of every task that has finished, successfully or not.

        Returns:
            Task records with domain, task ID, status, timestamps, and the task result.
        """
        return [
            json.loads(path.read_text(encoding="utf-8"))
            for path in sorted(self.root.glob("tasks/*/task.json"))
        ]

    def store_image(self, content: bytes) -> str:
        """Store PNG bytes once under their SHA-256 digest, reusing an existing identical file.

        Args:
            content: PNG image bytes.

        Returns:
            Image path relative to the experiment directory.
        """
        relative_path = f"images/{hashlib.sha256(content).hexdigest()}.png"
        path = self.root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        with suppress(FileExistsError), path.open("xb") as image_file:
            image_file.write(content)
        return relative_path

    def serialize(self, value: object) -> object:
        """Convert a span value to JSON-compatible data, storing images as file references.

        Bytes and base64 image data URLs are stored as PNG images and replaced by
        `{"image": "images/{sha256}.png"}`. Pydantic models are dumped, containers are
        converted recursively, and other unsupported values become strings.

        Args:
            value: Span input or output value.

        Returns:
            JSON-compatible representation of the value.
        """
        match value:
            case bytes():
                return {"image": self.store_image(value)}
            case str() if value.startswith("data:image/") and ";base64," in value:
                return {"image": self.store_image(base64.b64decode(value.partition(",")[2]))}
            case BaseModel():
                return self.serialize(value.model_dump(mode="json"))
            case dict():
                return {str(key): self.serialize(item) for key, item in value.items()}
            case list() | tuple():
                return [self.serialize(item) for item in value]
            case None | bool() | int() | float() | str():
                return value
            case _:
                return str(value)

    @contextmanager
    def start_task(self, domain: str, task_id: str) -> Generator[TaskLog]:
        """Record one task in `tasks/{task_id}/` and make it the target of new spans.

        Starting a task discards the spans of an earlier attempt, so a rerun task is counted
        once. On exit, `task.json` stores the task status, timestamps, the assigned
        `TaskLog.result`, the model usage of the task's spans, and the traceback of an
        exception, which is propagated.

        Args:
            domain: OSWorld domain of the task.
            task_id: OSWorld task identifier.

        Yields:
            Log of the active task.
        """
        task_log = TaskLog(self, self.root / "tasks" / task_id)
        task_log.directory.mkdir(parents=True, exist_ok=True)
        (task_log.directory / "spans.jsonl").unlink(missing_ok=True)
        record: dict[str, object] = {
            "domain": domain,
            "task_id": task_id,
            "status": "OK",
            "started_at": format_timestamp(),
        }
        token = CURRENT_TASK.set(task_log)
        try:
            yield task_log
        except BaseException as error:
            record |= {"status": "ERROR", "error": format_error(error)}
            raise
        finally:
            CURRENT_TASK.reset(token)
            requests = read_model_requests(task_log.directory.glob("spans.jsonl"))
            record |= task_log.result | {
                "ended_at": format_timestamp(),
                "model_usage": summarize_model_requests(requests),
            }
            write_json(task_log.directory / "task.json", record)


@dataclass
class TaskLog:
    """Directory of one task within an experiment.

    Attributes:
        experiment: Experiment that stores the task and its images.
        directory: Task directory containing `task.json`, `spans.jsonl`, and the recording.
        result: Task outcome, such as score and steps, written to `task.json` on exit.
    """

    experiment: ExperimentLog
    directory: Path
    result: dict = field(default_factory=dict)

    def append_span(self, record: dict) -> None:
        """Serialize a finished span and append it as one line of `spans.jsonl`.

        Args:
            record: Span identifiers, timing, status, inputs, and outputs.
        """
        with (self.directory / "spans.jsonl").open("a", encoding="utf-8") as spans_file:
            spans_file.write(json.dumps(self.experiment.serialize(record)) + "\n")


class SpanType(StrEnum):
    """Categories of traced work, named after the common MLflow span types.

    `LLM` and `CHAT_MODEL` mark text and chat model requests, `AGENT` an agent decision,
    `TOOL` an environment or external tool call, `CHAIN` a group of nested spans,
    `RETRIEVER`, `EMBEDDING`, and `PARSER` the matching pipeline stages, and `UNKNOWN`
    work that fits no other category.
    """

    LLM = "LLM"
    CHAT_MODEL = "CHAT_MODEL"
    AGENT = "AGENT"
    TOOL = "TOOL"
    CHAIN = "CHAIN"
    RETRIEVER = "RETRIEVER"
    EMBEDDING = "EMBEDDING"
    PARSER = "PARSER"
    UNKNOWN = "UNKNOWN"


class ModelRole(StrEnum):
    """Purposes of model requests, recorded as the `role` attribute of their spans.

    `POLICY` marks agent action generation and selection, `CUWM_TEXT` and `CUWM_IMAGE` the
    textual and visual world-model stages, and `BELIEF` the belief tracker.
    """

    POLICY = "policy"
    CUWM_TEXT = "cuwm_text"
    CUWM_IMAGE = "cuwm_image"
    BELIEF = "belief"


@dataclass
class Span:
    """Unit of traced work whose inputs and outputs are recorded when it finishes.

    Attributes:
        name: Span name, such as `predict` or `step_1`.
        span_type: Category of the traced work.
        inputs: Values consumed by the work.
        outputs: Values produced by the work, assigned before the span finishes.
        attributes: Metadata describing the work, such as the `role` of a model request.
        parent_id: Identifier of the enclosing span, or None for a root span.
        span_id: Unique span identifier.
    """

    name: str
    span_type: SpanType
    inputs: object = None
    outputs: object = None
    attributes: dict = field(default_factory=dict)
    parent_id: str | None = None
    span_id: str = field(default_factory=lambda: uuid.uuid4().hex)


CURRENT_TASK: ContextVar[TaskLog | None] = ContextVar("current_task", default=None)
CURRENT_SPAN: ContextVar[str | None] = ContextVar("current_span", default=None)


@contextmanager
def span(
    name: str, span_type: SpanType, inputs: object = None, attributes: dict | None = None
) -> Generator[Span]:
    """Trace work nested in the current span and append it to the active task on exit.

    Outside an active task the span is yielded but not recorded. An exception is recorded
    with its traceback and propagated.

    Args:
        name: Span name.
        span_type: Category of the traced work.
        inputs: Values consumed by the work.
        attributes: Metadata describing the work; a model request names its `role`.

    Yields:
        Span whose `outputs` can be assigned before it finishes.
    """
    current_span = Span(
        name, span_type, inputs, attributes=attributes or {}, parent_id=CURRENT_SPAN.get()
    )
    task_log = CURRENT_TASK.get()
    record = {"status": "OK", "start_time": format_timestamp()}
    token = CURRENT_SPAN.set(current_span.span_id)
    try:
        yield current_span
    except BaseException as error:
        record |= {"status": "ERROR", "error": format_error(error)}
        raise
    finally:
        CURRENT_SPAN.reset(token)
        if task_log is not None:
            task_log.append_span(
                {
                    "span_id": current_span.span_id,
                    "parent_id": current_span.parent_id,
                    "name": current_span.name,
                    "span_type": current_span.span_type,
                    **record,
                    "end_time": format_timestamp(),
                    "attributes": current_span.attributes,
                    "inputs": current_span.inputs,
                    "outputs": current_span.outputs,
                }
            )


def read_token_usage(outputs: object) -> dict[str, int | None]:
    """Read prompt and completion token counts from a recorded model response.

    Chat completions report `prompt_tokens` and `completion_tokens`, and image responses
    `input_tokens` and `output_tokens`.

    Args:
        outputs: Serialized span outputs holding the response `usage`, if any.

    Returns:
        Mapping of `prompt_tokens` and `completion_tokens` to counts, or None when the
        response reports no usage.
    """
    usage = outputs.get("usage") if isinstance(outputs, dict) else None
    usage = usage if isinstance(usage, dict) else {}
    return {
        "prompt_tokens": usage.get("prompt_tokens", usage.get("input_tokens")),
        "completion_tokens": usage.get("completion_tokens", usage.get("output_tokens")),
    }


def read_model_requests(span_files: Iterable[Path]) -> pl.DataFrame:
    """Collect the model request spans, those with a `role` attribute, of task span files.

    The served model name comes from the request inputs, the token usage from the recorded
    response, and the wall-clock request time from the span timestamps.

    Args:
        span_files: `spans.jsonl` files, each in the directory named after its task.

    Returns:
        One row per request attempt with `task_id`, `model`, `role`, `status`, `start_time`
        and `end_time` as datetimes, `seconds`, `prompt_tokens`, and `completion_tokens`.
    """
    records = [
        (path.parent.name, json.loads(line))
        for path in span_files
        for line in path.read_text(encoding="utf-8").splitlines()
    ]
    rows = [
        {
            "task_id": task_id,
            "model": record["inputs"]["model"],
            "role": record["attributes"]["role"],
            "status": record["status"],
            "start_time": record["start_time"],
            "end_time": record["end_time"],
            **read_token_usage(record["outputs"]),
        }
        for task_id, record in records
        if "role" in record.get("attributes", {})
    ]
    return (
        pl.DataFrame(rows, schema=MODEL_REQUEST_SCHEMA)
        .with_columns(pl.col("start_time", "end_time").str.to_datetime(time_zone="UTC"))
        .with_columns(
            seconds=(pl.col("end_time") - pl.col("start_time")).dt.total_microseconds() / 1e6
        )
    )


def summarize_model_requests(requests: pl.DataFrame) -> dict:
    """Count model requests, their wall-clock seconds, and their tokens, in total and by group.

    Failed attempts count as requests. Token totals cover only requests whose response
    reported usage, counted by `requests_with_usage`.

    Args:
        requests: Model requests from `read_model_requests`.

    Returns:
        Totals `requests`, `failed_requests`, `requests_with_usage`, `request_seconds`,
        `prompt_tokens`, `completion_tokens`, and `total_tokens`, and the same totals per
        served model in `by_model` and per request role in `by_role`.
    """
    totals = [
        pl.len().alias("requests"),
        (pl.col("status") == "ERROR").sum().alias("failed_requests"),
        pl.col("prompt_tokens").is_not_null().sum().alias("requests_with_usage"),
        pl.col("seconds").sum().alias("request_seconds"),
        pl.col("prompt_tokens").sum(),
        pl.col("completion_tokens").sum(),
        pl.sum_horizontal("prompt_tokens", "completion_tokens").sum().alias("total_tokens"),
    ]
    return requests.select(totals).row(0, named=True) | {
        group: requests.group_by(column).agg(totals).sort(column).to_dicts()
        for group, column in (("by_model", "model"), ("by_role", "role"))
    }


def estimate_gpu_usage(requests: pl.DataFrame, inference: dict) -> dict:
    """Estimate the GPU time, and its cost when an hourly rate is set, of a deployment.

    The busy time of a serving instance is the union of the intervals of its successful
    requests, so concurrent requests from parallel environments are counted once. A
    request is assigned to the instance whose server lists its role. Idle, cold-start,
    and scale-down time are not observed, so busy time, and the cost derived from it, is a
    lower bound of the billed time.

    Args:
        requests: Model requests from `read_model_requests`.
        inference: Deployment with `backend`, optional `gpu_hourly_usd`, and `servers`
            mapping server names to their `instance`, `gpu`, and served `roles`.

    Returns:
        The `backend`, the estimate `basis`, and `instances` with each instance's `gpu`,
        `requests`, `request_seconds`, and `busy_seconds`; with a rate, also
        `gpu_hourly_usd`, and `estimated_cost_usd` per instance and in total.
    """
    servers = inference["servers"].values()
    roles = pl.DataFrame(
        [
            {"role": role, "instance": server["instance"]}
            for server in servers
            for role in server["roles"]
        ],
        schema={"role": pl.String, "instance": pl.String},
    )
    successful_requests = requests.filter(pl.col("status") == "OK").join(roles, on="role")
    busy_periods = (
        successful_requests.sort("instance", "start_time")
        .with_columns(
            busy_period=(
                pl.col("start_time") > pl.col("end_time").cum_max().shift().over("instance")
            )
            .fill_null(True)
            .cum_sum()
            .over("instance")
        )
        .group_by("instance", "busy_period")
        .agg(
            busy_seconds=(
                pl.col("end_time").max() - pl.col("start_time").min()
            ).dt.total_microseconds()
            / 1e6
        )
        .group_by("instance")
        .agg(pl.col("busy_seconds").sum())
    )
    instances = (
        pl.DataFrame(
            [{"instance": server["instance"], "gpu": server["gpu"]} for server in servers],
            schema={"instance": pl.String, "gpu": pl.String},
        )
        .unique("instance", maintain_order=True)
        .join(
            successful_requests.group_by("instance").agg(
                requests=pl.len(), request_seconds=pl.col("seconds").sum()
            ),
            on="instance",
            how="left",
        )
        .join(busy_periods, on="instance", how="left")
        .with_columns(pl.col("requests", "request_seconds", "busy_seconds").fill_null(0))
    )
    usage = {
        "backend": inference["backend"],
        "basis": "busy_seconds",
        "is_lower_bound": True,
        "description": (
            "Busy seconds are the union of successful request intervals per serving instance. "
            "Idle, cold-start, and scale-down time are not counted, so the GPU time and any "
            "cost estimate are lower bounds."
        ),
    }
    rate = inference.get("gpu_hourly_usd")
    if rate is None:
        return usage | {"instances": instances.to_dicts()}
    instances = instances.with_columns(estimated_cost_usd=pl.col("busy_seconds") / 3600 * rate)
    return usage | {
        "gpu_hourly_usd": rate,
        "instances": instances.to_dicts(),
        "estimated_cost_usd": instances["estimated_cost_usd"].sum(),
    }
