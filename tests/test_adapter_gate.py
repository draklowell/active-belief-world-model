import asyncio
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from transition_eval.adapter_gate import (
    find_adapter_problems,
    find_gate_problems,
    resolve_adapter_directory,
    run_gate,
)
from transition_eval.endpoint import ChatEndpoint, Completion

BASE_TEXT = "The menu opens."


def completed(text: str, prompt_tokens: int = 2788, finish_reason: str = "stop") -> Completion:
    return Completion(text, finish_reason, prompt_tokens, 12)


class FakeEndpoint(ChatEndpoint):
    """Endpoint answering with a fixed completion or error, and listing fixed models."""

    def __init__(self, outcome: Completion | Exception, listed: list[str]) -> None:
        self.outcome = outcome
        self.client = SimpleNamespace(models=SimpleNamespace(list=self.list_models))
        self.listed = listed

    async def list_models(self) -> SimpleNamespace:
        return SimpleNamespace(data=[SimpleNamespace(id=name) for name in self.listed])

    async def complete(self, messages: list[dict]) -> Completion:
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


def write_adapter(directory: Path, rank: int = 16, weights: bytes = b"weights") -> Path:
    directory.mkdir(parents=True)
    (directory / "adapter_config.json").write_text(json.dumps({"r": rank}))
    (directory / "adapter_model.safetensors").write_bytes(weights)
    return directory


def test_adapter_directory_must_hold_both_files(tmp_path: Path) -> None:
    directory = tmp_path / "t1"
    directory.mkdir()
    (directory / "adapter_config.json").write_text("{}")

    assert find_adapter_problems("t1", directory, 16, None) == [
        f"t1: {directory} lacks adapter_model.safetensors."
    ]


def test_adapter_rank_and_weights_digest_are_checked(tmp_path: Path) -> None:
    directory = write_adapter(tmp_path / "t2", rank=32)
    digest = hashlib.sha256(b"weights").hexdigest()

    assert find_adapter_problems("t2", directory, 16, digest) == [
        "t2: adapter rank is 32, the server is started for 16."
    ]
    assert find_adapter_problems("t2", write_adapter(tmp_path / "ok"), 16, digest) == []
    assert "do not match" in find_adapter_problems("t2", tmp_path / "ok", 16, "0" * 64)[0]


def test_latest_snapshot_best_adapter_is_resolved(tmp_path: Path) -> None:
    run = tmp_path / "textual-cuwm-r16"
    write_adapter(run / "artifacts/1797032726-aaa/best_adapter")
    latest = write_adapter(run / "artifacts/1797032956-bbb/best_adapter")

    assert resolve_adapter_directory(run) == latest
    assert resolve_adapter_directory(latest) == latest
    direct = write_adapter(tmp_path / "direct/best_adapter")
    assert resolve_adapter_directory(tmp_path / "direct") == direct
    assert resolve_adapter_directory(tmp_path / "empty") == tmp_path / "empty"


def test_gate_passes_when_adapters_differ_from_the_base_model() -> None:
    completions = {
        "qwen3-vl": completed(BASE_TEXT),
        "t1": completed("The File menu opens below the bar."),
        "t2": completed("A menu opens."),
    }

    assert find_gate_problems("qwen3-vl", ["t1", "t2"], ["qwen3-vl", "t1", "t2"], completions) == []


def test_gate_fails_for_an_unlisted_adapter_and_for_text_equal_to_the_base() -> None:
    completions = {
        "qwen3-vl": completed(BASE_TEXT),
        "t1": completed(BASE_TEXT),
        "t2": completed("A menu opens."),
    }

    problems = find_gate_problems("qwen3-vl", ["t1", "t2"], ["qwen3-vl", "t2"], completions)

    assert problems == [
        "t1 is not listed by /v1/models (qwen3-vl, t2).",
        "t1 produced exactly the text of qwen3-vl; it is not applied.",
    ]


@pytest.mark.parametrize(
    ("adapter", "expected"),
    [
        (completed(""), "t1 returned an empty completion."),
        (completed("Cut", finish_reason="length"), "t1 stopped at the token limit."),
        (completed("Other text", prompt_tokens=2000), "t1 counted 2000 prompt tokens"),
    ],
)
def test_gate_fails_for_empty_truncated_or_differently_tokenized_output(
    adapter: Completion, expected: str
) -> None:
    completions = {"qwen3-vl": completed(BASE_TEXT), "t1": adapter}

    problems = find_gate_problems("qwen3-vl", ["t1"], ["qwen3-vl", "t1"], completions)

    assert len(problems) == 1
    assert problems[0].startswith(expected)


def test_gate_report_records_a_request_that_raises() -> None:
    listed = ["qwen3-vl", "t2"]
    endpoints = {
        "qwen3-vl": FakeEndpoint(completed(BASE_TEXT), listed),
        "t1": FakeEndpoint(RuntimeError("model t1 does not exist"), listed),
        "t2": FakeEndpoint(completed("A menu opens."), listed),
    }

    report = asyncio.run(run_gate(endpoints, "qwen3-vl", [{"role": "user", "content": []}]))

    assert report["is_passed"] is False
    assert report["problems"][0] == "t1 request failed: RuntimeError('model t1 does not exist')"
    assert "t1 is not listed by /v1/models (qwen3-vl, t2)." in report["problems"]
    assert set(report["completions"]) == {"qwen3-vl", "t2"}


def test_gate_report_passes_with_both_adapters_applied() -> None:
    listed = ["qwen3-vl", "t1", "t2"]
    endpoints = {
        "qwen3-vl": FakeEndpoint(completed(BASE_TEXT), listed),
        "t1": FakeEndpoint(completed("The File menu opens."), listed),
        "t2": FakeEndpoint(completed("A menu opens."), listed),
    }

    report = asyncio.run(run_gate(endpoints, "qwen3-vl", []))

    assert report["is_passed"] is True
    assert report["problems"] == []
    assert (
        report["completions"]["t1"]["text_sha256"]
        == hashlib.sha256(b"The File menu opens.").hexdigest()
    )
