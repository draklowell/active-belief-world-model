import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import httpx
import pytest

from transition_eval.model_files import (
    ModelFile,
    build_aria2_command,
    find_incomplete_files,
    select_model_files,
)
from transition_eval.serving import (
    build_judge_command,
    build_qwen_command,
    build_server_environment,
    read_pid,
    start_server,
    stop_server,
    wait_until_ready,
)

VLLM = Path("/envs/vllm/bin/vllm")


def option_values(command: list[str], option: str) -> list[str]:
    start = command.index(option) + 1
    end = next(
        (index for index in range(start, len(command)) if command[index].startswith("--")),
        len(command),
    )
    return command[start:end]


def test_qwen_server_keeps_the_flags_of_the_e1_server_and_adds_two_adapters() -> None:
    command = build_qwen_command(
        VLLM, Path("/models/qwen"), {"t1": Path("/adapters/t1"), "t2": Path("/adapters/t2")}
    )

    assert command[:3] == [str(VLLM), "serve", "/models/qwen"]
    assert option_values(command, "--served-model-name") == ["qwen3-vl"]
    assert option_values(command, "--host") == ["127.0.0.1"]
    assert option_values(command, "--port") == ["8000"]
    assert option_values(command, "--max-model-len") == ["60000"]
    assert option_values(command, "--limit-mm-per-prompt") == ['{"image":6}']
    assert option_values(command, "--gpu-memory-utilization") == ["0.90"]
    assert option_values(command, "--max-num-seqs") == ["64"]
    assert option_values(command, "--seed") == ["2026"]
    assert "--enable-lora" in command
    assert option_values(command, "--max-lora-rank") == ["16"]
    assert option_values(command, "--max-loras") == ["2"]
    assert option_values(command, "--lora-modules") == ["t1=/adapters/t1", "t2=/adapters/t2"]
    assert "--revision" not in command


def test_judge_server_keeps_the_flags_of_the_e1_judge() -> None:
    command = build_judge_command(VLLM, Path("/models/mistral"))

    assert command[:3] == [str(VLLM), "serve", "/models/mistral"]
    assert option_values(command, "--tokenizer-mode") == ["mistral"]
    assert option_values(command, "--config-format") == ["mistral"]
    assert option_values(command, "--load-format") == ["mistral"]
    assert option_values(command, "--served-model-name") == ["judge"]
    assert option_values(command, "--port") == ["8001"]
    assert option_values(command, "--max-model-len") == ["8192"]
    assert option_values(command, "--limit-mm-per-prompt") == ['{"image":0}']
    assert option_values(command, "--gpu-memory-utilization") == ["0.90"]
    assert option_values(command, "--seed") == ["2026"]
    assert "--enable-lora" not in command


def test_server_environment_carries_the_key_but_not_the_project_python(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PYTHONPATH", "/repo/src")
    monkeypatch.setenv("VIRTUAL_ENV", "/envs/project")

    environment = build_server_environment(VLLM, "secret-key")

    assert environment["VLLM_API_KEY"] == "secret-key"
    assert environment["PATH"].startswith("/envs/vllm/bin")
    assert "PYTHONPATH" not in environment and "VIRTUAL_ENV" not in environment
    assert "secret-key" not in " ".join(build_qwen_command(VLLM, Path("/m"), {"t1": Path("/a")}))


def test_started_server_outlives_its_caller_and_stops_with_its_group(tmp_path: Path) -> None:
    pid_file = tmp_path / "state/qwen.pid"
    command = [sys.executable, "-c", "import time; time.sleep(60)"]

    pid = start_server(command, dict(os.environ), tmp_path / "logs/qwen.log", pid_file)

    assert read_pid(pid_file) == pid
    stop_server(pid_file, grace_seconds=10)
    assert read_pid(pid_file) is None
    assert not pid_file.exists()
    stop_server(pid_file)


def test_stop_escalates_when_the_server_ignores_sigterm(tmp_path: Path) -> None:
    pid_file = tmp_path / "judge.pid"
    code = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)"
    process = subprocess.Popen([sys.executable, "-c", code], start_new_session=True)
    pid_file.write_text(str(process.pid))
    time.sleep(0.5)

    stop_server(pid_file, grace_seconds=1)

    assert process.wait(timeout=10) == -signal.SIGKILL


def test_model_selection_drops_duplicate_shards_and_checks_sizes(tmp_path: Path) -> None:
    files = [
        ModelFile("consolidated.safetensors", 4, "a" * 64),
        ModelFile("model-00001-of-00010.safetensors", 9, "b" * 64),
        ModelFile("params.json", 2, None),
    ]

    selected = select_model_files(files, ["model-*.safetensors"])

    assert [file.name for file in selected] == ["consolidated.safetensors", "params.json"]
    (tmp_path / "consolidated.safetensors").write_bytes(b"1234")
    (tmp_path / "params.json").write_bytes(b"x")
    assert find_incomplete_files(tmp_path, selected) == ["params.json"]


def test_aria2_download_verifies_large_files_with_their_digest(tmp_path: Path) -> None:
    large = build_aria2_command(
        "mistralai/Model", "abc", ModelFile("consolidated.safetensors", 4, "f" * 64), tmp_path
    )
    small = build_aria2_command(
        "mistralai/Model", "abc", ModelFile("sub/params.json", 2, None), tmp_path
    )

    assert f"--checksum=sha-256={'f' * 64}" in large
    assert not any(argument.startswith("--checksum") for argument in small)
    assert (
        large[-1] == "https://huggingface.co/mistralai/Model/resolve/abc/consolidated.safetensors"
    )
    assert option_values(small, "--dir")[0] == str(tmp_path / "sub")
    assert option_values(small, "--out")[0] == "params.json"


class FakeVllmHandler(BaseHTTPRequestHandler):
    """Answers /health and an authenticated /v1/models like a vLLM server serving two models."""

    def do_GET(self) -> None:
        if self.path == "/health":
            self.reply(200, b"")
        elif self.headers.get("Authorization") == "Bearer session-key":
            models = [{"id": "qwen3-vl"}, {"id": "t1"}]
            self.reply(200, json.dumps({"data": models}).encode())
        else:
            self.reply(401, b"{}")

    def reply(self, status: int, body: bytes) -> None:
        self.send_response(status)
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        pass


@pytest.fixture
def fake_server() -> Iterator[int]:
    server = HTTPServer(("127.0.0.1", 0), FakeVllmHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server.server_address[1]
    server.shutdown()


def test_ready_server_lists_every_expected_name(fake_server: int, tmp_path: Path) -> None:
    served = wait_until_ready(
        os.getpid(), fake_server, "session-key", {"qwen3-vl", "t1"}, tmp_path / "log", 10
    )

    assert served == ["qwen3-vl", "t1"]


def test_server_without_an_adapter_is_reported_by_name(fake_server: int, tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match=r"does not serve \['t2'\]"):
        wait_until_ready(
            os.getpid(), fake_server, "session-key", {"qwen3-vl", "t1", "t2"}, tmp_path / "log", 10
        )


def test_wrong_session_key_is_an_error_not_a_wait(fake_server: int, tmp_path: Path) -> None:
    with pytest.raises(httpx.HTTPStatusError):
        wait_until_ready(os.getpid(), fake_server, "other-key", {"t1"}, tmp_path / "log", 10)


def test_server_that_exited_during_startup_shows_the_log_tail(tmp_path: Path) -> None:
    log = tmp_path / "vllm.log"
    log.write_text("loading\nValueError: LoRA rank 32 is greater than max_lora_rank 16\n")
    process = subprocess.Popen([sys.executable, "-c", "pass"])
    process.wait()

    with pytest.raises(RuntimeError, match="LoRA rank 32"):
        wait_until_ready(process.pid, 9, "session-key", {"t1"}, log, 10)


def test_startup_detects_an_exited_child_before_it_is_reaped(tmp_path: Path) -> None:
    log = tmp_path / "vllm.log"
    log.write_text("RuntimeError: Ninja build failed\n")
    with subprocess.Popen([sys.executable, "-c", "raise SystemExit(1)"]) as process:
        os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOWAIT)
        with pytest.raises(RuntimeError, match="Ninja build failed"):
            wait_until_ready(process.pid, 9, "session-key", {"t1"}, log, 1)
        assert process.wait() == 1
