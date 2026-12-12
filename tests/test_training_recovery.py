import json
from pathlib import Path

import pytest
import torch

from training.config import OutputSettings
from training.persistence import (
    latest_artifacts,
    publish_checkpoint,
    publish_run_artifacts,
    restore_run,
)
from training.runtime import estimate_budget, require_cuda


def output_settings(tmp_path: Path) -> OutputSettings:
    """Configure isolated local and persistent run directories."""
    return OutputSettings(
        output_dir=tmp_path / "local", persistent_dir=tmp_path / "drive", run_name="example"
    )


def test_restore_ignores_corrupted_and_unpublished_checkpoints(tmp_path: Path) -> None:
    """Restore the last complete checkpoint after a failed sync."""
    output = output_settings(tmp_path)
    run = output.output_dir / output.run_name
    for step in (10, 20):
        checkpoint = run / "checkpoints" / f"checkpoint-{step}"
        checkpoint.mkdir(parents=True)
        (run / "run.json").write_text(json.dumps({"stage": "textual"}))
        for name in ("adapter_model.safetensors", "optimizer.pt", "checkpoint_complete.json"):
            (checkpoint / name).write_text(str(step))
        publish_checkpoint(run, checkpoint, output)

    remote = tmp_path / "drive/example/checkpoints"
    (remote / "checkpoint-20/optimizer.pt").write_text("corrupt")
    (remote / "checkpoint-30").mkdir()
    fresh = output.model_copy(update={"output_dir": tmp_path / "fresh"})
    restore_run(fresh)

    recovered = fresh.output_dir / fresh.run_name
    assert (recovered / "checkpoints/checkpoint-10/optimizer.pt").read_text() == "10"
    assert not (recovered / "checkpoints/checkpoint-20").exists()


def test_publish_adapter_as_a_complete_snapshot(tmp_path: Path) -> None:
    """Save both adapter variants and their run metadata to persistent storage."""
    output = output_settings(tmp_path)
    run = output.output_dir / output.run_name
    for name in ("adapter", "best_adapter"):
        adapter = run / name
        adapter.mkdir(parents=True)
        (adapter / "adapter_config.json").write_text("{}")
        (adapter / "adapter_model.safetensors").write_bytes(b"adapter")
    (run / "run.json").write_text("{}")
    publish_run_artifacts(run, output)
    published = latest_artifacts(tmp_path / "drive/example")
    assert (published / "best_adapter/adapter_model.safetensors").is_file()


def test_restore_recovers_an_incomplete_local_run(tmp_path: Path) -> None:
    """Replace a partial local checkpoint with the verified persistent copy."""
    output = output_settings(tmp_path)
    run = output.output_dir / output.run_name
    checkpoint = run / "checkpoints/checkpoint-10"
    checkpoint.mkdir(parents=True)
    (run / "run.json").write_text('{"created_at": "run-a"}')
    (checkpoint / "checkpoint_complete.json").write_text("{}")
    publish_checkpoint(run, checkpoint, output)
    (checkpoint / "checkpoint_complete.json").unlink()

    restore_run(output)
    assert (checkpoint / "checkpoint_complete.json").is_file()


def test_cuda_preflight_rejects_cpu_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail with an actionable error when CUDA is unavailable."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA"):
        require_cuda("bf16")


def test_cuda_preflight_runs_backward_inside_no_grad(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run a real autograd probe on CPU while mocking CUDA availability and metadata."""
    probe = torch.ones((16, 16), requires_grad=True)
    monkeypatch.setattr(torch, "ones", lambda *args, **kwargs: probe)
    monkeypatch.setattr(torch.version, "cuda", "12.8")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *, including_emulation: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (8, 9))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "Test L4")
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (1024, 2048))
    monkeypatch.setattr("training.runtime.shutil.which", lambda name: None)

    with torch.no_grad():
        capabilities = require_cuda("fp32")
        assert not torch.is_grad_enabled()

    assert capabilities["gpu"] == "Test L4"
    assert probe.grad is not None and torch.isfinite(probe.grad).all()


def test_budget_includes_overhead_and_reserve() -> None:
    """Estimate compute use from measured steps and an explicit hourly rate."""
    budget = estimate_budget(120, 15.0, 600.0, 20.0, 0.2)
    assert budget["runtime_hours"] == pytest.approx(2 / 3)
    assert budget["reserved_compute_units"] == pytest.approx(16)
