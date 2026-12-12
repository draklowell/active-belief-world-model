import importlib
import importlib.util
import json
import math
import shutil
import subprocess
import time
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile

import psutil
import torch

from experiment_log import write_json
from training.config import TextualTrainingConfig, VisualTrainingConfig
from training.runs import append_metrics


def require_cuda(precision: str, attention: str = "sdpa", quantization: str = "none") -> dict:
    """Verify the requested CUDA execution path and return GPU and host capabilities."""
    if not torch.cuda.is_available() or torch.version.cuda is None:
        raise RuntimeError("CUDA is unavailable. Select a GPU and install a CUDA PyTorch wheel.")
    supports_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    supports_fp16 = torch.cuda.get_device_capability() >= (5, 3)
    if precision == "bf16" and not supports_bf16:
        raise RuntimeError("This GPU lacks native BF16. Choose a supported FP16 configuration.")
    if precision == "fp16" and not supports_fp16:
        raise RuntimeError("This GPU lacks FP16 support for the selected training configuration.")
    if attention == "flash_attention_2" and importlib.util.find_spec("flash_attn") is None:
        raise RuntimeError(
            "FlashAttention 2 is unavailable. Select SDPA for the Colab environment."
        )
    if quantization == "nf4":
        bitsandbytes = importlib.import_module("bitsandbytes")

        dtype = torch.bfloat16 if precision == "bf16" else torch.float16
        layer = bitsandbytes.nn.Linear4bit(64, 64, compute_dtype=dtype, quant_type="nf4").cuda()
        layer(torch.ones((1, 64), device="cuda", dtype=dtype))
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[precision]
    with torch.enable_grad():
        probe = torch.ones((16, 16), dtype=dtype, device="cuda", requires_grad=True)
        probe_value = (probe @ probe).mean()
        probe_value.backward()
    if not bool(torch.isfinite(probe_value)):
        raise RuntimeError("CUDA execution returned a nonfinite value.")
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    driver = (
        subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.splitlines()
        if shutil.which("nvidia-smi")
        else []
    )
    return {
        "gpu": torch.cuda.get_device_name(),
        "free_vram_bytes": free,
        "total_vram_bytes": total,
        "compute_capability": list(torch.cuda.get_device_capability()),
        "cuda": torch.version.cuda,
        "driver": driver[0] if driver else None,
        "torch": torch.__version__,
        "bf16": supports_bf16,
        "fp16": supports_fp16,
        "attention": {
            "sdpa": torch.backends.cuda.is_built(),
            "sdpa_flash": torch.backends.cuda.is_flash_attention_available(),
            "flash_attention_2": importlib.util.find_spec("flash_attn") is not None,
        },
        "cpu_ram_bytes": psutil.virtual_memory().total,
        "disk_free_bytes": shutil.disk_usage(Path.cwd()).free,
    }


def check_persistent_storage(directory: Path | None) -> dict:
    """Check that the requested persistent storage is present and writable."""
    if directory is None:
        return {"path": None, "writable": False}
    drive = Path("/content/drive")
    if directory.is_relative_to(drive) and not drive.is_mount():
        raise RuntimeError(f"Mount Google Drive before writing checkpoints to {directory}.")
    directory.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=directory) as probe:
        probe.write(b"cuwm")
        probe.flush()
    return {"path": str(directory), "writable": True}


def estimate_budget(
    steps: int,
    seconds_per_step: float,
    overhead_seconds: float,
    units_per_hour: float,
    reserve_fraction: float,
) -> dict[str, float]:
    """Estimate runtime and compute units from a measured steady-state profile."""
    inputs = (seconds_per_step, overhead_seconds, units_per_hour, reserve_fraction)
    if steps <= 0 or min(inputs) < 0 or not all(math.isfinite(item) for item in inputs):
        raise ValueError("Budget inputs must be finite and nonnegative with at least one step.")
    hours = (steps * seconds_per_step + overhead_seconds) / 3600
    units = hours * units_per_hour
    return {
        "runtime_hours": hours,
        "compute_units": units,
        "reserved_compute_units": units * (1 + reserve_fraction),
    }


class RunMonitor:
    """Per-run checkpoint timing and steady-state CUDA profiling."""

    def __init__(self, run_dir: Path, config: TextualTrainingConfig | VisualTrainingConfig) -> None:
        self.run_dir = run_dir
        self.config = config
        self.started = time.monotonic()
        self.step_started = self.started
        self.checkpoint_time = self.started
        self.microstep_started = self.started
        self.microstep_seconds: list[float] = []
        self.seconds_per_step: list[float] = []
        self.step_samples = 0
        self.measured_samples = 0
        self.steps = 0
        self.event_seconds: dict[str, float] = {}
        self.is_cuda = torch.cuda.is_available()
        if self.is_cuda:
            torch.cuda.reset_peak_memory_stats()

    def start_microstep(self) -> None:
        """Start timing a forward and backward pass."""
        if self.is_cuda:
            torch.cuda.synchronize()
        self.microstep_started = time.monotonic()

    def finish_microstep(self, samples: int) -> None:
        """Record the duration and sample count of a forward and backward pass."""
        if self.is_cuda:
            torch.cuda.synchronize()
        self.microstep_seconds.append(time.monotonic() - self.microstep_started)
        self.step_samples += samples

    def finish_step(self, global_step: int, values: dict | None = None) -> None:
        """Record an optimizer update and refresh the profiling summary."""
        if self.is_cuda:
            torch.cuda.synchronize()
        now = time.monotonic()
        elapsed = now - self.step_started
        micro_seconds = sum(self.microstep_seconds)
        self.steps += 1
        if self.steps > self.config.runtime.profile_warmup_steps:
            self.seconds_per_step.append(elapsed)
            self.measured_samples += self.step_samples
        step = {
            "step": global_step,
            "step_seconds": elapsed,
            "mean_microstep_seconds": mean(self.microstep_seconds) if self.microstep_seconds else 0,
            "samples": self.step_samples,
            "samples_per_second": self.step_samples / elapsed if elapsed else 0,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated() if self.is_cuda else 0,
            "peak_reserved_bytes": torch.cuda.max_memory_reserved() if self.is_cuda else 0,
        } | (values or {})
        append_metrics(self.run_dir / "profile.jsonl", step)
        seconds = sum(self.seconds_per_step)
        write_json(
            self.run_dir / "summary.json",
            {
                "runtime_seconds": now - self.started,
                "profiled_steps": len(self.seconds_per_step),
                "seconds_per_step": mean(self.seconds_per_step) if seconds else None,
                "steady_samples_per_second": self.measured_samples / seconds if seconds else None,
                "optimizer_and_input_seconds": max(0.0, elapsed - micro_seconds),
                "overheads_seconds": self.event_seconds,
                "colab_units_per_hour": self.config.runtime.colab_units_per_hour,
                "estimated_consumed_units": (
                    (now - self.started) / 3600 * self.config.runtime.colab_units_per_hour
                    if self.config.runtime.colab_units_per_hour is not None
                    else None
                ),
            }
            | step,
        )
        self.step_started = now
        self.step_samples = 0
        self.microstep_seconds.clear()

    def should_stop(self) -> bool:
        """Return whether the configured wall-clock training limit has elapsed."""
        limit = self.config.runtime.max_runtime_seconds
        return limit is not None and time.monotonic() - self.started >= limit

    def should_checkpoint(self) -> bool:
        """Return whether the wall-clock checkpoint interval elapsed."""
        interval = self.config.output.checkpoint_interval_seconds
        return interval is not None and time.monotonic() - self.checkpoint_time >= interval

    def mark_checkpoint(self) -> None:
        """Restart checkpoint cadence after a completed save."""
        self.checkpoint_time = time.monotonic()
        self.step_started = self.checkpoint_time

    def record_event(self, name: str, seconds: float) -> None:
        """Record the duration of a setup, validation, or storage operation."""
        self.event_seconds[name] = self.event_seconds.get(name, 0.0) + seconds
        append_metrics(self.run_dir / "profile.jsonl", {"event": name, "seconds": seconds})
        summary = self.run_dir / "summary.json"
        if summary.is_file():
            values = json.loads(summary.read_text())
            values["overheads_seconds"] = self.event_seconds
            values["runtime_seconds"] = time.monotonic() - self.started
            if self.config.runtime.colab_units_per_hour is not None:
                values["estimated_consumed_units"] = (
                    values["runtime_seconds"] / 3600 * self.config.runtime.colab_units_per_hour
                )
            write_json(summary, values)
        if name in {"validation", "checkpoint", "cache"}:
            self.step_started = time.monotonic()
