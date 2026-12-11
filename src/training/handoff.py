import json
import shutil
import tomllib
from pathlib import Path
from tempfile import TemporaryDirectory

import tomli_w

from experiment_log import write_json
from training.persistence import file_digests, latest_artifacts

POLICY_MODEL = "qwen3-vl"
TEXTUAL_ADAPTER = "cuwm-textual-lora"
VISUAL_MODEL = "flux2-klein-cuwm"
ADAPTER_NAMES = ("adapter", "best_adapter")


def export_stage(run_dir: Path, output: Path, stage: str) -> None:
    """Export final and best inference adapters with run provenance and checksums."""
    run = latest_artifacts(run_dir)
    metadata = json.loads((run / "run.json").read_text())
    if metadata["stage"] != stage:
        raise ValueError(f"Expected a {stage} run at {run}, found {metadata['stage']}.")
    model = metadata["config"]["model"]
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".export-", dir=output.parent) as temporary:
        package = Path(temporary) / stage
        package.mkdir()
        for name in ADAPTER_NAMES:
            adapter = run / name
            for file_name in ("adapter_model.safetensors", "adapter_config.json"):
                if not (adapter / file_name).is_file():
                    raise FileNotFoundError(f"Adapter file missing: {adapter / file_name}.")
            shutil.copytree(adapter, package / name)
        reference = metadata["base_model"]
        inference = {
            "model_id": model.get("inference_model_id", reference["model_id"]),
            "revision": model.get("inference_revision", reference["revision"]),
        }
        summary = run / "summary.json"
        write_json(
            package / "training_summary.json",
            {
                "stage": stage,
                "training_checkpoint": reference,
                "inference_checkpoint": inference,
                "architecture": (
                    "Qwen3VLForConditionalGeneration"
                    if stage == "textual"
                    else "Flux2KleinPipeline"
                ),
                "processor": inference,
                "config": metadata["config"],
                "dataset": metadata["dataset"],
                "environment": metadata["environment"],
                "profile": json.loads(summary.read_text()) if summary.is_file() else {},
                "serving_verification": "pending",
            },
        )
        for name in ("metrics.jsonl", "profile.jsonl"):
            if (run / name).is_file():
                shutil.copy2(run / name, package / name)
        for name in ("validation", "evaluation"):
            if (run / name).is_dir():
                shutil.copytree(run / name, package / name)
        write_checksums(package)
        package.rename(output)


def write_checksums(directory: Path) -> None:
    """Write reproducible SHA-256 checksums for an artifact tree."""
    lines = (
        f"{digest}  {name}\n"
        for name, digest in file_digests(directory).items()
        if name != "SHA256SUMS.txt"
    )
    (directory / "SHA256SUMS.txt").write_text("".join(lines), encoding="utf-8")


def verify_checksums(directory: Path) -> None:
    """Verify every file recorded by an export before assembling a handoff."""
    lines = (directory / "SHA256SUMS.txt").read_text().splitlines()
    expected = {name: digest for digest, name in (line.split("  ", 1) for line in lines)}
    actual = file_digests(directory)
    actual.pop("SHA256SUMS.txt")
    if actual != expected:
        raise ValueError(f"Artifact checksums do not match at {directory}.")


def serving_configs(
    package: Path, serve_root: Path, textual: dict, visual: dict, adapter_name: str
) -> None:
    """Generate opt-in server, CUWM and agent configurations.

    The textual adapter is registered at server startup and selected by its served name. The
    visual adapter is selected per request through `[image_model].lora_path`, because
    vLLM-Omni deactivates a startup adapter on the first request that names none.

    Args:
        package: Handoff directory receiving the generated TOML files.
        serve_root: Path of the handoff package inside the inference server.
        textual: Training summary of the textual export.
        visual: Training summary of the visual export.
        adapter_name: Adapter directory to serve, `adapter` or `best_adapter`.
    """
    server = tomllib.loads(Path("config/inference-server.toml").read_text())
    cuwm = tomllib.loads(Path("config/cuwm-vllm-omni.toml").read_text())
    agent = tomllib.loads(Path("config/agent-qwen3vl-cuwm.toml").read_text())
    for section, summary in (("vlm", textual), ("diffusion", visual)):
        checkpoint = summary["inference_checkpoint"]
        if server[section]["model"] != checkpoint["model_id"]:
            raise ValueError(f"Serving checkpoint mismatch for {section}.")
    rank = next(
        (
            candidate
            for candidate in (1, 8, 16, 32, 64, 128, 256, 320, 512)
            if candidate >= textual["config"]["lora"]["rank"]
        ),
        None,
    )
    if rank is None:
        raise ValueError("The textual LoRA rank is unsupported by the vLLM launcher.")
    reference = textual["inference_checkpoint"]
    server["vlm"]["extra_args"] += [
        "--revision",
        reference["revision"],
        "--enable-lora",
        "--max-lora-rank",
        str(rank),
        "--lora-modules",
        f"{TEXTUAL_ADAPTER}={serve_root / 'textual' / adapter_name}",
    ]
    server["diffusion"]["model"] = str(serve_root / "checkpoints" / "flux2-klein")
    server["diffusion"]["served_model_name"] = VISUAL_MODEL
    cuwm["text_model"]["model"] = TEXTUAL_ADAPTER
    cuwm["image_model"]["model"] = VISUAL_MODEL
    cuwm["image_model"]["lora_path"] = str(serve_root / "visual" / adapter_name)
    agent["cuwm_config"] = str(Path("handoff") / "cuwm.toml")
    for name, values in (("inference-server", server), ("cuwm", cuwm), ("agent", agent)):
        (package / f"{name}.toml").write_text(tomli_w.dumps(values), encoding="utf-8")


def prepare_handoff(
    textual_export: Path,
    visual_export: Path,
    output: Path,
    serving_root: Path,
    use_best: bool = True,
) -> None:
    """Assemble portable, independently verifiable CUWM inference artifacts."""
    summaries = {}
    exports = {"textual": textual_export, "visual": visual_export}
    for stage, directory in exports.items():
        verify_checksums(directory)
        summary = json.loads((directory / "training_summary.json").read_text())
        if summary["stage"] != stage:
            raise ValueError(f"Expected {stage} export at {directory}.")
        summaries[stage] = summary
    output.parent.mkdir(parents=True, exist_ok=True)
    adapter = "best_adapter" if use_best else "adapter"
    with TemporaryDirectory(prefix=".handoff-", dir=output.parent) as temporary:
        package = Path(temporary) / "handoff"
        package.mkdir()
        for stage, directory in exports.items():
            shutil.copytree(directory, package / stage)
        serving_configs(package, serving_root, summaries["textual"], summaries["visual"], adapter)
        serving_version = tomllib.loads(Path("config/inference-server.toml").read_text())["image"]
        write_json(
            package / "model_manifest.json",
            {"adapter": adapter, "serving_image": serving_version, "models": summaries},
        )
        (package / "README.md").write_text(
            "# CUWM adapter handoff\n\n"
            "Verify the package with `sha256sum -c SHA256SUMS.txt`. "
            "Exact checkpoint revisions and package versions are in `model_manifest.json`. "
            "Each stage contains final and best validation adapters.\n\n"
            f"The generated configs expect the package at `{serving_root}` inside the server. "
            "Mount it there or regenerate the handoff with the actual server path. "
            "Download the exact distilled FLUX snapshot from the manifest and mount it at "
            f"`{serving_root / 'checkpoints' / 'flux2-klein'}` inside the server. "
            f"The production image is `{serving_version}`.\n\n"
            "Pass `inference-server.toml` to the existing server launcher. "
            "Place the package at `handoff/` in the benchmark checkout and pass "
            "`agent.toml` to the existing CUWM agent, or pass `cuwm.toml` when "
            "calling the world model directly. The agent policy still uses `qwen3-vl`. "
            "The server registers the textual adapter at startup. `cuwm.toml` names the "
            "visual adapter in every image request through `[image_model].lora_path`, "
            "so the diffusion server needs no LoRA flag.\n\n"
            "Use the repository's original configs to select the frozen baseline.\n\n"
            "Before benchmark use, run the lightweight validation commands in the "
            "training README and verify both adapters on the actual server. "
            "Deployment and base-to-distilled image quality remain pending until run.\n",
            encoding="utf-8",
        )
        write_checksums(package)
        package.rename(output)
