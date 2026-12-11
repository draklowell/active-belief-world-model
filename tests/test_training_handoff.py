import json
import tomllib
from pathlib import Path

import pytest

from training.handoff import export_stage, prepare_handoff, verify_checksums
from world_models.backends.vllm_omni_image import VLLMOmniImageModel
from world_models.config import build_cuwm, load_cuwm_config


def write_run(path: Path, stage: str) -> None:
    """Create an inference export fixture without downloading a backbone."""
    model = (
        "Qwen/Qwen3-VL-8B-Instruct"
        if stage == "textual"
        else "black-forest-labs/FLUX.2-klein-base-4B"
    )
    model_settings = {"model_id": model, "revision": "a" * 40}
    if stage == "visual":
        model_settings |= {
            "inference_model_id": "black-forest-labs/FLUX.2-klein-4B",
            "inference_revision": "b" * 40,
        }
    for name in ("adapter", "best_adapter"):
        directory = path / name
        directory.mkdir(parents=True)
        (directory / "adapter_model.safetensors").write_bytes(b"weights")
        (directory / "adapter_config.json").write_text("{}")
    (path / "run.json").write_text(
        json.dumps(
            {
                "stage": stage,
                "base_model": {"model_id": model, "revision": "a" * 40},
                "config": {"model": model_settings, "lora": {"rank": 16}},
                "dataset": {"manifest_fingerprint": "dataset"},
                "environment": {"git": {"commit": "commit"}},
            }
        )
    )


def test_handoff_uses_a_separate_textual_alias_for_cuwm(tmp_path: Path) -> None:
    """Export both stages and preserve the unadapted agent policy name."""
    for stage in ("textual", "visual"):
        run = tmp_path / f"{stage}-run"
        write_run(run, stage)
        export_stage(run, tmp_path / stage, stage)
    output = tmp_path / "handoff"
    prepare_handoff(tmp_path / "textual", tmp_path / "visual", output, Path("/model/handoff"))
    verify_checksums(output)
    agent = tomllib.loads((output / "agent.toml").read_text())
    cuwm = tomllib.loads((output / "cuwm.toml").read_text())
    server = tomllib.loads((output / "inference-server.toml").read_text())
    assert agent["model"] == server["vlm"]["served_model_name"] == "qwen3-vl"
    assert cuwm["text_model"]["model"] == "cuwm-textual-lora"
    assert cuwm["image_model"]["model"] == server["diffusion"]["served_model_name"]
    assert server["diffusion"]["model"] == "/model/handoff/checkpoints/flux2-klein"
    assert cuwm["image_model"]["lora_path"] == "/model/handoff/visual/best_adapter"
    assert not any("--lora" in argument for argument in server["diffusion"]["extra_args"])
    assert "--lora-modules" in server["vlm"]["extra_args"]
    (output / "textual/adapter/adapter_model.safetensors").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksums"):
        verify_checksums(output)


def test_handoff_selects_the_final_visual_adapter_per_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Send the final visual adapter as the `lora` field of every image edit."""
    for stage in ("textual", "visual"):
        run = tmp_path / f"{stage}-run"
        write_run(run, stage)
        export_stage(run, tmp_path / stage, stage)
    output = tmp_path / "handoff"
    prepare_handoff(
        tmp_path / "textual", tmp_path / "visual", output, Path("/srv/cuwm"), use_best=False
    )
    for prefix in ("OPENAI", "IMAGE"):
        monkeypatch.setenv(f"{prefix}_BASE_URL", "http://127.0.0.1:1/v1")
        monkeypatch.setenv(f"{prefix}_API_KEY", "test-key")
    image_model = build_cuwm(load_cuwm_config(output / "cuwm.toml"))._image_model
    assert isinstance(image_model, VLLMOmniImageModel)
    _, fields = image_model.build_edit_request("Open the menu.")
    assert json.loads(str(fields["lora"])) == {
        "name": "/srv/cuwm/visual/adapter",
        "path": "/srv/cuwm/visual/adapter",
    }
