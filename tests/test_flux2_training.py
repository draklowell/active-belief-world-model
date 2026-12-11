from pathlib import Path

import pytest
import torch
from diffusers.models.transformers.transformer_flux2 import Flux2Transformer2DModel
from diffusers.pipelines.flux2.pipeline_flux2_klein import Flux2KleinPipeline
from diffusers.schedulers.scheduling_flow_match_euler_discrete import (
    FlowMatchEulerDiscreteScheduler,
)
from peft import get_peft_model_state_dict
from torch import nn

from training.config import load_visual_config
from training.flow_matching import flux2_edit_loss, sample_flux2_timestep
from training.visual import add_visual_lora, save_visual_adapter

ROOT = Path(__file__).resolve().parents[1]


class RecordingTransformer(nn.Module):
    """A velocity predictor that captures the supplied image tokens and position IDs."""

    def __init__(self) -> None:
        super().__init__()
        self.reference_velocity = nn.Parameter(torch.tensor(100.0))
        self.inputs = {}

    def forward(self, **inputs: torch.Tensor) -> tuple[torch.Tensor]:
        self.inputs = inputs
        hidden = inputs["hidden_states"]
        middle = hidden.shape[1] // 2
        target = torch.full_like(hidden[:, :middle], 2.0)
        reference = self.reference_velocity.expand_as(hidden[:, middle:])
        return (torch.cat((target, reference), dim=1),)


def test_visual_defaults_match_the_distilled_inference_checkpoint() -> None:
    """Use the undistilled Klein checkpoint for paired editing and the served one for inference."""
    settings = load_visual_config(ROOT / "config/training/visual.toml")
    assert settings.model.model_id == "black-forest-labs/FLUX.2-klein-base-4B"
    assert settings.model.inference_model_id == "black-forest-labs/FLUX.2-klein-4B"
    assert settings.model.inference_revision != settings.model.revision
    assert settings.data.dataset_dir == Path("data/processed/cuwm_export_edit")


def test_paired_flow_loss_ignores_reference_predictions() -> None:
    """Noise only the target and keep the reference clean with its own positional frame."""
    transformer = RecordingTransformer()
    target = torch.ones((1, 4, 2, 3))
    reference = torch.full_like(target, 11.0)
    text = torch.ones((1, 2, 12))
    end = torch.Generator().manual_seed(17)
    loss = flux2_edit_loss(
        transformer,
        {"target": target, "reference": reference, "text": text},
        torch.tensor([0.25]),
        torch.tensor([250.0]),
        end,
    )
    noise = torch.randn(target.shape, generator=torch.Generator().manual_seed(17))
    assert loss.item() == pytest.approx(((2.0 - (noise - target)) ** 2).mean().item())
    hidden = transformer.inputs["hidden_states"]
    ids = transformer.inputs["img_ids"]
    assert torch.equal(
        hidden[:, :6], Flux2KleinPipeline._pack_latents(0.75 * target + 0.25 * noise)
    )
    assert torch.all(hidden[:, 6:] == 11.0)
    assert torch.all(ids[:, :6, 0] == 0)
    assert torch.all(ids[:, 6:, 0] == 10)
    assert transformer.inputs["timestep"].item() == 0.25
    loss.backward()
    gradient = transformer.reference_velocity.grad
    assert gradient is not None
    assert gradient.item() == 0.0


def test_training_schedule_uses_paired_scheduler_sigmas_and_timesteps() -> None:
    """Draw a valid schedule index without substituting inference timestep shifts."""
    settings = load_visual_config(ROOT / "config/training/visual.toml").flow_matching
    schedule = FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True)
    generator = torch.Generator().manual_seed(2026)
    sigma, timestep = sample_flux2_timestep(schedule, settings, torch.device("cpu"), generator)
    index = int((schedule.timesteps == timestep.item()).nonzero().item())
    assert torch.equal(sigma, torch.as_tensor(schedule.sigmas)[index].reshape(1))


def test_visual_adapter_saved_in_diffusers_format_reloads_with_scale(tmp_path: Path) -> None:
    """Round-trip native adapter weights and scale on a small FLUX.2 transformer."""
    model_kwargs = {
        "in_channels": 4,
        "num_layers": 1,
        "num_single_layers": 1,
        "attention_head_dim": 8,
        "num_attention_heads": 1,
        "joint_attention_dim": 12,
        "timestep_guidance_channels": 8,
        "axes_dims_rope": (2, 2, 2, 2),
        "guidance_embeds": False,
    }
    config = load_visual_config(ROOT / "config/training/visual.toml")
    settings = config.lora.model_copy(update={"rank": 2, "alpha": 3})
    transformer = Flux2Transformer2DModel(**model_kwargs)
    lora_config = add_visual_lora(transformer, settings)
    trainable = [parameter for parameter in transformer.parameters() if parameter.requires_grad]
    assert trainable and all(parameter.dtype == torch.float32 for parameter in trainable)
    assert all("lora_" in n for n, p in transformer.named_parameters() if p.requires_grad)
    with torch.no_grad():
        for parameter in trainable:
            parameter.fill_(0.1)
    save_visual_adapter(transformer, lora_config, tmp_path)
    assert (tmp_path / "adapter_model.safetensors").is_file()
    assert (tmp_path / "adapter_config.json").is_file()
    inference_transformer = Flux2Transformer2DModel(**model_kwargs)
    loaded, serialized_config = Flux2KleinPipeline.lora_state_dict(
        str(tmp_path), use_safetensors=True, return_lora_metadata=True
    )
    Flux2KleinPipeline.load_lora_into_transformer(
        loaded, inference_transformer, adapter_name="test", metadata=serialized_config
    )
    restored = inference_transformer.peft_config["test"]
    assert restored.r == 2
    assert restored.lora_alpha == 3
    original = get_peft_model_state_dict(transformer)
    reloaded = get_peft_model_state_dict(inference_transformer, adapter_name="test")
    assert original.keys() == reloaded.keys()
    assert all(torch.equal(original[name], reloaded[name]) for name in original)
