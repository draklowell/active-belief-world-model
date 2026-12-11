import torch
from diffusers.pipelines.flux2.pipeline_flux2_klein import Flux2KleinPipeline
from diffusers.schedulers.scheduling_flow_match_euler_discrete import (
    FlowMatchEulerDiscreteScheduler,
)
from diffusers.training_utils import compute_density_for_timestep_sampling
from torch import nn

from training.config import FlowMatchingSettings


def sample_flux2_timestep(
    scheduler: FlowMatchEulerDiscreteScheduler,
    settings: FlowMatchingSettings,
    device: torch.device,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample matched sigma and timestep values from the FLUX training schedule.

    Args:
        scheduler: Original checkpoint scheduler before setting inference timesteps.
        settings: Uniform or logit-normal training index distribution.
        device: Device receiving the schedule values.
        generator: Optional CPU random number generator for deterministic sampling.

    Returns:
        The length-one sigma and unscaled timestep tensors.
    """
    count = len(scheduler.timesteps)
    index = (
        compute_density_for_timestep_sampling(
            "none" if settings.timestep_sampling == "uniform" else "logit_normal",
            batch_size=1,
            logit_mean=settings.logit_mean,
            logit_std=settings.logit_std,
            generator=generator,
        )
        .mul(count)
        .long()
        .clamp_max(count - 1)
    )
    return torch.as_tensor(scheduler.sigmas)[index].to(device), scheduler.timesteps[index].to(
        device
    )


def flux2_edit_loss(
    transformer: nn.Module,
    encodings: dict[str, torch.Tensor],
    sigma: torch.Tensor,
    timestep: torch.Tensor,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Regress FLUX.2 velocity on the noisy target tokens of a paired edit.

    Args:
        transformer: FLUX.2 transformer with trainable LoRA parameters.
        encodings: Batched normalized target and reference latents and text embeddings.
        sigma: Schedule coefficient used to interpolate the target latents with Gaussian noise.
        timestep: Matching checkpoint-schedule timestep before model scaling.
        generator: Optional device random number generator for evaluation.

    Returns:
        Float32 mean squared error over target tokens.
    """
    target = encodings["target"]
    reference = encodings["reference"]
    text = encodings["text"]
    noise = torch.randn(target.shape, device=target.device, dtype=target.dtype, generator=generator)
    sigma = sigma.to(target.dtype).reshape(-1, 1, 1, 1)
    noisy = Flux2KleinPipeline._pack_latents((1 - sigma) * target + sigma * noise)
    target_ids = Flux2KleinPipeline._prepare_latent_ids(target)
    reference_ids = Flux2KleinPipeline._prepare_image_ids([reference[:1]])
    reference_ids = reference_ids.expand(target.shape[0], -1, -1)
    prediction = transformer(
        hidden_states=torch.cat((noisy, Flux2KleinPipeline._pack_latents(reference)), dim=1),
        timestep=timestep.to(target.dtype) / 1000,
        guidance=None,
        encoder_hidden_states=text,
        txt_ids=Flux2KleinPipeline._prepare_text_ids(text).to(target.device),
        img_ids=torch.cat((target_ids, reference_ids), dim=1).to(target.device),
        return_dict=False,
    )[0]
    velocity = Flux2KleinPipeline._pack_latents(noise - target)
    return nn.functional.mse_loss(prediction[:, : noisy.shape[1]].float(), velocity.float())
