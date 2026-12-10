import math
import random

from training.config import FlowMatchingSettings


def shift_noise_level(base: float, shift: float) -> float:
    """Apply the static Mage-Flow time shift to a base noise level.

    Args:
        base: Base noise level in [0, 1].
        shift: Static time shift; values above 1 move noise levels toward 1.

    Returns:
        Shifted noise level shift * base / (1 + (shift - 1) * base).
    """
    return shift * base / (1 + (shift - 1) * base)


def sample_noise_level(settings: FlowMatchingSettings) -> float:
    """Draw a training noise level using the global Python random generator.

    The global generator is seeded and checkpointed with the rest of the training state, so
    resumed runs continue the same sequence.

    Args:
        settings: Noise-level distribution.

    Returns:
        Noise level sigma in (0, 1) for the interpolation (1 - sigma) * x0 + sigma * noise.
    """
    if settings.timestep_sampling == "uniform":
        base = random.random()
    else:
        logit = random.gauss(settings.logit_mean, settings.logit_std)
        base = 1 / (1 + math.exp(-logit))
    return shift_noise_level(base, settings.shift)
