"""Candidate-specific randomness for online rollouts and flow-matching updates."""
import numpy as np
import torch

from trellis2.rlft.training.losses import sample_flow_matching_t_for_training
from .protocol import flow_training_seed


def online_shape_noise(num_tokens: int, in_channels: int, seed: int) -> torch.Tensor:
    # PCG64 consumes the full candidate seed, including its upper 32 bits.
    rng = np.random.Generator(np.random.PCG64(seed))
    return torch.from_numpy(rng.standard_normal((num_tokens, in_channels), dtype=np.float32))


def flow_matching_noise(x0, sample_slots, training_seed: int, step: int):
    """Draw t and epsilon for each sparse sample using its global slot in this update."""
    feats = x0.feats
    epsilon = torch.empty_like(feats)
    times = []
    for layout, slot in zip(x0.layout, sample_slots, strict=True):
        generator = torch.Generator(device=feats.device)
        generator.manual_seed(flow_training_seed(training_seed, step, slot))
        times.append(sample_flow_matching_t_for_training(1, device=feats.device, generator=generator))
        epsilon[layout].normal_(generator=generator)
    return torch.cat(times), x0.replace(epsilon)
