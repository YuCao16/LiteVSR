"""
Utilities for ControlNet module
"""

from typing import List, Union
import torch


def generate_spatial_tube_mask(batch_size: int, t_dim: int, h_dim: int, w_dim: int, device: torch.device, dropout_ratio: float) -> List[torch.Tensor]:
    """
    Generates a list of spatial tube masks for each sample in the batch.
    A tube mask has the same spatial pattern across all frames (T dimension).

    Args:
        batch_size: Number of samples in the batch.
        t_dim: Number of frames in the latent space.
        h_dim: Height of the latent space.
        w_dim: Width of the latent space.
        device: Device to create the tensor on.
        dropout_ratio: Probability of dropping (masking) a patch.

    Returns:
        A list of torch.Tensor, where each tensor is a [1, T, H, W] spatial tube mask (float 0 or 1).
    """
    masks = []
    for _ in range(batch_size):
        # Create spatial mask (H, W) - 0 for dropped, 1 for kept
        # dropout_ratio is prob of dropping, so we keep if rand > ratio
        spatial_mask = (torch.rand(1, h_dim, w_dim, device=device) > dropout_ratio).float() # [1, H, W]
        
        # Broadcast to T dimension: [1, T, H, W]
        tube_mask = spatial_mask.unsqueeze(1).expand(1, t_dim, h_dim, w_dim) # [1, T, H, W]
        masks.append(tube_mask)
    return masks


def parse_control_blocks(config: Union[int, str, List[int]], num_blocks: int) -> List[int]:
    """
    Parse control blocks configuration

    Supports multiple formats:
    - int: First N blocks (e.g., 10 means blocks 0-9)
    - list: Explicit block indices (e.g., [0, 5, 10, 15])
    - str: Python slice syntax (e.g., "0:10", "-10:", "::2")

    Args:
        config: control_blocks or control_layers value
        num_blocks: Total number of blocks in base model

    Returns:
        List of block indices to use as control blocks
    """
    # List of indices
    if isinstance(config, list):
        return config

    # Range string: "0:10", "-10:", "::2", etc.
    if isinstance(config, str):
        parts = config.split(':')

        # Parse start, stop, step
        start = int(parts[0]) if parts[0] else None
        stop = int(parts[1]) if len(parts) > 1 and parts[1] else None
        step = int(parts[2]) if len(parts) > 2 and parts[2] else None

        # Create slice and apply to range
        indices = list(range(num_blocks)[slice(start, stop, step)])
        return indices

    # Integer: first N blocks (backward compatibility)
    if isinstance(config, int):
        return list(range(config))

    raise ValueError(f"Invalid control_blocks config: {config}")
