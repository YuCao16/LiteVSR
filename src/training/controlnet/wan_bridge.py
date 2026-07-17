"""
WAN Version Bridge

Provides version-specific compatibility layer for different WAN models.
Acts as a bridge between ControlNet and underlying WAN architecture variations.
"""

import torch
import sys
from pathlib import Path

from wan.modules.model import sinusoidal_embedding_1d


class WanBridge:
    """
    Base class for WAN version bridges

    A bridge encapsulates version-specific operations, allowing ControlNet
    to work with different WAN model versions (2.1, 2.2, etc.) transparently.
    """

    @staticmethod
    def process_timestep(model, t, seq_len):
        """
        Process timestep embeddings

        Args:
            model: WanModel instance
            t: Timestep tensor [B, seq_len]
            seq_len: Sequence length

        Returns:
            Timestep embeddings with version-specific shape
        """
        raise NotImplementedError("Subclass must implement process_timestep")

    @staticmethod
    def chunk_timestep(e, modulation):
        """
        Chunk timestep embeddings for modulation

        Args:
            e: Timestep embeddings (version-specific shape)
            modulation: Modulation parameter tensor

        Returns:
            Tuple of 6 modulation tensors (e_shift_attn, e_scale_attn, e_gate_attn,
                                          e_shift_ffn, e_scale_ffn, e_gate_ffn)
        """
        raise NotImplementedError("Subclass must implement chunk_timestep")

    @staticmethod
    def apply_modulation(norm_output, e_shift, e_scale):
        """
        Apply modulation (shift and scale) to normalized output

        Args:
            norm_output: Normalized tensor [B, L, C]
            e_shift: Shift modulation tensor
            e_scale: Scale modulation tensor

        Returns:
            Modulated tensor: norm_output * (1 + scale) + shift
        """
        raise NotImplementedError("Subclass must implement apply_modulation")

    @staticmethod
    def select_modulation_params(e, e_indices):
        """
        Select specific modulation parameters from e

        Args:
            e: Timestep embeddings (version-specific shape)
            e_indices: List of indices to select (e.g., [0,1,2,3,4,5])

        Returns:
            Selected params tensor (version-specific shape)
        """
        raise NotImplementedError("Subclass must implement select_modulation_params")

    @staticmethod
    def apply_modulation_bias(modulation_param, e_selected):
        """
        Apply modulation bias to selected embeddings

        Args:
            modulation_param: Learnable modulation bias [1, num_params, dim]
            e_selected: Selected embeddings (version-specific shape)

        Returns:
            e_mod: Modulated embeddings (version-specific shape)
        """
        raise NotImplementedError("Subclass must implement apply_modulation_bias")


class WanBridge22(WanBridge):
    """
    Bridge for WAN 2.2

    WAN 2.2 characteristics:
    - Per-token timestep embeddings: [B, seq_len, 6, dim]
    - Unified cross-attention (no type variants)
    - Timestep chunk at dim=2
    - Modulation requires squeeze(2)
    """

    @staticmethod
    def process_timestep(model, t, seq_len):
        """
        Process timestep for WAN 2.2

        Returns:
            tuple: (e, e0)
                - e: [B, seq_len, dim] - time embeddings for head
                - e0: [B, seq_len, 6, dim] - projected embeddings for blocks
        """
        with torch.amp.autocast('cuda', dtype=torch.float32):
            bt = t.size(0)
            t_flat = t.flatten()
            e = model.time_embedding(
                sinusoidal_embedding_1d(model.freq_dim, t_flat)
                .unflatten(0, (bt, seq_len)).float()
            )
            e0 = model.time_projection(e).unflatten(2, (6, model.dim))
        return e, e0

    @staticmethod
    def chunk_timestep(e, modulation):
        """
        Chunk timestep for WAN 2.2

        Args:
            e: [B, seq_len, 6, dim]
            modulation: [1, 6, dim]

        Returns:
            Tuple of 6 tensors, each [B, seq_len, 1, dim]
        """
        return (modulation.unsqueeze(0) + e).chunk(6, dim=2)

    @staticmethod
    def apply_modulation(norm_output, e_shift, e_scale):
        """
        Apply modulation for WAN 2.2

        Args:
            norm_output: [B, L, C]
            e_shift: [B, L, 1, C]
            e_scale: [B, L, 1, C]

        Returns:
            [B, L, C]
        """
        return norm_output * (1 + e_scale.squeeze(2)) + e_shift.squeeze(2)

    @staticmethod
    def select_modulation_params(e, e_indices):
        """
        Select modulation parameters for WAN 2.2

        Args:
            e: [B, seq_len, 6, dim]
            e_indices: List of indices to select

        Returns:
            [B, seq_len, len(e_indices), dim]
        """
        return torch.stack([e[:, :, i] for i in e_indices], dim=2)

    @staticmethod
    def apply_modulation_bias(modulation_param, e_selected):
        """
        Apply modulation bias for WAN 2.2

        Args:
            modulation_param: [1, num_params, dim]
            e_selected: [B, seq_len, num_params, dim]

        Returns:
            [B, seq_len, num_params, dim]
        """
        return modulation_param.unsqueeze(0) + e_selected


class WanBridge21(WanBridge):
    """
    Bridge for WAN 2.1

    WAN 2.1 characteristics:
    - Per-batch timestep embeddings: [B, 6, dim]
    - Model-specific cross-attention (t2v vs i2v)
    - Timestep chunk at dim=1
    - Modulation requires squeeze(1)
    """

    @staticmethod
    def process_timestep(model, t, seq_len):
        """
        Process timestep for WAN 2.1

        Args:
            model: WanModel instance
            t: Timestep tensor [B, seq_len] or [B]
            seq_len: Sequence length (not used in WAN 2.1)

        Returns:
            tuple: (e, e0)
                - e: [B, dim] - time embeddings for head
                - e0: [B, 6, dim] - projected embeddings for blocks
        """
        # Convert [B, seq_len] to [B] if needed (for compatibility with training code)
        if t.dim() == 2:
            t = t[:, 0]  # Take first timestep (all same for per-batch mode)

        with torch.amp.autocast('cuda', dtype=torch.float32):
            e = model.time_embedding(
                sinusoidal_embedding_1d(model.freq_dim, t).float()
            )
            e0 = model.time_projection(e).unflatten(1, (6, model.dim))
        return e, e0

    @staticmethod
    def chunk_timestep(e, modulation):
        """
        Chunk timestep for WAN 2.1

        Args:
            e: [B, 6, dim]
            modulation: [1, 6, dim]

        Returns:
            Tuple of 6 tensors, each [B, 1, dim]
        """
        return (modulation + e).chunk(6, dim=1)

    @staticmethod
    def apply_modulation(norm_output, e_shift, e_scale):
        """
        Apply modulation for WAN 2.1

        Args:
            norm_output: [B, L, C]
            e_shift: [B, 1, C]
            e_scale: [B, 1, C]

        Returns:
            [B, L, C]
        """
        # No squeeze needed - [B, 1, C] broadcasts correctly to [B, L, C]
        return norm_output * (1 + e_scale) + e_shift

    @staticmethod
    def select_modulation_params(e, e_indices):
        """
        Select modulation parameters for WAN 2.1

        Args:
            e: [B, 6, dim]
            e_indices: List of indices to select

        Returns:
            [B, len(e_indices), dim]
        """
        return torch.stack([e[:, i] for i in e_indices], dim=1)

    @staticmethod
    def apply_modulation_bias(modulation_param, e_selected):
        """
        Apply modulation bias for WAN 2.1

        Args:
            modulation_param: [1, num_params, dim]
            e_selected: [B, num_params, dim]

        Returns:
            [B, num_params, dim]
        """
        return modulation_param + e_selected


def create_bridge(model_type):
    """
    Factory function to create appropriate WAN bridge based on model type

    Args:
        model_type: Model type string from config (e.g., 'wan2_2_ti2v_5b')

    Returns:
        Bridge instance for the specified model type

    Raises:
        ValueError: If model type is not supported

    Example:
        >>> bridge = create_bridge('wan2_2_ti2v_5b')
        >>> print(bridge.__class__.__name__)
        WanBridge22
    """
    # WAN 2.2 models
    if model_type in ['wan2_2_ti2v_5b']:
        return WanBridge22()
    # WAN 2.1 models
    elif model_type in ['wan2_1_ti2v_1b']:
        return WanBridge21()
    else:
        raise ValueError(
            f"Unsupported model type: {model_type}. "
            f"Supported models: ['wan2_2_ti2v_5b', 'wan2_1_ti2v_1b']"
        )
