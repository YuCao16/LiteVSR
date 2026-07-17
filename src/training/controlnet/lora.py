"""
LoRA (Low-Rank Adaptation) modules for parameter-efficient fine-tuning

Implements LoRA for Linear layers and WanSelfAttention.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
from pathlib import Path

from wan.modules.model import WanSelfAttention


class LoRALinear(nn.Module):
    """
    Linear layer with LoRA (Low-Rank Adaptation)

    Wraps a frozen Linear layer and adds trainable low-rank matrices A and B.
    Output = frozen_linear(x) + scaling * (x @ A.T @ B.T)

    This allows adapting a pretrained linear layer with minimal parameters:
    - Original: in_features × out_features
    - LoRA: rank × (in_features + out_features)

    For rank=16, dim=2048: saves 99% parameters (65K vs 4.2M)
    """

    def __init__(self, linear_layer, rank=16, lora_alpha=None):
        """
        Initialize LoRA linear layer

        Args:
            linear_layer: Original nn.Linear to wrap (will be frozen)
            rank: Rank of low-rank decomposition (default: 16)
            lora_alpha: Scaling factor (default: same as rank)
        """
        super().__init__()

        self.in_features = linear_layer.in_features
        self.out_features = linear_layer.out_features
        self.rank = rank
        self.lora_alpha = lora_alpha if lora_alpha is not None else rank
        self.scaling = self.lora_alpha / self.rank

        # Reference original linear layer (don't copy to save memory)
        # The linear_layer should already be frozen by the caller
        self.linear = linear_layer
        # Ensure it's frozen (defensive programming)
        for param in self.linear.parameters():
            param.requires_grad = False

        # LoRA low-rank matrices
        # A: (rank, in_features) - initialized with Gaussian
        # B: (out_features, rank) - initialized to zero (starts with no effect)
        self.lora_A = nn.Parameter(torch.randn(rank, self.in_features) / rank**0.5)
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, rank))

    def forward(self, x):
        """
        Forward pass: frozen output + LoRA adaptation

        Args:
            x: Input tensor [..., in_features]

        Returns:
            Output tensor [..., out_features]
        """
        # Frozen linear transformation
        frozen_out = F.linear(x, self.linear.weight, self.linear.bias)

        # LoRA adaptation: x @ A.T @ B.T
        lora_out = (x @ self.lora_A.T) @ self.lora_B.T

        return frozen_out + self.scaling * lora_out


class WanSelfAttentionWithLoRA(nn.Module):
    """
    WanSelfAttention with LoRA adaptation on Q/K/V/O projections

    Wraps a pretrained WanSelfAttention and adds LoRA to specified components.
    The attention mechanism (flash_attention, RoPE, etc.) remains frozen.
    Only the projection matrices are adapted via LoRA.
    """

    def __init__(self, base_self_attn, lora_rank=16, lora_components=None):
        """
        Initialize WanSelfAttention with LoRA

        Args:
            base_self_attn: Original WanSelfAttention instance (will be copied)
            lora_rank: LoRA rank for projections
            lora_components: List of components to add LoRA ['q', 'k', 'v', 'o']
                           Default: all components
        """
        super().__init__()

        # Copy architecture params
        self.dim = base_self_attn.dim
        self.num_heads = base_self_attn.num_heads
        self.head_dim = base_self_attn.head_dim
        self.window_size = base_self_attn.window_size
        self.qk_norm = base_self_attn.qk_norm
        self.eps = base_self_attn.eps

        # Default: add LoRA to all projections
        if lora_components is None:
            lora_components = ['q', 'k', 'v', 'o']

        # Create projections with LoRA
        # Q, K, V, O projections
        for component in ['q', 'k', 'v', 'o']:
            base_linear = getattr(base_self_attn, component)

            if component in lora_components:
                # Wrap with LoRA
                setattr(self, component, LoRALinear(base_linear, rank=lora_rank))
            else:
                # Copy and freeze
                linear = nn.Linear(base_linear.in_features, base_linear.out_features)
                linear.load_state_dict(base_linear.state_dict())
                for param in linear.parameters():
                    param.requires_grad = False
                setattr(self, component, linear)

        # Copy normalization layers (frozen)
        self.norm_q = base_self_attn.norm_q
        self.norm_k = base_self_attn.norm_k

        # Freeze norm parameters
        for param in self.norm_q.parameters():
            param.requires_grad = False
        for param in self.norm_k.parameters():
            param.requires_grad = False

    def forward(self, x, seq_lens, grid_sizes, freqs):
        """
        Forward pass (same interface as WanSelfAttention)

        Args:
            x: Input tensor [B, L, C]
            seq_lens: Sequence lengths [B]
            grid_sizes: Grid sizes [B, 3] (F, H, W)
            freqs: RoPE frequencies [1024, C/num_heads/2]

        Returns:
            Output tensor [B, L, C]
        """
        # Import here to avoid circular dependency
        from wan.modules.attention import flash_attention
        from wan.modules.model import rope_apply

        b, s, n, d = *x.shape[:2], self.num_heads, self.head_dim

        # Query, key, value projections (with LoRA)
        q = self.norm_q(self.q(x)).view(b, s, n, d)
        k = self.norm_k(self.k(x)).view(b, s, n, d)
        v = self.v(x).view(b, s, n, d)

        # Flash attention with RoPE
        x = flash_attention(
            q=rope_apply(q, grid_sizes, freqs),
            k=rope_apply(k, grid_sizes, freqs),
            v=v,
            k_lens=seq_lens,
            window_size=self.window_size
        )

        # Output projection (with LoRA)
        x = x.flatten(2)
        x = self.o(x)
        return x
