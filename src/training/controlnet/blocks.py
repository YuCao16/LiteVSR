"""
ControlNet related blocks for WanVSR
"""

import torch
import torch.nn as nn
from typing import Dict, Any

from wan.modules.model import (
    WanAttentionBlock, WanLayerNorm, WanSelfAttention
)
from .lora import WanSelfAttentionWithLoRA


class FlexibleControlBlock(nn.Module):
    """
    Flexible control block with configurable components

    Supports various configurations for parameter-efficient ControlNet:
    - Self-Attention: 'none' / 'lora' / 'full'
    - Cross-Attention: True / False
    - FFN Layer1: 'none' / 'frozen' / 'trainable'
    - FFN Layer2: 'none' / 'frozen' / 'trainable'

    Configuration format:
        copy_config = {
            'self_attention': {
                'mode': 'lora',          # 'none' / 'lora' / 'full'
                'lora_rank': 16,
                'lora_components': ['q', 'k', 'v', 'o']
            },
            'cross_attention': False,    # True / False
            'ffn': {
                'layer1': 'frozen',      # 'none' / 'frozen' / 'trainable'
                'layer2': 'trainable'    # 'none' / 'frozen' / 'trainable'
            }
        }

    Recommended for VSR (LR → GT):
        - self_attention.mode = 'lora' (adapt to LR input, ~260K params)
        - cross_attention = False (context is zero, useless)
        - ffn.layer1 = 'frozen' (reuse feature extraction, 0 params)
        - ffn.layer2 = 'trainable' (learn LR→GT mapping, ~16.8M params)
        Total: ~17M trainable params per block
    """

    def __init__(self, base_block: WanAttentionBlock, copy_config: Dict[str, Any]):
        """
        Initialize flexible control block

        Args:
            base_block: Original WanAttentionBlock to copy from
            copy_config: Configuration dict (see class docstring)
        """
        super().__init__()

        self.dim = base_block.dim
        self.ffn_dim = base_block.ffn_dim
        self.copy_config = copy_config

        # Parse configuration
        self_attn_config = copy_config.get('self_attention', {'mode': 'full'})
        cross_attn_enabled = copy_config.get('cross_attention', False)
        ffn_config = copy_config.get('ffn', {'layer1': 'trainable', 'layer2': 'trainable'})

        # Self-Attention mode
        self.self_attn_mode = self_attn_config.get('mode', 'full')
        self.has_cross_attn = cross_attn_enabled

        # FFN layer configuration
        self.ffn_layer1_mode = ffn_config.get('layer1', 'trainable')
        self.ffn_layer2_mode = ffn_config.get('layer2', 'trainable')
        self.has_ffn = (self.ffn_layer1_mode != 'none' and self.ffn_layer2_mode != 'none')

        # Input projection for distribution alignment
        # LR latents have different statistics than noised GT latents
        # This projection learns to align LR distribution to what Self-Attention expects
        # Identity-initialized: starts as x_out = x_in, gradually learns alignment
        self.input_projection = nn.Linear(self.dim, self.dim)
        nn.init.eye_(self.input_projection.weight)
        nn.init.zeros_(self.input_projection.bias)

        # Build Self-Attention
        if self.self_attn_mode == 'frozen':
            # Frozen: Copy from base model but don't train (0 trainable params)
            self.norm1 = WanLayerNorm(self.dim, base_block.eps)
            self.norm1.load_state_dict(base_block.norm1.state_dict())
            for param in self.norm1.parameters():
                param.requires_grad = False

            self.self_attn = WanSelfAttention(
                self.dim, base_block.num_heads, base_block.window_size,
                base_block.qk_norm, base_block.eps
            )
            self.self_attn.load_state_dict(base_block.self_attn.state_dict())
            for param in self.self_attn.parameters():
                param.requires_grad = False

        elif self.self_attn_mode == 'lora':
            # Copy norm (frozen)
            self.norm1 = WanLayerNorm(self.dim, base_block.eps)
            self.norm1.load_state_dict(base_block.norm1.state_dict())
            for param in self.norm1.parameters():
                param.requires_grad = False

            # Self-Attention with LoRA
            lora_rank = self_attn_config.get('lora_rank', 16)
            lora_components = self_attn_config.get('lora_components', ['q', 'k', 'v', 'o'])
            self.self_attn = WanSelfAttentionWithLoRA(
                base_block.self_attn,
                lora_rank=lora_rank,
                lora_components=lora_components
            )
        elif self.self_attn_mode == 'full':
            # Full copy (trainable)
            self.norm1 = WanLayerNorm(self.dim, base_block.eps)
            self.norm1.load_state_dict(base_block.norm1.state_dict())

            self.self_attn = WanSelfAttention(
                self.dim, base_block.num_heads, base_block.window_size,
                base_block.qk_norm, base_block.eps
            )
            self.self_attn.load_state_dict(base_block.self_attn.state_dict())

        # Build Cross-Attention
        if self.has_cross_attn:
            self.norm3 = base_block.norm3
            # Use the same class type as base_block.cross_attn (handles WAN version differences)
            CrossAttnClass = type(base_block.cross_attn)
            self.cross_attn = CrossAttnClass(
                self.dim, base_block.num_heads, (-1, -1),
                base_block.qk_norm, base_block.eps
            )
            self.cross_attn.load_state_dict(base_block.cross_attn.state_dict())

        # Build FFN
        if self.has_ffn:
            # Norm (frozen)
            self.norm2 = WanLayerNorm(self.dim, base_block.eps)
            self.norm2.load_state_dict(base_block.norm2.state_dict())
            for param in self.norm2.parameters():
                param.requires_grad = False

            # Layer1: dim → ffn_dim
            if self.ffn_layer1_mode != 'none':
                self.ffn_layer1 = nn.Linear(self.dim, self.ffn_dim)
                self.ffn_layer1.load_state_dict(base_block.ffn[0].state_dict())
                if self.ffn_layer1_mode == 'frozen':
                    for param in self.ffn_layer1.parameters():
                        param.requires_grad = False

            # GELU (no parameters)
            self.ffn_gelu = nn.GELU(approximate='tanh')

            # Layer2: ffn_dim → dim
            if self.ffn_layer2_mode != 'none':
                self.ffn_layer2 = nn.Linear(self.ffn_dim, self.dim)
                self.ffn_layer2.load_state_dict(base_block.ffn[2].state_dict())
                if self.ffn_layer2_mode == 'frozen':
                    for param in self.ffn_layer2.parameters():
                        param.requires_grad = False

        # Modulation parameters
        # Count how many operations need modulation
        num_mod_params = 0
        if self.self_attn_mode != 'frozen':
            num_mod_params += 3  # shift, scale, gate for self-attn
        if self.has_ffn:
            num_mod_params += 3  # shift, scale, gate for ffn

        assert num_mod_params > 0, "Need at least one component (self-attn or ffn)"

        # Initialize modulation (copy from base if compatible)
        self.modulation = nn.Parameter(torch.randn(1, num_mod_params, self.dim) / self.dim**0.5)
        self._copy_modulation(base_block, num_mod_params)

    def _copy_modulation(self, base_block, num_mod_params):
        """Copy relevant modulation parameters from base block"""
        base_mod = base_block.modulation.data  # [1, 6, dim]

        if self.self_attn_mode != 'frozen' and self.has_ffn:
            # Need all 6 params
            assert num_mod_params == 6
            self.modulation.data.copy_(base_mod)

        elif self.self_attn_mode != 'frozen' and not self.has_ffn:
            # Only need self-attn params (indices 0, 1, 2)
            assert num_mod_params == 3
            self.modulation.data.copy_(base_mod[:, :3, :])

        elif self.self_attn_mode == 'frozen' and self.has_ffn:
            # Only need ffn params (indices 3, 4, 5)
            assert num_mod_params == 3
            self.modulation.data.copy_(base_mod[:, 3:, :])

    def forward(self, x, e, seq_lens, grid_sizes, freqs, context, context_lens, bridge=None):
        """
        Forward pass through flexible control block

        Args:
            x: Input tensor [B, L, C]
            e: Time embedding [B, L, 6, C]
            seq_lens, grid_sizes, freqs: For self-attention
            context, context_lens: For cross-attention
            bridge: WanBridge instance for version-specific operations

        Returns:
            Output tensor [B, L, C]
        """
        # Apply input projection for distribution alignment (LR → noised GT distribution)
        x = self.input_projection(x)

        # Extract relevant modulation indices from e
        # e has shape [B, L, 6, C], we select based on what components we have
        e_indices = []
        if self.self_attn_mode != 'frozen':
            e_indices.extend([0, 1, 2])  # self-attn shift, scale, gate
        if self.has_ffn:
            e_indices.extend([3, 4, 5])  # ffn shift, scale, gate

        assert e.dtype == torch.float32
        with torch.amp.autocast('cuda', dtype=torch.float32):
            # Select relevant modulation params using bridge
            e_selected = bridge.select_modulation_params(e, e_indices)
            # Apply modulation bias using bridge
            e_mod = bridge.apply_modulation_bias(self.modulation, e_selected)
            # Chunk at second-to-last dimension (always where num_params is)
            e_chunks = e_mod.chunk(len(e_indices), dim=-2)

        chunk_idx = 0

        # Self-Attention
        if self.self_attn_mode != 'frozen':
            e_shift, e_scale, e_gate = e_chunks[chunk_idx:chunk_idx+3]
            chunk_idx += 3

            # Use bridge for version-specific modulation if available
            if bridge is not None:
                x_norm = bridge.apply_modulation(self.norm1(x).float(), e_shift, e_scale)
            else:
                # Fallback for backward compatibility
                x_norm = self.norm1(x).float() * (1 + e_scale.squeeze(2)) + e_shift.squeeze(2)

            y = self.self_attn(x_norm, seq_lens, grid_sizes, freqs)

            with torch.amp.autocast('cuda', dtype=torch.float32):
                x = x + y * e_gate.squeeze(2)

        # Cross-Attention
        if self.has_cross_attn:
            x = x + self.cross_attn(self.norm3(x), context, context_lens)

        # FFN
        if self.has_ffn:
            e_shift, e_scale, e_gate = e_chunks[chunk_idx:chunk_idx+3]

            # Use bridge for version-specific modulation if available
            if bridge is not None:
                x_norm = bridge.apply_modulation(self.norm2(x).float(), e_shift, e_scale)
            else:
                # Fallback for backward compatibility
                x_norm = self.norm2(x).float() * (1 + e_scale.squeeze(2)) + e_shift.squeeze(2)

            y = self.ffn_layer1(x_norm)
            y = self.ffn_gelu(y)
            y = self.ffn_layer2(y)

            with torch.amp.autocast('cuda', dtype=torch.float32):
                x = x + y * e_gate.squeeze(2)

        return x
