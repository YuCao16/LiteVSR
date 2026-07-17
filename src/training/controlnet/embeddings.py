"""
ControlNet Input Embeddings
Modularized input processing strategies for ControlNet.
Supports simple concatenation, time-aware modulation, and dual-stream fusion.
"""

import torch
import torch.nn as nn
from typing import Dict, Any, List, Optional


def _get_wan_modules():
    from wan.modules.model import (
        WanSelfAttention, WanRMSNorm, rope_apply, flash_attention
    )
    return WanSelfAttention, WanRMSNorm, rope_apply, flash_attention

class WanRoPECrossAttention(nn.Module):
    """Cross-Attention with RoPE support for spatially-aligned dual streams."""
    def __init__(self, dim, num_heads, window_size=(-1, -1), qk_norm=True, eps=1e-6):
        super().__init__()
        WanSelfAttention, WanRMSNorm, _, _ = _get_wan_modules()
        self.dim, self.num_heads = dim, num_heads
        self.head_dim = dim // num_heads
        self.window_size = window_size
        
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        
        self.norm_q = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()
        self.norm_k = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()

    def forward(self, q, context, grid_sizes_q, grid_sizes_k, freqs):
        _, _, rope_apply, flash_attention = _get_wan_modules()
        b, n, d = q.size(0), self.num_heads, self.head_dim

        q = self.norm_q(self.q(q)).view(b, -1, n, d)
        q = rope_apply(q, grid_sizes_q, freqs)

        if isinstance(context, list):
            # Apply RoPE to each context stream independently before concatenation
            k_parts = [self.norm_k(self.k(c)).view(b, -1, n, d) for c in context]
            v_parts = [self.v(c).view(b, -1, n, d) for c in context]
            k = torch.cat([rope_apply(kp, grid_sizes_k, freqs) for kp in k_parts], dim=1)
            v = torch.cat(v_parts, dim=1)
        else:
            k = self.norm_k(self.k(context)).view(b, -1, n, d)
            v = self.v(context).view(b, -1, n, d)
            k = rope_apply(k, grid_sizes_k, freqs)

        x = flash_attention(q, k, v, k_lens=None)
        x = x.flatten(2)
        x = self.o(x)
        return x


class BaseControlEmbedding(nn.Module):
    """Base class for ControlNet input embedding modules"""
    def __init__(self, 
                 base_model_dim: int,
                 patch_size: tuple,
                 lr_latent_channels: int,
                 config: Dict[str, Any]):
        super().__init__()
        self.dim = base_model_dim
        self.patch_size = patch_size
        self.lr_latent_channels = lr_latent_channels
        self.config = config
        
    def init_weights(self, base_patch_embed: nn.Module):
        """
        Initialize weights based on base model.
        Must be implemented by subclasses.
        """
        pass

    def forward(self, x_list: List[torch.Tensor], time_emb: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x_list: List of input tensors (e.g. [Noisy] or [Noisy, LR])
            time_emb: Optional time embedding for modulation
        Returns:
            Embedding features [B, C, T, H, W] (before flattening)
        """
        raise NotImplementedError


class StateAwareAttentionEmbedding(BaseControlEmbedding):
    """
    State-Aware Attention Embedding with RoPE support.
    Correctly applies Positional Embeddings to both Query and Key (Noisy+LQ),
    enabling the model to understand spatial correspondence.
    """
    def __init__(self, base_model_dim, patch_size, lr_latent_channels, config, base_model):
        super().__init__(base_model_dim, patch_size, lr_latent_channels, config)

        # --- Ablation Controls ---
        self.stream_mode = config.get('stream_mode', 'dual')  # 'dual' | 'lq_only'
        self.use_time_modulation = config.get('use_time_modulation', True)

        # --- Stream A: Frozen Residual ---
        self.base_proj = nn.Conv3d(
            lr_latent_channels, 
            base_model_dim, 
            kernel_size=patch_size, 
            stride=patch_size
        )
        
        # --- Stream B: Attention ---
        self.noisy_proj = nn.Conv3d(
            lr_latent_channels, 
            base_model_dim, 
            kernel_size=patch_size, 
            stride=patch_size
        )
        self.lq_proj = nn.Conv3d(
            lr_latent_channels, 
            base_model_dim, 
            kernel_size=patch_size, 
            stride=patch_size
        )
        
        # Learnable Window Query
        self.query_window_size = config.get('query_window_size', [1, 8, 8])
        self.window_query = nn.Parameter(torch.randn(1, base_model_dim, *self.query_window_size) * 0.02)
        
        # Time Modulation
        self.time_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(base_model_dim, base_model_dim * 2)
        )
        nn.init.zeros_(self.time_mlp[-1].weight)
        nn.init.zeros_(self.time_mlp[-1].bias)
        
        # Attention Block
        attn_config = config.get('attention', {})
        num_heads = attn_config.get('num_heads', base_model.num_heads // 2)
        
        # Use config qk_norm (default False for compatibility), not class default
        qk_norm = attn_config.get('qk_norm', False)
        
        self.attn = WanRoPECrossAttention(
            dim=base_model_dim,
            num_heads=num_heads,
            qk_norm=qk_norm,
            eps=base_model.eps
        )
        
        # Output Projection
        self.zero_out = nn.Linear(base_model_dim, base_model_dim)
        if config.get('zero_init_output', True):
            nn.init.zeros_(self.zero_out.weight)
            nn.init.zeros_(self.zero_out.bias)

        self.concat_noisy = True
        self.freqs = base_model.freqs

        # Freeze unused params to avoid DDP unused parameter error
        if self.stream_mode == 'lq_only':
            for module in [self.noisy_proj, self.lq_proj, self.time_mlp, self.attn, self.zero_out]:
                for p in module.parameters():
                    p.requires_grad = False
            self.window_query.requires_grad = False
        elif not self.use_time_modulation:
            for p in self.time_mlp.parameters():
                p.requires_grad = False

    def init_weights(self, base_patch_embed: nn.Module):
        base_weight = base_patch_embed.weight
        base_bias = base_patch_embed.bias

        if base_weight is not None and base_weight.shape[1] == self.lr_latent_channels:
            # Init Stream A
            self.base_proj.weight.data.copy_(base_weight.data)
            if base_bias is not None and self.base_proj.bias is not None:
                self.base_proj.bias.data.copy_(base_bias.data)

            # Init Stream B
            self.noisy_proj.weight.data.copy_(base_weight.data)
            self.lq_proj.weight.data.copy_(base_weight.data)

            if base_bias is not None:
                if self.noisy_proj.bias is not None: self.noisy_proj.bias.data.copy_(base_bias.data)
                if self.lq_proj.bias is not None: self.lq_proj.bias.data.copy_(base_bias.data)

            print(f"[StateAwareAdapter] Initialized Stream A + Stream B (Noisy/LQ) with RoPE.")
        else:
            nn.init.xavier_uniform_(self.base_proj.weight.flatten(1))
            nn.init.xavier_uniform_(self.noisy_proj.weight.flatten(1))
            nn.init.xavier_uniform_(self.lq_proj.weight.flatten(1))

    def forward(self, x_list: List[torch.Tensor], time_emb: Optional[torch.Tensor] = None) -> torch.Tensor:
        x_concat = torch.cat(x_list, dim=0) 
        b = x_concat.shape[0]
        d = self.dim
        
        mid = x_concat.shape[1] // 2
        x_noisy = x_concat[:, :mid]
        x_lq = x_concat[:, mid:]
        
        # 1. Main Path
        x_base = self.base_proj(x_lq)

        # --- Ablation: LQ only (skip Stream B entirely) ---
        if self.stream_mode == 'lq_only':
            return x_base

        # 2. Attention Path - Features
        feat_noisy = self.noisy_proj(x_noisy)
        feat_lq = self.lq_proj(x_lq)
        
        # Prepare grids for RoPE
        # Use LQ dimensions as reference
        t_l, h_l, w_l = feat_lq.shape[-3:]
        grid_sizes = torch.tensor([[t_l, h_l, w_l]] * b, device=x_concat.device, dtype=torch.long)
        
        # 3. Query Preparation
        q = self.window_query
        if self.use_time_modulation and time_emb is not None:
            mod = self.time_mlp(time_emb)
            scale, shift = mod.chunk(2, dim=1)
            scale = scale.view(b, d, 1, 1, 1)
            shift = shift.view(b, d, 1, 1, 1)
            q = q * (1 + scale) + shift
        else:
            q = q.repeat(b, 1, 1, 1, 1)
            
        qt, qh, qw = self.query_window_size
        rt, rh, rw = (t_l + qt - 1) // qt, (h_l + qh - 1) // qh, (w_l + qw - 1) // qw
        q_tile = q.repeat(1, 1, rt, rh, rw)[..., :t_l, :h_l, :w_l]
        q_flat = q_tile.flatten(2).transpose(1, 2)
        
        # Prepare Query Grid (Matches Key Grid spatially)
        grid_sizes_q = grid_sizes
        
        # Flatten features for context
        feat_noisy_flat = feat_noisy.flatten(2).transpose(1, 2)
        feat_lq_flat = feat_lq.flatten(2).transpose(1, 2)
        
        # 4. Attention
        chunk_size = self.config.get('control_chunk_size', 0)
        
        if chunk_size > 0 and t_l > chunk_size and not self.training:
            # === Temporal Chunking ===
            # Note: For StateAware, we must handle chunking carefully with RoPE.
            # We assume WanRoPECrossAttention handles q/k splitting internally if passed normally,
            # but here we are chunking the TIME dimension.
            
            # Since q and k are spatially aligned, we can just chunk them all together.
            
            # Reshape to separate time dimension
            spatial_len = h_l * w_l
            q_temporal = q_flat.view(b, t_l, spatial_len, d)
            n_temporal = feat_noisy_flat.view(b, t_l, spatial_len, d)
            l_temporal = feat_lq_flat.view(b, t_l, spatial_len, d)
            
            outputs = []
            for t_start in range(0, t_l, chunk_size):
                t_end = min(t_start + chunk_size, t_l)
                current_chunk_len = t_end - t_start
                
                # Queries for this chunk
                q_chunk = q_temporal[:, t_start:t_end].reshape(b, -1, d)
                
                # Context for this chunk (Noisy + LQ)
                # Tail handling logic from DisentangledAdapter
                if current_chunk_len < chunk_size:
                    # Shift back window for context stability
                    c_start = t_l - chunk_size
                    c_end = t_l
                    # But wait, Q is at t_start:t_end. If we shift K, they are misaligned!
                    # For Spatial Aware Attention, Q must match K spatially.
                    # So we cannot shift K without shifting Q.
                    # For chunking here, we just process the tail as is.
                    n_chunk = n_temporal[:, t_start:t_end]
                    l_chunk = l_temporal[:, t_start:t_end]
                else:
                    n_chunk = n_temporal[:, t_start:t_end]
                    l_chunk = l_temporal[:, t_start:t_end]
                
                n_chunk = n_chunk.reshape(b, -1, d)
                l_chunk = l_chunk.reshape(b, -1, d)
                
                # Make grid for this chunk
                # Note: RoPE depends on absolute position? 
                # Wan RoPE implementation usually starts from 0 for each call.
                # If we pass a chunk, it will get RoPE 0..ChunkSize.
                # This breaks global positional consistency if the model relies on absolute time.
                # But typically Video RoPE is relative or per-frame spatial + relative temporal.
                # Given window_size is small, local attention is fine.
                # But here we are doing global attention within the chunk.
                
                grid_chunk = torch.tensor([[current_chunk_len, h_l, w_l]] * b, device=x_concat.device, dtype=torch.long)
                
                out_chunk = self.attn(
                    q=q_chunk,
                    context=[n_chunk, l_chunk],
                    grid_sizes_q=grid_chunk,
                    grid_sizes_k=grid_chunk,
                    freqs=self.freqs.to(x_concat.device)
                )
                outputs.append(out_chunk)
            
            attn_out = torch.cat(outputs, dim=1)
            
        else:
            # Full sequence
            attn_out = self.attn(
                q=q_flat,
                context=[feat_noisy_flat, feat_lq_flat], # Passing list!
                grid_sizes_q=grid_sizes_q,
                grid_sizes_k=grid_sizes, # Shared grid for both parts
                freqs=self.freqs.to(x_concat.device)
            )
        
        attn_res = self.zero_out(attn_out)
        attn_res = attn_res.transpose(1, 2).reshape(b, d, t_l, h_l, w_l)
        
        return x_base + attn_res


class SimpleControlEmbedding(BaseControlEmbedding):
    """
    Standard ControlNet embedding: Concat -> Conv3d.
    Supports various initialization strategies via 'concat_noisy_ratio'.
    """
    def __init__(self, base_model_dim, patch_size, lr_latent_channels, config):
        super().__init__(base_model_dim, patch_size, lr_latent_channels, config)
        
        # Parse concat configuration
        # 'concat_noisy_ratio': 
        #   False/None -> No concat (LR only)
        #   True -> Concat (0.5 ratio)
        #   Float -> Concat (specified ratio)
        concat_config = config.get('concat_noisy_ratio', False)
        
        if concat_config is False or concat_config is None:
            self.concat_noisy = False
            self.init_ratio = 0.0
        else:
            self.concat_noisy = True
            if concat_config is True:
                self.init_ratio = 0.5
            else:
                self.init_ratio = float(concat_config)
        
        # Determine input channels
        # If concat: [Noisy(16) + LR(16)] = 32
        # Else: [LR(16)] = 16
        in_channels = lr_latent_channels * 2 if self.concat_noisy else lr_latent_channels
        
        self.conv = nn.Conv3d(
            in_channels=in_channels,
            out_channels=base_model_dim,
            kernel_size=patch_size,
            stride=patch_size
        )

    def init_weights(self, base_patch_embed: nn.Module):
        """Initialize weights from base model"""
        base_weight = base_patch_embed.weight
        base_bias = base_patch_embed.bias

        # 1. No Concat (LR Only)
        if not self.concat_noisy:
            if base_weight is not None and base_weight.shape == self.conv.weight.shape:
                self.conv.weight.data.copy_(base_weight.data)
                if base_bias is not None and self.conv.bias is not None:
                    self.conv.bias.data.copy_(base_bias.data)
            else:
                # Fallback initialization
                nn.init.xavier_uniform_(self.conv.weight.flatten(1))
                if self.conv.bias is not None:
                    nn.init.zeros_(self.conv.bias)
            return

        # 2. Concat [Noisy, LR]
        if base_weight is not None and base_weight.shape[1] == self.lr_latent_channels:
            r = self.init_ratio
            
            # Copy Noisy part
            self.conv.weight.data[:, :self.lr_latent_channels] = base_weight.data * r
            # Copy LR part
            self.conv.weight.data[:, self.lr_latent_channels:] = base_weight.data * (1.0 - r)
            
            # Copy bias
            if base_bias is not None and self.conv.bias is not None:
                self.conv.bias.data.copy_(base_bias.data)
                
            print(f"[ControlEmbedding] Initialized with [{r}*Noisy, {1.0-r}*LR]")
        else:
            print("[ControlEmbedding] Warning: Could not extract clean base weights. Using Xavier.")
            nn.init.xavier_uniform_(self.conv.weight.flatten(1))
            if self.conv.bias is not None:
                nn.init.zeros_(self.conv.bias)

    def forward(self, x_list: List[torch.Tensor], time_emb: Optional[torch.Tensor] = None) -> torch.Tensor:
        # ControlNetModule's process_control_patch_embedding passes x_list as [u_in] (a list containing one tensor).
        # We need to extract this single tensor.
        x = x_list[0] if isinstance(x_list, list) else x_list
        return self.conv(x)


class AdaLNControlEmbedding(SimpleControlEmbedding):
    """
    ControlNet embedding with Time-Aware AdaLN Modulation.
    Applies channel-wise scale and shift based on time embedding.
    """
    def __init__(self, base_model_dim, patch_size, lr_latent_channels, config):
        super().__init__(base_model_dim, patch_size, lr_latent_channels, config)
        
        # Input dim for time_mlp must match base_model_dim.
        time_input_dim = base_model_dim
        
        self.time_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_input_dim, 2 * base_model_dim)
        )
        
        # Initialize MLP output to zero (Identity modulation)
        nn.init.zeros_(self.time_mlp[1].weight)
        nn.init.zeros_(self.time_mlp[1].bias)

    def forward(self, x_list: List[torch.Tensor], time_emb: Optional[torch.Tensor] = None) -> torch.Tensor:
        # 1. Base Convolution (Concat -> Conv)
        x = super().forward(x_list)
        
        # 2. Time Modulation
        if time_emb is not None:
            # time_emb: [B, dim]
            # x: [B, dim, T, H, W]
            
            style = self.time_mlp(time_emb) # [B, 2*dim]
            scale, shift = style.chunk(2, dim=1) # [B, dim], [B, dim]
            
            # Reshape for broadcasting [B, dim, 1, 1, 1]
            scale = scale.view(scale.size(0), scale.size(1), 1, 1, 1)
            shift = shift.view(shift.size(0), shift.size(1), 1, 1, 1)
            
            # Apply Modulation
            x = x * (1 + scale) + shift
            
        return x


class DualStreamControlEmbedding(BaseControlEmbedding):
    """
    Explicit Dual-Stream Embedding with Time-Aware Mixing.
    Path A: Conv3d(Noisy)
    Path B: Conv3d(LR)
    Mixing: w_n(t) * A + w_l(t) * B
    """
    def __init__(self, base_model_dim, patch_size, lr_latent_channels, config):
        super().__init__(base_model_dim, patch_size, lr_latent_channels, config)
        
        # Two independent streams for Noisy and LR
        self.conv_noisy = nn.Conv3d(lr_latent_channels, base_model_dim, kernel_size=patch_size, stride=patch_size)
        self.conv_lr = nn.Conv3d(lr_latent_channels, base_model_dim, kernel_size=patch_size, stride=patch_size)
        
        # This module will always concatenate (logically split later)
        self.concat_noisy = True 
        # Initial static mixing ratio, to be modulated by time_mlp
        self.init_ratio = float(config.get('concat_noisy_ratio', 0.5))
        
        # Time Mixing MLP
        # Input dim for time_mlp must match base_model_dim.
        time_input_dim = base_model_dim
        
        self.time_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_input_dim, 2 * base_model_dim)
        )
        
        # Initialize MLP output to zero (no initial dynamic modulation)
        nn.init.zeros_(self.time_mlp[1].weight)
        nn.init.zeros_(self.time_mlp[1].bias)

    def init_weights(self, base_patch_embed: nn.Module):
        """Initialize weights for both streams from base model"""
        base_weight, base_bias = base_patch_embed.weight, base_patch_embed.bias

        if base_weight is not None and base_weight.shape[1] == self.lr_latent_channels:
            # Initialize both streams with base weights
            # Static ratio applied only if time_emb is None
            self.conv_noisy.weight.data.copy_(base_weight.data)
            if base_bias is not None and self.conv_noisy.bias is not None:
                self.conv_noisy.bias.data.copy_(base_bias.data)
                
            self.conv_lr.weight.data.copy_(base_weight.data)
            if base_bias is not None and self.conv_lr.bias is not None:
                self.conv_lr.bias.data.copy_(base_bias.data)
                
            print(f"[DualStreamEmbedding] Initialized both streams with Base weights. Static mixing ratio: {self.init_ratio}")
        else:
            print("[DualStreamEmbedding] Warning: Could not extract clean base weights. Using Xavier.")
            nn.init.xavier_uniform_(self.conv_noisy.weight.flatten(1))
            nn.init.xavier_uniform_(self.conv_lr.weight.flatten(1))
            if self.conv_noisy.bias is not None: nn.init.zeros_(self.conv_noisy.bias)
            if self.conv_lr.bias is not None: nn.init.zeros_(self.conv_lr.bias)


    def forward(self, x_list: List[torch.Tensor], time_emb: Optional[torch.Tensor] = None) -> torch.Tensor:
        # x_list is a list of [1, C, T, H, W] tensors (single sample per batch)
        # ControlNetModule's process_control_patch_embedding passes concatenated tensor.
        # We need to split the input tensor.
        x_concat_batched = torch.cat(x_list, dim=0) # [B, C_in, T, H, W]
        
        # Split channels
        channels = x_concat_batched.shape[1]
        mid = channels // 2 # Assumes C_in = 2 * lr_latent_channels
        
        noisy_input = x_concat_batched[:, :mid, ...]
        lr_input = x_concat_batched[:, mid:, ...]
        
        # Embed each stream
        feat_n = self.conv_noisy(noisy_input)
        feat_l = self.conv_lr(lr_input)
        
        # Mix features based on time embedding
        if time_emb is not None:
            # time_emb: [B, dim]
            weights = self.time_mlp(time_emb) # [B, 2*dim]
            w_n_delta, w_l_delta = weights.chunk(2, dim=1) # [B, dim], [B, dim]
            
            # Reshape for broadcasting [B, dim, 1, 1, 1]
            w_n_delta = w_n_delta.view(w_n_delta.size(0), w_n_delta.size(1), 1, 1, 1)
            w_l_delta = w_l_delta.view(w_l_delta.size(0), w_l_delta.size(1), 1, 1, 1)
            
            # Apply static ratio baseline + dynamic delta
            # Initialized to zero, so starts at static ratio
            w_n = self.init_ratio + w_n_delta 
            w_l = (1.0 - self.init_ratio) + w_l_delta
            
            x = feat_n * w_n + feat_l * w_l
        else:
            # Fallback to static mixing if no time_emb (e.g., during inference without time_emb passed)
            x = feat_n * self.init_ratio + feat_l * (1.0 - self.init_ratio)
            
        return x


class SpatialAdaptiveDualStreamEmbedding(BaseControlEmbedding):
    """
    Spatial Adaptive Dual-Stream Embedding.
    Uses a lightweight FCN (WeightNet) to compute pixel-wise fusion weights 
    for Noisy and LR streams, combined with global time-dependent bias.
    """
    def __init__(self, base_model_dim, patch_size, lr_latent_channels, config):
        super().__init__(base_model_dim, patch_size, lr_latent_channels, config)
        
        # 1. Backbone Feature Extractors (Can be frozen)
        self.conv_noisy = nn.Conv3d(lr_latent_channels, base_model_dim, kernel_size=patch_size, stride=patch_size)
        self.conv_lr = nn.Conv3d(lr_latent_channels, base_model_dim, kernel_size=patch_size, stride=patch_size)
        
        self.freeze_backbone = config.get('freeze_backbone', True)
        self.concat_noisy = True # Always logically concat

        # 2. WeightNet (Shared FCN for spatial scoring)
        # Structure: Dim -> Bottleneck(64) -> Context(64) -> Score(1)
        weightnet_dim = config.get('weightnet_dim', 64)
        
        self.weight_net = nn.Sequential(
            # Layer 1: Bottleneck (1x1)
            nn.Conv3d(base_model_dim, weightnet_dim, kernel_size=1),
            nn.SiLU(),
            # Layer 2: Spatial Context (3x3, same padding)
            nn.Conv3d(weightnet_dim, weightnet_dim, kernel_size=3, padding=1),
            nn.SiLU(),
            # Layer 3: Score (1x1)
            nn.Conv3d(weightnet_dim, 1, kernel_size=1)
        )
        
        # Zero init score layer to ensure neutral start
        nn.init.zeros_(self.weight_net[-1].weight)
        nn.init.zeros_(self.weight_net[-1].bias)

        # 3. Global Time Bias
        # Input dim matches base_model_dim
        time_input_dim = base_model_dim
        
        self.time_bias_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_input_dim, 2) # Outputs [bias_n, bias_l]
        )
        
        # Zero init bias to ensure neutral start
        nn.init.zeros_(self.time_bias_mlp[-1].weight)
        nn.init.zeros_(self.time_bias_mlp[-1].bias)

    def init_weights(self, base_patch_embed: nn.Module):
        """Initialize backbone from base model"""
        base_weight, base_bias = base_patch_embed.weight, base_patch_embed.bias

        if base_weight is not None and base_weight.shape[1] == self.lr_latent_channels:
            # Copy weights to both streams
            self.conv_noisy.weight.data.copy_(base_weight.data)
            if base_bias is not None and self.conv_noisy.bias is not None:
                self.conv_noisy.bias.data.copy_(base_bias.data)

            self.conv_lr.weight.data.copy_(base_weight.data)
            if base_bias is not None and self.conv_lr.bias is not None:
                self.conv_lr.bias.data.copy_(base_bias.data)

            print(f"[SpatialAdaptive] Initialized backbones from Base weights. Frozen: {self.freeze_backbone}")
        else:
            print("[SpatialAdaptive] Warning: Could not extract clean base weights. Using Xavier.")
            nn.init.xavier_uniform_(self.conv_noisy.weight.flatten(1))
            nn.init.xavier_uniform_(self.conv_lr.weight.flatten(1))
            if self.conv_noisy.bias is not None: nn.init.zeros_(self.conv_noisy.bias)
            if self.conv_lr.bias is not None: nn.init.zeros_(self.conv_lr.bias)
            
        # Freeze backbone if requested
        if self.freeze_backbone:
            for p in self.conv_noisy.parameters(): p.requires_grad = False
            for p in self.conv_lr.parameters(): p.requires_grad = False

    def forward(self, x_list: List[torch.Tensor], time_emb: Optional[torch.Tensor] = None) -> torch.Tensor:
        # x_list is list of tensors [1, C, T, H, W]
        x_concat_batched = torch.cat(x_list, dim=0) # [B, C_in, T, H, W]
        
        # Split channels
        mid = x_concat_batched.shape[1] // 2
        noisy_input = x_concat_batched[:, :mid, ...]
        lr_input = x_concat_batched[:, mid:, ...]
        
        # 1. Feature Extraction
        feat_n = self.conv_noisy(noisy_input) # [B, D, T, H, W]
        feat_l = self.conv_lr(lr_input)       # [B, D, T, H, W]
        
        # 2. Spatial Scoring (Shared WeightNet)
        score_n = self.weight_net(feat_n) # [B, 1, T, H, W]
        score_l = self.weight_net(feat_l) # [B, 1, T, H, W]
        
        # 3. Global Time Bias
        if time_emb is not None:
            # time_emb: [B, D] -> [B, 2]
            biases = self.time_bias_mlp(time_emb)
            bias_n, bias_l = biases.chunk(2, dim=1) # [B, 1] each
            
            # Reshape for broadcasting [B, 1, 1, 1, 1]
            bias_n = bias_n.view(bias_n.size(0), 1, 1, 1, 1)
            bias_l = bias_l.view(bias_l.size(0), 1, 1, 1, 1)
            
            score_n = score_n + bias_n
            score_l = score_l + bias_l
            
        # 4. Softmax Normalization
        # Stack scores to apply softmax across streams
        # scores: [B, 2, T, H, W]
        scores = torch.cat([score_n, score_l], dim=1)
        weights = torch.softmax(scores, dim=1)
        
        w_n = weights[:, 0:1, ...] # [B, 1, T, H, W]
        w_l = weights[:, 1:2, ...] # [B, 1, T, H, W]
        
        # 5. Weighted Fusion
        out = w_n * feat_n + w_l * feat_l
        
        return out


class AttentionBasedDualStreamEmbedding(BaseControlEmbedding):
    """
    Advanced Attention-Based Dual-Stream Embedding.
    1. Concat Noisy & LR latents
    2. Project to model dimension via Conv3d
    3. Process via a 3D Window Self-Attention block
    4. Zero-initialized output
    """
    def __init__(self, base_model_dim, patch_size, lr_latent_channels, config, base_model):
        super().__init__(base_model_dim, patch_size, lr_latent_channels, config)
        
        # 1. Input Projection (Concat -> Dim)
        # in_channels = 16 (Noisy) + 16 (LR) = 32
        self.proj = nn.Conv3d(
            lr_latent_channels * 2, 
            base_model_dim, 
            kernel_size=patch_size, 
            stride=patch_size
        )
        
        # 2. Attention Block Configuration
        attn_config = config.get('attention', {})
        num_heads = attn_config.get('num_heads', base_model.num_heads // 2) # Default half of base
        window_size = attn_config.get('window_size', [-1, 8, 8]) # Default local spatial window
        
        # Dynamically get WanSelfAttention class from base model components
        # This ensures version compatibility with Wan2.1 / Wan2.2
        SelfAttnClass = base_model.blocks[0].self_attn.__class__
        
        self.attn = SelfAttnClass(
            dim=base_model_dim,
            num_heads=num_heads,
            window_size=window_size,
            qk_norm=False, # Per user request
            eps=base_model.eps
        )
        
        # Store metadata
        self.concat_noisy = True
        self.init_ratio = 0.5 # Logical baseline
        self.freqs = base_model.freqs # Reuse base model's RoPE freqs

    def init_weights(self, base_patch_embed: nn.Module):
        """Initialize projection from base model"""
        # Handle LR Fusion wrapper
        base_weight = base_patch_embed.weight

        if base_weight is not None and base_weight.shape[1] == self.lr_latent_channels:
            # Initialize proj by splitting base weights across Noisy and LR streams
            # [Dim, 16, T, H, W] -> [Dim, 32, T, H, W]
            self.proj.weight.data[:, :self.lr_latent_channels] = base_weight.data * 0.5
            self.proj.weight.data[:, self.lr_latent_channels:] = base_weight.data * 0.5
            print(f"[AttentionFusion] Initialized projection from Base weights.")
        else:
            nn.init.xavier_uniform_(self.proj.weight.flatten(1))
            print(f"[AttentionFusion] Warning: Base weights mismatch. Using Xavier.")

    def forward(self, x_list: List[torch.Tensor], time_emb: Optional[torch.Tensor] = None) -> torch.Tensor:
        # x_list is list of [1, 2*C, T, H, W]
        x_concat = torch.cat(x_list, dim=0) # [B, 2*C, T, H, W]
        
        # 1. Project to Latent Space
        x = self.proj(x_concat) # [B, D, T_l, H_l, W_l]
        
        # 2. Prepare for Attention (Flatten & Grid)
        b, d, t, h, w = x.shape
        grid_sizes = torch.tensor([[t, h, w]] * b, device=x.device, dtype=torch.long)
        seq_lens = torch.tensor([t * h * w] * b, device=x.device, dtype=torch.long)
        
        # Flatten: [B, D, L] -> [B, L, D]
        x = x.flatten(2).transpose(1, 2)
        
        # 3. Apply Attention (Self-Fusion)
        # Note: We pass freqs for RoPE alignment
        x = self.attn(x, seq_lens, grid_sizes, self.freqs.to(x.device))
        
        # 4. Restore Shape: [B, L, D] -> [B, D, T_l, H_l, W_l]
        x = x.transpose(1, 2).reshape(b, d, t, h, w)
        
        return x


class FrozenAdapterAttentionEmbedding(BaseControlEmbedding):
    """
    Frozen Adapter + Learnable Window Query Cross-Attention with Time Modulation.
    
    Path A (Main): Frozen projection of LR latents (Stability)
    Path B (Fusion): Time-Aware Learnable Query Cross-Attending to [Noisy, LR]
    
    Output = Path A + ZeroLinear(Path B)
    """
    def __init__(self, base_model_dim, patch_size, lr_latent_channels, config, base_model):
        super().__init__(base_model_dim, patch_size, lr_latent_channels, config)
        
        # --- Path A: Frozen Adapter (LR Base) ---
        self.base_proj = nn.Conv3d(
            lr_latent_channels, 
            base_model_dim, 
            kernel_size=patch_size, 
            stride=patch_size
        )
        
        # --- Path B: Attention Fusion ---
        
        # 1. Context Projection (Noisy + LR -> Dim)
        self.ctx_proj = nn.Conv3d(
            lr_latent_channels * 2, 
            base_model_dim, 
            kernel_size=patch_size, 
            stride=patch_size
        )
        
        # 2. Learnable Window Query
        self.query_window_size = config.get('query_window_size', [1, 8, 8])
        self.window_query = nn.Parameter(torch.randn(1, base_model_dim, *self.query_window_size) * 0.02)
        
        # 3. Time Modulation for Query (AdaLN style)
        self.time_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(base_model_dim, base_model_dim * 2)
        )
        # Zero init to start as identity mapping
        nn.init.zeros_(self.time_mlp[-1].weight)
        nn.init.zeros_(self.time_mlp[-1].bias)
        
        # 4. Cross-Attention Block
        attn_config = config.get('attention', {})
        num_heads = attn_config.get('num_heads', base_model.num_heads // 2) 
        window_size = attn_config.get('window_size', [-1, 8, 8]) 
        
        # Dynamically get WanCrossAttention class
        CrossAttnClass = base_model.blocks[0].cross_attn.__class__
        
        self.attn = CrossAttnClass(
            dim=base_model_dim,
            num_heads=num_heads,
            window_size=window_size,
            qk_norm=False,
            eps=base_model.eps
        )
        
        # 5. Zero-Initialized Output for Path B
        self.zero_out = nn.Linear(base_model_dim, base_model_dim)
        nn.init.zeros_(self.zero_out.weight)
        nn.init.zeros_(self.zero_out.bias)
        
        # Metadata
        self.concat_noisy = True
        self.freqs = base_model.freqs

    def init_weights(self, base_patch_embed: nn.Module):
        """Initialize projections"""
        base_weight = base_patch_embed.weight
        base_bias = base_patch_embed.bias

        if base_weight is not None and base_weight.shape[1] == self.lr_latent_channels:
            # Init Path A (Frozen)
            self.base_proj.weight.data.copy_(base_weight.data)
            if base_bias is not None and self.base_proj.bias is not None:
                self.base_proj.bias.data.copy_(base_bias.data)
            for p in self.base_proj.parameters():
                p.requires_grad = False
                
            # Init Path B Context Proj
            self.ctx_proj.weight.data[:, :self.lr_latent_channels] = base_weight.data * 0.5
            self.ctx_proj.weight.data[:, self.lr_latent_channels:] = base_weight.data * 0.5
            
            print(f"[FrozenAdapter] Initialized with Time Modulation Support.")
        else:
            nn.init.xavier_uniform_(self.base_proj.weight.flatten(1))
            nn.init.xavier_uniform_(self.ctx_proj.weight.flatten(1))

    def forward(self, x_list: List[torch.Tensor], time_emb: Optional[torch.Tensor] = None) -> torch.Tensor:
        # x_list is list of [1, 2*C, T, H, W]
        x_concat = torch.cat(x_list, dim=0) 
        b = x_concat.shape[0]
        d = self.dim
        
        # --- Path A: Main (Frozen LR) ---
        mid = x_concat.shape[1] // 2
        x_base = self.base_proj(x_concat[:, mid:]) 
        
        # --- Path B: Attention Fusion ---
        # 1. Prepare Context (Key/Value)
        x_ctx = self.ctx_proj(x_concat) 
        t_l, h_l, w_l = x_ctx.shape[-3:]
        x_ctx_flat = x_ctx.flatten(2).transpose(1, 2)
        
        # 2. Time-Aware Query Modulation
        # self.window_query: [1, D, qt, qh, qw]
        q = self.window_query # [1, D, qt, qh, qw]
        
        if time_emb is not None:
            # time_emb is [B, D]. Note: WanVSRModule ensures it is on correct device.
            # Map time to scale/shift parameters
            mod = self.time_mlp(time_emb) # [B, 2*D]
            scale, shift = mod.chunk(2, dim=1) # [B, D]
            
            # Apply AdaLN modulation to the base query pattern
            # Reshape for broadcasting over the window grid
            scale = scale.view(b, d, 1, 1, 1)
            shift = shift.view(b, d, 1, 1, 1)
            q = q * (1 + scale) + shift # [B, D, qt, qh, qw]
        else:
            # Fallback for inference without time (rare)
            q = q.repeat(b, 1, 1, 1, 1)

        # 3. Query Tiling
        qt, qh, qw = self.query_window_size
        rt = (t_l + qt - 1) // qt
        rh = (h_l + qh - 1) // qh
        rw = (w_l + qw - 1) // qw
        
        q_tile = q.repeat(1, 1, rt, rh, rw)
        q_tile = q_tile[..., :t_l, :h_l, :w_l] 
        q_flat = q_tile.flatten(2).transpose(1, 2)
        
        # 4. Apply Cross-Attention
        chunk_size = self.config.get('control_chunk_size', 0)
        
        if chunk_size > 0 and t_l > chunk_size and not self.training:
            # === Intra-Adapter Temporal Chunking (Scheme B) ===
            # Reshape to separate time dimension for chunking
            # q_flat: [B, T*H*W, D] -> [B, T, H*W, D]
            # x_ctx_flat: [B, T*H*W, D] -> [B, T, H*W, D]
            q_temporal = q_flat.view(b, t_l, h_l * w_l, d)
            ctx_temporal = x_ctx_flat.view(b, t_l, h_l * w_l, d)
            
            outputs = []
            for t_start in range(0, t_l, chunk_size):
                t_end = min(t_start + chunk_size, t_l)
                
                # Queries for this chunk: [B, T_chunk, H*W, D] -> [B, T_chunk*H*W, D]
                q_chunk = q_temporal[:, t_start:t_end].reshape(b, -1, d)
                
                # Context for this chunk (Scheme B: ensure full chunk size context if possible)
                if t_end - t_start < chunk_size:
                    # Tail handling: take last chunk_size frames to keep attention distribution consistent
                    ctx_chunk_frames = ctx_temporal[:, -chunk_size:]
                else:
                    ctx_chunk_frames = ctx_temporal[:, t_start:t_end]
                
                ctx_chunk = ctx_chunk_frames.reshape(b, -1, d)
                
                # Context lens for this chunk (tokens in context)
                c_lens_chunk = torch.tensor([ctx_chunk.size(1)] * b, device=x_concat.device, dtype=torch.long)
                
                # Run attention for this chunk
                out_chunk = self.attn(
                    x=q_chunk, 
                    context=ctx_chunk, 
                    context_lens=c_lens_chunk 
                )
                outputs.append(out_chunk)
            
            # Concatenate all chunks back: [B, T_total*H*W, D]
            attn_out = torch.cat(outputs, dim=1)
        else:
            # Standard full-sequence attention
            context_lens = torch.tensor([t_l * h_l * w_l] * b, device=x_concat.device, dtype=torch.long)
            attn_out = self.attn(
                x=q_flat, 
                context=x_ctx_flat, 
                context_lens=context_lens 
            )
        
        # 5. Zero Linear & Residual
        attn_res = self.zero_out(attn_out)
        attn_res = attn_res.transpose(1, 2).reshape(b, d, t_l, h_l, w_l)
        
        # --- Final Fusion ---
        out = x_base + attn_res
        
        return out


class DisentangledFrozenAdapterAttentionEmbedding(BaseControlEmbedding):
    """
    Dual Stream Adapter with Disentangled Attention.
    
    Structure:
    - Stream A (Main/Residual): Frozen projection of LR latents (Stability)
    - Stream B (Attention):
        - Path 1: Noisy Latent Projection (Trainable) -> Key/Value 1
        - Path 2: LR Latent Projection (Trainable) -> Key/Value 2
        - Query: Time-Modulated Learnable Window Query
        - Cross-Attention: Query attends to Concat([KV1, KV2])
    
    Why: 
    - Allows the attention mechanism to explicitly choose between looking at 
      the Noisy State (Consistency) or the LR Input (Texture/Detail).
    - Enhances interpretability (saliency on KV1 vs KV2).
    """
    def __init__(self, base_model_dim, patch_size, lr_latent_channels, config, base_model):
        super().__init__(base_model_dim, patch_size, lr_latent_channels, config)

        # --- Ablation Controls ---
        self.stream_mode = config.get('stream_mode', 'dual')  # 'dual' | 'lq_only'
        self.use_time_modulation = config.get('use_time_modulation', True)

        # --- Stream A: Main Residual (Frozen) ---
        self.base_proj = nn.Conv3d(
            lr_latent_channels, 
            base_model_dim, 
            kernel_size=patch_size, 
            stride=patch_size
        )
        
        # --- Stream B: Disentangled Context ---
        
        # 1. Noisy Stream Projection
        self.noisy_proj = nn.Conv3d(
            lr_latent_channels,
            base_model_dim,
            kernel_size=patch_size,
            stride=patch_size
        )

        # 2. LR Stream Projection
        self.lq_proj = nn.Conv3d(
            lr_latent_channels,
            base_model_dim,
            kernel_size=patch_size,
            stride=patch_size
        )
        
        # 3. Learnable Window Query
        self.query_window_size = config.get('query_window_size', [1, 8, 8])
        self.window_query = nn.Parameter(torch.randn(1, base_model_dim, *self.query_window_size) * 0.02)
        
        # 4. Time Modulation for Query
        self.time_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(base_model_dim, base_model_dim * 2)
        )
        nn.init.zeros_(self.time_mlp[-1].weight)
        nn.init.zeros_(self.time_mlp[-1].bias)
        
        # 5. Cross-Attention Block
        attn_config = config.get('attention', {})
        num_heads = attn_config.get('num_heads', base_model.num_heads // 2) 
        window_size = attn_config.get('window_size', [-1, 8, 8]) 
        
        CrossAttnClass = base_model.blocks[0].cross_attn.__class__
        
        self.attn = CrossAttnClass(
            dim=base_model_dim,
            num_heads=num_heads,
            window_size=window_size,
            qk_norm=False,
            eps=base_model.eps
        )
        
        # 6. Output Projection
        self.zero_out = nn.Linear(base_model_dim, base_model_dim)
        if config.get('zero_init_output', True):
            nn.init.zeros_(self.zero_out.weight)
            nn.init.zeros_(self.zero_out.bias)

        # Metadata
        self.concat_noisy = True # Needs both inputs
        self.freqs = base_model.freqs

        # Freeze unused params to avoid DDP unused parameter error
        if self.stream_mode == 'lq_only':
            for module in [self.noisy_proj, self.lq_proj, self.time_mlp, self.attn, self.zero_out]:
                for p in module.parameters():
                    p.requires_grad = False
            self.window_query.requires_grad = False
        elif not self.use_time_modulation:
            for p in self.time_mlp.parameters():
                p.requires_grad = False

    def init_weights(self, base_patch_embed: nn.Module):
        """Initialize projections"""
        base_weight = base_patch_embed.weight
        base_bias = base_patch_embed.bias

        if base_weight is not None and base_weight.shape[1] == self.lr_latent_channels:
            # Init Stream A (Frozen Residual)
            self.base_proj.weight.data.copy_(base_weight.data)
            if base_bias is not None and self.base_proj.bias is not None:
                self.base_proj.bias.data.copy_(base_bias.data)
            for p in self.base_proj.parameters():
                p.requires_grad = False
                
            # Init Stream B (Trainable Contexts)
            # Initialize both from the base model's patch embedding
            # This gives them a good starting point for feature extraction
            self.noisy_proj.weight.data.copy_(base_weight.data)
            self.lq_proj.weight.data.copy_(base_weight.data)
            
            if base_bias is not None:
                if self.noisy_proj.bias is not None: self.noisy_proj.bias.data.copy_(base_bias.data)
                if self.lq_proj.bias is not None: self.lq_proj.bias.data.copy_(base_bias.data)
            
            print(f"[DisentangledAdapter] Initialized. Stream A Frozen. Stream B (Noisy/LQ) Trainable.")
        else:
            nn.init.xavier_uniform_(self.base_proj.weight.flatten(1))
            nn.init.xavier_uniform_(self.noisy_proj.weight.flatten(1))
            nn.init.xavier_uniform_(self.lq_proj.weight.flatten(1))

    def forward(self, x_list: List[torch.Tensor], time_emb: Optional[torch.Tensor] = None) -> torch.Tensor:
        # x_list is list of [1, 2*C, T, H, W] because ControlNetModule concatenates them before calling forward
        # But wait! ControlNetModule passes `x_list` directly to `process_control_patch_embedding`?
        # Let's check ControlNetModule logic.
        # Actually, in standard ControlNetModule logic (process_control_patch_embedding), 
        # it calls self.control_patch_embedding(x_list, time_context).
        # AND it prepares x_list based on `concat_noisy`.
        
        # If concat_noisy=True, x_list passed here is actually a single tensor [B, 2*C, T, H, W] (concatenated).
        # We need to split it back because we want separate projections.
        
        x_concat = torch.cat(x_list, dim=0)
        b = x_concat.shape[0]
        d = self.dim

        # Split inputs
        # Assuming [Noisy, LR] order
        mid = x_concat.shape[1] // 2
        x_noisy = x_concat[:, :mid]
        x_lq = x_concat[:, mid:]

        # --- Stream A: Main (Frozen LR) ---
        x_base = self.base_proj(x_lq)

        # --- Ablation: LQ only (skip Stream B entirely) ---
        if self.stream_mode == 'lq_only':
            return x_base

        # --- Stream B: Attention Fusion ---
        
        # 1. Project Contexts Independently
        feat_noisy = self.noisy_proj(x_noisy) # [B, D, T, H, W]
        feat_lq = self.lq_proj(x_lq)          # [B, D, T, H, W]
        
        # Flatten for Attention: [B, D, T, H, W] -> [B, L, D]
        feat_noisy_flat = feat_noisy.flatten(2).transpose(1, 2)
        feat_lq_flat = feat_lq.flatten(2).transpose(1, 2)
        
        # 2. Concat in Sequence Dimension (The Core of Dual Stream)
        # [B, L_noisy + L_lq, D]
        x_ctx_flat = torch.cat([feat_noisy_flat, feat_lq_flat], dim=1)
        
        # 3. Time-Aware Query Modulation (Same as before)
        q = self.window_query # [1, D, qt, qh, qw]

        if self.use_time_modulation and time_emb is not None:
            mod = self.time_mlp(time_emb) # [B, 2*D]
            scale, shift = mod.chunk(2, dim=1)
            scale = scale.view(b, d, 1, 1, 1)
            shift = shift.view(b, d, 1, 1, 1)
            q = q * (1 + scale) + shift
        else:
            q = q.repeat(b, 1, 1, 1, 1)

        # 4. Query Tiling
        t_l, h_l, w_l = feat_lq.shape[-3:] # Use LQ shape as reference
        qt, qh, qw = self.query_window_size
        rt = (t_l + qt - 1) // qt
        rh = (h_l + qh - 1) // qh
        rw = (w_l + qw - 1) // qw
        
        q_tile = q.repeat(1, 1, rt, rh, rw)
        q_tile = q_tile[..., :t_l, :h_l, :w_l] 
        q_flat = q_tile.flatten(2).transpose(1, 2)
        
        # 5. Apply Cross-Attention
        chunk_size = self.config.get('control_chunk_size', 0)
        
        if chunk_size > 0 and t_l > chunk_size and not self.training:
            # === Intra-Adapter Temporal Chunking ===
            # We need to handle the Dual Context (Noisy + LR) correctly.
            # Context is [Noisy_Chunk, LR_Chunk].
            # Structure: x_ctx_flat is [Noisy_0...Noisy_T, LR_0...LR_T]
            # This makes simple slicing hard because T are separated.
            
            # Re-structure context to [B, 2, T, HW, D] to make chunking easier
            seq_len_single = t_l * h_l * w_l
            spatial_len = h_l * w_l
            
            # [B, 2, T, HW, D]
            ctx_reshaped = torch.stack([
                feat_noisy_flat.view(b, t_l, spatial_len, d),
                feat_lq_flat.view(b, t_l, spatial_len, d)
            ], dim=1)
            
            q_temporal = q_flat.view(b, t_l, spatial_len, d)
            
            outputs = []
            for t_start in range(0, t_l, chunk_size):
                t_end = min(t_start + chunk_size, t_l)
                
                # Query Chunk
                q_chunk = q_temporal[:, t_start:t_end].reshape(b, -1, d)
                
                # Context Chunk
                if t_end - t_start < chunk_size:
                    # Tail handling (Shift back)
                    ctx_frames = ctx_reshaped[:, :, -chunk_size:, :, :]
                else:
                    ctx_frames = ctx_reshaped[:, :, t_start:t_end, :, :]
                
                # Flatten Context Chunk: [B, 2, T_c, HW, D] -> [B, 2*T_c*HW, D]
                # We want [Noisy_Chunk_Flat, LR_Chunk_Flat]
                ctx_chunk = ctx_frames.view(b, -1, d)
                
                c_lens_chunk = torch.tensor([ctx_chunk.size(1)] * b, device=x_concat.device, dtype=torch.long)
                
                out_chunk = self.attn(
                    x=q_chunk, 
                    context=ctx_chunk, 
                    context_lens=c_lens_chunk 
                )
                outputs.append(out_chunk)
            
            attn_out = torch.cat(outputs, dim=1)
        else:
            # Standard full-sequence attention
            # Context length is now 2 * L
            context_lens = torch.tensor([x_ctx_flat.size(1)] * b, device=x_concat.device, dtype=torch.long)
            attn_out = self.attn(
                x=q_flat, 
                context=x_ctx_flat, 
                context_lens=context_lens 
            )
        
        # 6. Zero Linear & Residual
        attn_res = self.zero_out(attn_out)
        attn_res = attn_res.transpose(1, 2).reshape(b, d, t_l, h_l, w_l)
        
        out = x_base + attn_res
        
        return out


def build_control_embedding(config: Dict[str, Any],
                            base_model_dim: int,
                            patch_size: tuple,
                            lr_latent_channels: int,
                            base_model: Optional[nn.Module] = None) -> BaseControlEmbedding:
    """Factory function for control embeddings"""
    
    # Check for 'embedding' sub-config, or fallback to root config (legacy)
    embed_config = config.get('embedding', config)
    embed_type = embed_config.get('type', 'simple')
    
    if embed_type == 'simple':
        return SimpleControlEmbedding(base_model_dim, patch_size, lr_latent_channels, embed_config)
    elif embed_type == 'adaln':
        return AdaLNControlEmbedding(base_model_dim, patch_size, lr_latent_channels, embed_config)
    elif embed_type == 'dual_stream':
        return DualStreamControlEmbedding(base_model_dim, patch_size, lr_latent_channels, embed_config)
    elif embed_type == 'spatial_adaptive':
        return SpatialAdaptiveDualStreamEmbedding(base_model_dim, patch_size, lr_latent_channels, embed_config)
    elif embed_type == 'attention_fusion':
        assert base_model is not None, "attention_fusion requires base_model"
        return AttentionBasedDualStreamEmbedding(base_model_dim, patch_size, lr_latent_channels, embed_config, base_model)
    elif embed_type == 'frozen_adapter_attention':
        assert base_model is not None, "frozen_adapter_attention requires base_model"
        return FrozenAdapterAttentionEmbedding(base_model_dim, patch_size, lr_latent_channels, embed_config, base_model)
    elif embed_type == 'disentangled_frozen_adapter_attention':
        assert base_model is not None, "disentangled_frozen_adapter_attention requires base_model"
        return DisentangledFrozenAdapterAttentionEmbedding(base_model_dim, patch_size, lr_latent_channels, embed_config, base_model)
    elif embed_type == 'state_aware_attention':
        assert base_model is not None, "state_aware_attention requires base_model"
        return StateAwareAttentionEmbedding(base_model_dim, patch_size, lr_latent_channels, embed_config, base_model)
    else:
        raise ValueError(f"Unknown control embedding type: {embed_type}")
