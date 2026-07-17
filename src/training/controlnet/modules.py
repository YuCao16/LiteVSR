"""
ControlNet related modules for WanVSR
"""

import torch
import torch.nn as nn
from typing import Dict, Any, List, Optional

from wan.modules.model import WanModel, WanAttentionBlock, WanLayerNorm, WanSelfAttention
from .lora import WanSelfAttentionWithLoRA
from .utils import parse_control_blocks
from .embeddings import build_control_embedding


class ZeroLinearLoRA(nn.Module):
    """
    LoRA-based zero linear for parameter-efficient ControlNet bridge.

    Instead of full nn.Linear(dim, dim), uses low-rank decomposition:
    output = up(down(x)) where down: dim→rank, up: rank→dim

    Parameter savings:
    - Full: dim^2 = 2048^2 = 4.2M per block
    - LoRA rank=16: 2*dim*rank = 2*2048*16 = 65K per block (98% reduction)
    """

    def __init__(self, dim: int, rank: int = 16):
        super().__init__()
        self.dim = dim
        self.rank = rank

        self.down = nn.Linear(dim, rank, bias=False)
        self.up = nn.Linear(rank, dim, bias=False)

        # Standard LoRA initialization
        nn.init.kaiming_uniform_(self.down.weight, a=5**0.5)
        nn.init.zeros_(self.up.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(self.down(x))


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


class ControlNetModule(nn.Module):
    """
    Encapsulates ControlNet's control path components (patch embedding + blocks).
    """

    def __init__(self,
                 base_model: WanModel,
                 control_config: Dict[str, Any],
                 model_type: str,
                 lr_latent_channels: int):
        super().__init__()
        self.base_model = base_model
        self.control_config = control_config
        self.model_type = model_type
        self.lr_latent_channels = lr_latent_channels

        # Bridge for WAN version-specific operations
        from .wan_bridge import create_bridge
        self.bridge = create_bridge(self.model_type)

        self.control_block_indices: List[int] = []
        # Note: control_patch_embedding type depends on build_control_embedding
        self.control_blocks: nn.ModuleDict = nn.ModuleDict()
        self.freeze_control_patch_embedding: bool = False
        self.has_control_path: bool = False # This will be set by the calling model

        # Build ControlNet components
        self._build_control_path()

    def _build_control_path(self):
        """
        Builds the control path components based on control_config.
        """
        self.has_control_path = self.control_config.get('enabled', False)
        if not self.has_control_path:
            return

        print("\n" + "="*60)
        print("Building ControlNet Modules (Encapsulated)")
        print("="*60)

        num_blocks = len(self.base_model.blocks)
        control_blocks_cfg = self.control_config.get('control_blocks', 10)
        self.control_block_indices = parse_control_blocks(control_blocks_cfg, num_blocks)

        self.freeze_control_patch_embedding = self.control_config.get('freeze_control_patch_embedding', False)
        
        # Build Control Embedding (Modularized)
        self.control_patch_embedding = build_control_embedding(
            self.control_config,
            self.base_model.dim,
            self.base_model.patch_size,
            self.lr_latent_channels,
            self.base_model
        )
        
        # Initialize weights from base model
        self.control_patch_embedding.init_weights(self.base_model.patch_embedding)
        
        # Expose concat state for WanVSRModel logic
        if hasattr(self.control_patch_embedding, 'concat_noisy'):
            self.concat_noisy_state = self.control_patch_embedding.concat_noisy
            self.concat_init_ratio = getattr(self.control_patch_embedding, 'init_ratio', 0.5)
        else:
            self.concat_noisy_state = False # Default
            self.concat_init_ratio = 0.0 # Default

        self.zero_init_mode = self.control_config.get('zero_init_mode', 'zeros')
        self.zero_init_mean = self.control_config.get('zero_init_mean', 0.0)
        self.zero_init_std = self.control_config.get('zero_init_std', 0.02)

        # Zero linear mode: 'full' (nn.Linear) or 'lora' (ZeroLinearLoRA)
        self.zero_linear_mode = self.control_config.get('zero_linear_mode', 'full')
        self.zero_linear_lora_rank = self.control_config.get('zero_linear_lora_rank', 16)

        assert self.zero_init_mode in ['zeros', 'normal'], \
            f"zero_init_mode must be 'zeros' or 'normal', got {self.zero_init_mode}"
        assert self.zero_linear_mode in ['full', 'lora'], \
            f"zero_linear_mode must be 'full' or 'lora', got {self.zero_linear_mode}"

        copy_config = self.control_config.get('copy_config', {})
        if not copy_config and 'skip_cross_attention' in self.control_config: # Backward compatibility
            skip_cross = self.control_config['skip_cross_attention']
            copy_config = {
                'self_attention': {'mode': 'full'},
                'cross_attention': not skip_cross,
                'ffn': {'layer1': 'trainable', 'layer2': 'trainable'}
            }
        elif not copy_config: # Default
             copy_config = {
                'self_attention': {'mode': 'full'},
                'cross_attention': True,
                'ffn': {'layer1': 'trainable', 'layer2': 'trainable'}
            }
        self.copy_config = copy_config

        # Create control blocks (Full-Depth Construction)
        # We create a control block for EVERY base block to ensure feature depth alignment.
        # Only blocks in control_block_indices will have a zero_linear output to the base model.
        for block_idx in range(len(self.base_model.blocks)):
            base_block = self.base_model.blocks[block_idx]
            control_block = FlexibleControlBlock(base_block, self.copy_config)

            # Check if this block is active (outputs to base model)
            if block_idx in self.control_block_indices:
                if self.zero_linear_mode == 'lora':
                    # LoRA-based zero linear (parameter-efficient)
                    control_block.zero_linear = ZeroLinearLoRA(
                        self.base_model.dim,
                        rank=self.zero_linear_lora_rank
                    )
                else:
                    # Full zero linear (original)
                    control_block.zero_linear = nn.Linear(self.base_model.dim, self.base_model.dim, bias=False)
                    if self.zero_init_mode == 'zeros':
                        nn.init.zeros_(control_block.zero_linear.weight)
                    elif self.zero_init_mode == 'normal':
                        nn.init.normal_(control_block.zero_linear.weight, mean=self.zero_init_mean, std=self.zero_init_std)
            else:
                # Silent block: processes features but does not output to base model
                control_block.zero_linear = None

            self.control_blocks[str(block_idx)] = control_block

        if self.freeze_control_patch_embedding:
            for param in self.control_patch_embedding.parameters():
                param.requires_grad = False
        
        # Print configuration
        self._print_config(num_blocks)

    def _print_config(self, num_blocks):
        """Prints ControlNet configuration details."""
        print(f"[ControlNet] Model type: {self.model_type}")
        print(f"[ControlNet] Bridge: {self.bridge.__class__.__name__}")
        print(f"Control block indices: {self.control_block_indices}")
        print(f"Total control blocks: {len(self.control_blocks)}/{num_blocks} (Full-Depth)")
        print(f"Control patch embedding: {'Frozen' if self.freeze_control_patch_embedding else 'Trainable'}")
        
        # Print embedding specific config
        if hasattr(self.control_patch_embedding, 'concat_noisy'):
            print(f"Concat Noisy State: {self.control_patch_embedding.concat_noisy} (Ratio: Noisy={self.concat_init_ratio}, LR={1.0-self.concat_init_ratio})")
        else:
            print(f"Concat Noisy State: False (Embedding type does not support)")
        
        print()
        print("Control block configuration:")

        # Summary
        active_count = sum(1 for b in self.control_blocks.values() if b.zero_linear is not None)
        print(f"  Active Blocks (Output to Base): {active_count}")
        print(f"  Silent Blocks (Feature Process): {len(self.control_blocks) - active_count}")
        
        if self.zero_linear_mode == 'lora':
            print(f"  Zero linear: LoRA (rank={self.zero_linear_lora_rank})")
        else:
            print(f"  Zero linear: full")
            if self.zero_init_mode == 'zeros':
                print(f"    Init: zeros")
            elif self.zero_init_mode == 'normal':
                print(f"    Init: normal(mean={self.zero_init_mean}, std={self.zero_init_std})")

        sa_config = self.copy_config.get('self_attention', {})
        sa_mode = sa_config.get('mode', 'full')
        print(f"  Self-Attention: {sa_mode}")
        if sa_mode == 'lora':
            print(f"    LoRA rank: {sa_config.get('lora_rank', 16)}")
            print(f"    LoRA components: {sa_config.get('lora_components', ['q', 'k', 'v', 'o'])}")

        ca_enabled = self.copy_config.get('cross_attention', True)
        print(f"  Cross-Attention: {'enabled' if ca_enabled else 'disabled'}")

        ffn_config = self.copy_config.get('ffn', {})
        layer1 = ffn_config.get('layer1', 'trainable')
        layer2 = ffn_config.get('layer2', 'trainable')
        print(f"  FFN Layer1: {layer1}")
        print(f"  FFN Layer2: {layer2}")
        print("="*60)

    def forward(self, x_c: List[torch.Tensor], control_kwargs: Dict[str, Any], block_idx: int) -> List[torch.Tensor]:
        """
        Forward pass for a single control block.
        
        Args:
            x_c: Control features (updated from previous block)
            control_kwargs: Kwargs for block forward
            block_idx: Current block index
            
        Returns:
            x_c: Updated control features (to be passed to next block)
        """
        # In Full-Depth mode, every block_idx exists in control_blocks
        control_block = self.control_blocks[str(block_idx)]
        
        # Apply Control Block (feature depth increases)
        # Note: zero_linear is NOT applied here. It is applied in WanVSRModel for injection.
        return control_block(x_c, **control_kwargs, bridge=self.bridge)

    def process_control_patch_embedding(self, x_c: List[torch.Tensor], time_emb: Optional[torch.Tensor] = None) -> List[torch.Tensor]:
        """
        Processes LR latents through the control patch embedding.
        
        Args:
            x_c: List of LR/Concat latents [B] of [C, T, H, W]
            time_emb: Optional global time embedding [B, dim]
        """
        # Note: Control patch embedding expects a batched tensor or processes samples individually.
        # Current implementation processes samples one by one to handle potential varying sizes (if any),
        # matching WanModel's pattern.
        
        outs = []
        for i, u in enumerate(x_c):
            # u: [C, T, H, W] -> unsqueeze -> [1, C, T, H, W]
            u_in = u.unsqueeze(0)
            
            t_in = None
            if time_emb is not None:
                t_in = time_emb[i].unsqueeze(0) # [1, dim]
                
            out = self.control_patch_embedding([u_in], time_emb=t_in)
            
            outs.append(out)
            
        return outs

    # Properties for parameter counting (optional, can be moved to a utility)
    @property
    def num_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @property
    def num_frozen_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if not p.requires_grad)