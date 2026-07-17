"""
WanVSRModel: The main composite model for Video Super-Resolution
Wraps a frozen WAN model and injects a trainable State-Aware Adapter (ControlNet).
"""

import torch
import torch.nn as nn
from typing import Dict, Any

from wan.modules.model import WanModel
from ..controlnet.modules import ControlNetModule


class WanVSRModel(nn.Module):
    """Frozen WAN backbone + trainable ControlNet (State-Aware Adapter)."""

    def __init__(self,
                 base_model: WanModel,
                 control_config: Dict[str, Any],
                 model_config: Dict[str, Any] = None):
        super().__init__()

        # Store model type and bridge
        self.model_type = model_config.get('type', 'wan2_2_ti2v_5b') if model_config else 'wan2_2_ti2v_5b'
        from ..controlnet.wan_bridge import create_bridge
        self.bridge = create_bridge(self.model_type)

        # Store and freeze base model
        self.base_model = base_model
        for param in self.base_model.parameters():
            param.requires_grad = False

        # Save original LR latent channels for control path input
        self.lr_latent_channels = base_model.patch_embedding.in_channels

        self.control_config = control_config
        self.has_control_path = control_config.get('enabled', False)

        if self.has_control_path:
            self.controlnet = ControlNetModule(base_model, control_config, self.model_type, self.lr_latent_channels)
        else:
            self.controlnet = None
            print("\n[WanVSRModel] Control Path disabled")

    # Proxy properties
    @property
    def patch_size(self):
        return self.base_model.patch_size
    @property
    def text_dim(self):
        return self.base_model.text_dim
    @property
    def dim(self):
        return self.base_model.dim
    @property
    def num_layers(self):
        return self.base_model.num_layers

    def forward(self, x, x_c, t, context, seq_len, pred_x0=None):
        """
        Args:
            x: Noisy latents (list of [C, T, H, W])
            x_c: Control latents (LR condition) — list of [C, T, H, W]
            t: Timesteps
            context: Text embeddings
            seq_len: Target sequence length
            pred_x0: Optional clean-latent estimate used as the dynamic stream in the State-Aware Adapter
        """
        device = self.base_model.patch_embedding.weight.device
        batch_size = len(x)

        # Preserve original noisy input for ControlNet Concat
        original_noisy_latents = x

        # 1. Time & Context
        e, e0 = self.bridge.process_timestep(self.base_model, t, seq_len)

        # Extract global time context for ControlNet embedding modulation
        if e.dim() == 3:
            time_context = e[:, 0, :]
        else:
            time_context = e

        context = self.base_model.text_embedding(
            torch.stack([
                torch.cat([u, u.new_zeros(self.base_model.text_len - u.size(0), u.size(1))])
                for u in context
            ])
        )

        # 2. Patch Embeddings
        x = [self.base_model.patch_embedding(u.unsqueeze(0)) for u in x]

        if self.controlnet is not None and x_c is not None:
            if hasattr(self.controlnet, 'concat_noisy_state') and self.controlnet.concat_noisy_state:
                x_c_input = []
                for i in range(batch_size):
                    # Stream B (dynamic): pred_x0 if provided, else noisy latent
                    if pred_x0 is not None:
                        stream_b_part = pred_x0[i] if isinstance(pred_x0, list) else pred_x0[i]
                    else:
                        stream_b_part = original_noisy_latents[i][:self.lr_latent_channels]

                    # Concat [Stream_B, Stream_A] where Stream_A = LR condition
                    x_c_input.append(torch.cat([stream_b_part, x_c[i]], dim=0))

                x_c = self.controlnet.process_control_patch_embedding(x_c_input, time_emb=time_context)
            else:
                x_c = self.controlnet.process_control_patch_embedding(x_c, time_emb=time_context)

        # 3. Prepare grid_sizes and seq_lens
        grid_sizes = torch.stack([torch.tensor(u.shape[2:], dtype=torch.long) for u in x])

        # Flatten features
        x = [u.flatten(2).transpose(1, 2) for u in x]
        if self.controlnet is not None and x_c is not None:
            x_c = [u.flatten(2).transpose(1, 2) for u in x_c]

        seq_lens = torch.tensor([u.size(1) for u in x], dtype=torch.long)

        # Pad features
        x = torch.cat([
            torch.cat([u, u.new_zeros(1, seq_len - u.size(1), u.size(2))], dim=1)
            for u in x
        ])
        if self.controlnet is not None and x_c is not None:
            x_c = torch.cat([
                torch.cat([u, u.new_zeros(1, seq_len - u.size(1), u.size(2))], dim=1)
                for u in x_c
            ])

        # 4. Prepare kwargs
        base_kwargs = dict(
            e=e0,
            seq_lens=seq_lens,
            grid_sizes=grid_sizes,
            freqs=self.base_model.freqs.to(device),
            context=context,
            context_lens=None
        )
        control_kwargs = dict(**base_kwargs)

        # 5. Main forward loop
        for idx, block in enumerate(self.base_model.blocks):
            x = block(x, **base_kwargs)

            if self.has_control_path and self.controlnet is not None and x_c is not None:
                x_c = self.controlnet(x_c, control_kwargs, idx)

                if str(idx) in self.controlnet.control_blocks:
                    control_block = self.controlnet.control_blocks[str(idx)]
                    if control_block.zero_linear is not None:
                        x = x + control_block.zero_linear(x_c)

        x = self.base_model.head(x, e)
        x = self.base_model.unpatchify(x, grid_sizes)

        return [u.float() for u in x]
