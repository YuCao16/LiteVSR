"""
WanVSR Inference Module for Video Super-Resolution
"""

import os
import sys
import warnings
import torch
import torch.nn.functional as F
import torchvision
from torch_ema import ExponentialMovingAverage
from pathlib import Path
from typing import Optional, List
from einops import rearrange
from tqdm import tqdm
import math

# Suppress torchvision video deprecation warning
warnings.filterwarnings('ignore', category=UserWarning, module='torchvision.io._video_deprecation_warning')

# Import unified WAN loader
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.utils.wan_loader import load_wan_model, load_wan_vae, load_wan_scheduler


class VSRInferenceModule:
    """
    Inference module for WanVSR
    Loads trained patch_embedding and performs video super-resolution
    """

    def __init__(
        self,
        checkpoint_path: str,
        config: dict,
        device: str = 'cuda',
        num_inference_steps: int = 15,
        inference_start_t: float = 0.0,
        use_baseline: bool = False,
        use_cfg: bool = False,
        cfg_scale: float = 5.0,
        negative_prompt_path: str = 'checkpoints/embeddings/negative_prompts/wan_negative_prompt.pth',
        positive_prompt_path: str = None,
        noise_seed: int = None,
        controlnet_end: float = 0.0,
        control_chunk_size: int = 0
    ):
        """
        Args:
            checkpoint_path: Path to trained checkpoint
            config: Training configuration dict
            device: Device to use
            num_inference_steps: Number of ODE steps for multi-step inference (ignored if one_step_mode=True)
            inference_start_t: Starting t for multi-step noise_to_gt mode (0.0=pure noise, >0 starts from mixed state)
            use_baseline: If True, denoise without LR conditioning (baseline mode)
            use_cfg: If True, enable Classifier-Free Guidance
            cfg_scale: CFG guidance scale (default: 5.0)
            negative_prompt_path: Path to pre-saved negative prompt embedding
            positive_prompt_path: Path to pre-saved positive prompt embedding (optional, uses null if not provided)
            noise_seed: Fixed seed for noise generation (None=random, int=fixed for reproducibility across chunks/tiles)
            controlnet_end: ControlNet guidance ends at this progress (0=GT/always apply, 0.5=halfway, 1=noise/never apply)
            control_chunk_size: If > 0, process ControlNet/Adapter in chunks of this size (latent frames)
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.config = config
        self.num_inference_steps = num_inference_steps
        self.inference_start_t = inference_start_t
        self.use_baseline = use_baseline
        self.use_cfg = use_cfg
        self.cfg_scale = cfg_scale
        self.noise_seed = noise_seed
        self.controlnet_end = controlnet_end
        self.control_chunk_size = control_chunk_size

        # Inject control_chunk_size into config for the model and its embeddings
        if control_chunk_size > 0:
            if 'controlnet' not in self.config:
                self.config['controlnet'] = {}
            if 'embedding' not in self.config['controlnet']:
                self.config['controlnet']['embedding'] = {}
            self.config['controlnet']['embedding']['control_chunk_size'] = control_chunk_size

        # Read training mode configuration
        self.one_step_mode = config.get('diffusion', {}).get('one_step_mode', False)
        self.starting_noise_ratio = config.get('diffusion', {}).get('starting_noise_ratio', 0.0)

        # Multi-step mode configuration
        self.multi_input_type = config.get('diffusion', {}).get('multi_input_type', 'rectified')
        self.match_noise_level = config.get('diffusion', {}).get('match_noise_level', False)

        # Time strategy configuration (for one-step mode)
        self.time_strategy = config.get('diffusion', {}).get('time_strategy', 'fixed')
        self.fixed_time = config.get('diffusion', {}).get('fixed_time', 0.0)

        # Validate configuration
        if self.one_step_mode:
            if self.time_strategy not in ['fixed', 'starting_noise']:
                raise ValueError(f"Invalid time_strategy: {self.time_strategy}. Use 'fixed' or 'starting_noise'")

        if self.one_step_mode:
            if self.time_strategy == 'fixed':
                print(f"ONE-STEP inference mode: t={self.fixed_time}, single forward pass")
            elif self.time_strategy == 'starting_noise':
                print(f"ONE-STEP inference mode: t={self.starting_noise_ratio}, single forward pass")
            if self.starting_noise_ratio > 0:
                print(f"  Starting point noise: {self.starting_noise_ratio:.1%} noise + {(1-self.starting_noise_ratio):.1%} LR")
        else:
            print(f"MULTI-STEP inference mode: UniPC ODE with {num_inference_steps} steps")
            if self.multi_input_type == 'noise_to_gt' and inference_start_t > 0:
                print(f"  Starting from t={inference_start_t:.2f} (mixed state: {(1-inference_start_t):.1%} noise + {inference_start_t:.1%} LR)")

        # Load model and VAE
        self._load_model()
        self._load_vae()
        self._load_scheduler()
        self._load_checkpoint(checkpoint_path)

        # Load CFG contexts
        text_dim = self.model.text_dim

        if self.use_cfg:
            # Load negative prompt (unconditional)
            print(f"Loading negative prompt embedding from {negative_prompt_path}")
            self.context_negative = torch.load(negative_prompt_path, map_location=self.device)

            # Load positive prompt or use null
            if positive_prompt_path is not None:
                print(f"Loading positive prompt embedding from {positive_prompt_path}")
                self.context_positive = torch.load(positive_prompt_path, map_location=self.device)
            else:
                print(f"Using null prompt for conditional path")
                self.context_positive = [torch.zeros(1, text_dim, device=self.device)]

            print(f"CFG enabled with scale={cfg_scale}")
        else:
            self.context_negative = None
            self.context_positive = None

        # Null context (empty prompt) for non-CFG inference
        self.context_null = [torch.zeros(1, text_dim, device=self.device)]
        
        # Self-Refinement Configuration
        self.use_pred_clean_state = config.get('controlnet', {}).get('embedding', {}).get('use_pred_clean_state', False)
        if self.use_pred_clean_state:
            print(f"Self-Refinement Inference: Enabled (using Pred_X0 as auxiliary control input)")

    def _load_model(self):
        """Load WanModel and wrap with WanVSRModel"""
        checkpoint_dir = self.config.get('model', {}).get('checkpoint_dir')
        print(f"Loading WanModel from {checkpoint_dir}")

        # Load base model
        base_model = load_wan_model(self.config, device=self.device)

        # Wrap with unified WanVSRModel (always)
        from src.training.models.wan_vsr_model import WanVSRModel

        self.model = WanVSRModel(
            base_model=base_model,
            control_config=self.config.get('controlnet', {}),
            model_config=self.config.get('model', {})
        )
        self.model = self.model.to(self.device)

        print(f"Loaded WanVSRModel:")
        print(f"  has_control_path: {self.model.has_control_path}")

        self.model.eval()

    def _load_vae(self):
        """Load VAE using unified loader"""
        vae_path = self.config.get('model', {}).get('vae_path')
        print(f"Loading VAE from {vae_path}")

        # Use unified loader
        self.vae_wrapper, self.vae, vae_info = load_wan_vae(self.config, device=self.device)
        print(vae_info)

    def _load_scheduler(self):
        """Load Flow Matching scheduler using unified loader"""
        # Use unified loader
        self.scheduler = load_wan_scheduler(self.config)

        # Read inference shift parameter from config
        val_config = self.config.get('validation', {})
        self.inference_shift = val_config.get('inference_shift', 5.0)

        print(f"Loaded {self.scheduler.__class__.__name__} (will use shift={self.inference_shift} during inference)")

        # Note: set_timesteps will be called in super_resolve() with shift parameter

    def _load_checkpoint(self, checkpoint_path: str):
        """Load trained weights from checkpoint"""
        # Skip checkpoint loading in baseline mode
        if self.use_baseline:
            print("Baseline mode: skipping checkpoint loading (using pretrained model only)")
            return

        print(f"Loading checkpoint from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        if 'wan_controlnet' not in checkpoint:
            raise ValueError(f"Checkpoint missing 'wan_controlnet' key: {checkpoint_path}")

        cn_data = checkpoint['wan_controlnet']

        if self.model.has_control_path:
            if 'control_patch_embedding' in cn_data:
                self.model.controlnet.control_patch_embedding.load_state_dict(cn_data['control_patch_embedding'], strict=False)
                print("Loaded control_patch_embedding")
            if 'control_blocks' in cn_data:
                for idx, state_dict in cn_data['control_blocks'].items():
                    self.model.controlnet.control_blocks[idx].load_state_dict(state_dict, strict=False)
                print(f"Loaded {len(cn_data['control_blocks'])} control blocks")

        if 'ema' in checkpoint:
            print("Found EMA state in checkpoint, applying EMA weights...")
            trainable_params = [p for p in self.model.parameters() if p.requires_grad]
            if len(trainable_params) > 0:
                ema = ExponentialMovingAverage(trainable_params, decay=0.0)
                ema.load_state_dict(checkpoint['ema'])
                ema.copy_to(trainable_params)
                print(f"Successfully applied EMA weights to {len(trainable_params)} parameters")
            else:
                print("Warning: No trainable parameters found, skipping EMA load")

        print("Loaded WanVSRModel from checkpoint")

    def encode_video(self, video: torch.Tensor) -> torch.Tensor:
        """Encode video to latent space"""
        # Video: [C, T, H, W]
        with torch.no_grad():
            latent = self.vae_wrapper.encode([video])[0]
        return latent

    def decode_latents(self, latents: torch.Tensor) -> torch.Tensor:
        """Decode latents to video"""
        with torch.no_grad():
            video = self.vae_wrapper.decode([latents])[0]
        return video

    @torch.no_grad()
    def denoise_step(
        self,
        noisy_latents: torch.Tensor,
        lr_latents: Optional[torch.Tensor],
        timestep,  # Can be int or torch.Tensor
        seq_len: int,
        pred_x0: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Single denoising step with optional CFG

        Args:
            noisy_latents: Noisy latents to denoise
            lr_latents: LR latent condition (None for baseline mode)
            timestep: Current timestep (int for one-step, Tensor for multi-step spatially-varying)
            seq_len: Sequence length
            pred_x0: Optional Clean Latent estimate from previous step (Self-Refinement)
        """
        # Prepare inputs
        x_list = [noisy_latents]
        lr_list = [lr_latents] if lr_latents is not None else None
        pred_x0_list = [pred_x0] if pred_x0 is not None else None

        # Handle timestep format
        if isinstance(timestep, torch.Tensor) and timestep.dim() > 0:
            # Multi-step with spatially-varying timestep (already expanded)
            t_expanded = timestep
        else:
            # One-step with scalar timestep (need to expand)
            t = torch.tensor([timestep], device=self.device, dtype=torch.long)
            t_expanded = t.unsqueeze(1).expand(-1, seq_len)

        needs_x_c = self.model.has_control_path

        if self.use_cfg:
            velocity_cond = self.model(
                x=x_list,
                x_c=lr_list if needs_x_c else None,
                t=t_expanded,
                context=self.context_positive,
                seq_len=seq_len,
                pred_x0=pred_x0_list
            )[0]

            velocity_uncond = self.model(
                x=x_list,
                x_c=lr_list if needs_x_c else None,
                t=t_expanded,
                context=self.context_negative,
                seq_len=seq_len,
                pred_x0=pred_x0_list
            )[0]

            velocity = velocity_uncond + self.cfg_scale * (velocity_cond - velocity_uncond)
        else:
            velocity = self.model(
                x=x_list,
                x_c=lr_list if needs_x_c else None,
                t=t_expanded,
                context=self.context_null,
                seq_len=seq_len,
                pred_x0=pred_x0_list
            )[0]

        return velocity

    @torch.no_grad()
    def super_resolve(self, lr_video: torch.Tensor) -> torch.Tensor:
        """
        Super-resolve a single LR video

        Args:
            lr_video: LR video tensor [C, T, H, W], normalized to [-1, 1]

        Returns:
            SR video tensor [C, T, H, W], normalized to [-1, 1]
        """
        # Encode LR video
        lr_latents = self.encode_video(lr_video)

        # Get latent shape info
        _, t_latent, h_latent, w_latent = lr_latents.shape
        patch_size = self.model.patch_size
        seq_len = t_latent * h_latent * w_latent // (patch_size[1] * patch_size[2])

        # Determine starting point
        if self.multi_input_type == 'noise_to_gt':
            # Standard Flow Matching: start from noise (or mixed state if inference_start_t > 0)
            if self.noise_seed is not None:
                generator = torch.Generator(device=self.device).manual_seed(self.noise_seed)
                noise = torch.randn(
                    lr_latents.shape,
                    dtype=lr_latents.dtype,
                    device=lr_latents.device,
                    generator=generator
                )
            else:
                noise = torch.randn_like(lr_latents)

            if self.inference_start_t > 0:
                # Start from t=α: x = (1-α)*noise + α*lr (matches training phi_t definition)
                x = (1 - self.inference_start_t) * noise + self.inference_start_t * lr_latents
            else:
                # Start from t=0: pure noise
                x = noise
        elif self.starting_noise_ratio > 0:
            # Rectified/Noisy: start from noisy-lr
            if self.noise_seed is not None:
                generator = torch.Generator(device=self.device).manual_seed(self.noise_seed)
                noise = torch.randn(
                    lr_latents.shape,
                    dtype=lr_latents.dtype,
                    device=lr_latents.device,
                    generator=generator
                )
            else:
                noise = torch.randn_like(lr_latents)

            x = (1 - self.starting_noise_ratio) * lr_latents + self.starting_noise_ratio * noise
        else:
            # Start from pure LR
            x = lr_latents.clone()

        if self.one_step_mode:
            # ONE-STEP inference: single forward pass at configured t
            if self.time_strategy == 'fixed':
                t_value = self.fixed_time
            elif self.time_strategy == 'starting_noise':
                t_value = self.starting_noise_ratio
            else:
                raise ValueError(f"Unknown time_strategy: {self.time_strategy}")

            # WAN convention: timestep 999=noise, 0=GT (opposite of t_value)
            t_normalized = int((1.0 - t_value) * 999.0)  # Normalize to [999, 0]

            # Predict velocity
            lr_cond = None if self.use_baseline else lr_latents
            velocity = self.denoise_step(x, lr_cond, t_normalized, seq_len)

            # One-step: SR = starting_point - velocity (velocity = phi_t - GT)
            sr_latents = x - velocity
        else:
            # MULTI-STEP inference: UniPC ODE solver (same as training validation)
            # IMPORTANT: Model is trained with REVERSED velocity (noise - gt) for scheduler compatibility
            # Scheduler.step handles the reversed direction internally

            # Set timesteps with shift (WAN official)
            self.scheduler.set_timesteps(
                self.num_inference_steps,
                device=self.device,
                shift=self.inference_shift
            )
            timesteps = self.scheduler.timesteps

            # If starting from t > 0, truncate timesteps to match starting point
            if self.multi_input_type == 'noise_to_gt' and self.inference_start_t > 0:
                # WAN convention: timestep 999=noise, 0=GT
                # inference_start_t=0.2 means 20% towards GT, 80% noise
                # So scheduler timestep = (1-0.2) * 999 = 0.8 * 999 ≈ 799
                target_scheduler_t = (1.0 - self.inference_start_t) * 999

                # Find closest timestep in scheduler (timesteps are decreasing)
                # We want to start from the timestep closest to target_scheduler_t
                # and go towards lower timesteps (towards GT)
                distances = torch.abs(timesteps - target_scheduler_t)
                start_idx = torch.argmin(distances).item()

                # Truncate: keep timesteps from start_idx onwards (going towards lower t)
                timesteps = timesteps[start_idx:]

            # Create masks for spatially-varying timestep (WAN official format)
            # Import masks_like from WAN utils (only for Wan2.2)
            from src.utils.wan_loader import _setup_wan_path
            model_type = self.config.get('model', {}).get('type', 'wan2_2_ti2v_5b')
            _setup_wan_path(model_type)

            # masks_like is only available in Wan2.2
            if 'wan2_2' in model_type:
                from wan.utils.utils import masks_like
                if self.noise_seed is not None:
                    generator = torch.Generator(device=self.device).manual_seed(self.noise_seed)
                    noise_for_masks = [torch.randn(
                        lr_latents.shape,
                        dtype=lr_latents.dtype,
                        device=lr_latents.device,
                        generator=generator
                    )]
                else:
                    noise_for_masks = [torch.randn_like(lr_latents)]
                mask1, mask2 = masks_like(noise_for_masks, zero=False)
            else:
                mask1, mask2 = None, None

            # Wrap latents as list (WAN format)
            latents = [x]

            # Initialize Self-Refinement estimate if enabled
            current_pred_x0 = None
            if self.use_pred_clean_state:
                # Cold Start: Use LQ as initial estimate (Clean Domain)
                current_pred_x0 = lr_latents

            # UniPC ODE integration loop
            mode_desc = "baseline (no LR)" if self.use_baseline else f"{self.multi_input_type}"
            for i, t in enumerate(tqdm(timesteps, desc=f"UniPC {mode_desc}", leave=False)):
                latent_model_input = latents

                # Use scheduler timestep directly (no flip needed)
                # Scheduler timesteps already match model's expected range
                t_model = t

                # Apply match_noise_level rescaling if enabled (matches training logic)
                if self.match_noise_level and self.multi_input_type == 'rectified':
                    t_model = t * self.starting_noise_ratio

                # Construct timestep tensor
                timestep = [t_model]
                timestep = torch.stack(timestep)

                # Create timestep tensor based on model type
                if mask2 is not None:
                    # Wan2.2: spatially-varying timestep (from textimage2video.py:373-378)
                    temp_ts = (mask2[0][0][:, ::2, ::2] * timestep).flatten()
                    temp_ts = torch.cat([
                        temp_ts,
                        temp_ts.new_ones(seq_len - temp_ts.size(0)) * timestep
                    ])
                    timestep_tensor = temp_ts.unsqueeze(0)
                else:
                    # Wan2.1: uniform timestep for all tokens
                    timestep_tensor = timestep.unsqueeze(1).expand(-1, seq_len)

                # Forward pass to predict velocity (using spatially-varying timestep)
                # Check if ControlNet should be applied at this step
                # t_normalized: 1.0 = noise, 0.0 = GT
                t_normalized = t.item() / 999.0
                use_controlnet = t_normalized > self.controlnet_end

                if self.use_baseline:
                    lr_cond = None
                elif use_controlnet:
                    lr_cond = lr_latents
                else:
                    lr_cond = None  # ControlNet disabled for this step

                # Call denoise step with optional Self-Refinement estimate
                velocity = self.denoise_step(
                    latent_model_input[0], 
                    lr_cond, 
                    timestep_tensor, 
                    seq_len, 
                    pred_x0=current_pred_x0
                )

                # UniPC scheduler step (high-order integration)
                latents_updated = self.scheduler.step(
                    velocity.unsqueeze(0),
                    t,
                    latents[0].unsqueeze(0),
                    return_dict=False
                )[0]
                latents = [latents_updated.squeeze(0)]
                
                # Update Self-Refinement Estimate if enabled
                if self.use_pred_clean_state:
                    # Formula: x0 = x_t - sigma_t * velocity
                    # Note: scheduler.step() increments step_index internally, so we look at index-1
                    step_idx = self.scheduler.step_index - 1
                    if step_idx >= 0 and step_idx < len(self.scheduler.sigmas):
                        # scheduler.sigmas is on CPU
                        sigma_t = self.scheduler.sigmas[step_idx].to(latents[0].device)
                        # x_t is latent_model_input[0] (state before step)
                        current_pred_x0 = latent_model_input[0] - sigma_t * velocity

            sr_latents = latents[0]

        # Decode to video
        sr_video = self.decode_latents(sr_latents)

        return sr_video

    def process_video_file(
        self,
        input_path: str,
        output_path: str,
        chunk_size: int = 9,
        overlap_t: int = 1,
        upscale: int = 4,
        upscale_mode: str = 'bilinear',
        tile_size_hw: tuple = (0, 0),
        overlap_hw: tuple = (32, 32),
        crf: int = 23,
        auto_rotate: bool = False
    ):
        """
        Process a single video file with chunking and tiling (aligned with DOVE)

        Args:
            input_path: Path to input LR video
            output_path: Path to save SR video
            chunk_size: Number of frames per chunk (must be 4k+1, e.g., 9, 13, 25)
            overlap_t: Temporal overlap between chunks
            upscale: Upscaling factor (e.g., 4 for 4x SR)
            upscale_mode: Upscaling interpolation mode
            tile_size_hw: (tile_h, tile_w) for spatial tiling, (0, 0) for no tiling
            overlap_hw: (overlap_h, overlap_w) for spatial tiling
            crf: Constant Rate Factor for video quality (0=lossless, 23=default, 51=worst)
                 Lower = better quality, larger file. Typical: 18=high, 23=medium, 28=low
        """
        print(f"Processing: {input_path}")

        # Load all frames
        vframes, _, info = torchvision.io.read_video(
            filename=input_path,
            pts_unit="sec",
            output_format="TCHW"
        )
        fps = info['video_fps']

        # Handle rotation metadata (torchvision doesn't auto-rotate)
        rotation = 0
        if auto_rotate:
            rotation = self._get_video_rotation(input_path)
            if rotation == 90:
                vframes = vframes.transpose(2, 3).flip(3)      # 90° CW
            elif rotation == 180:
                vframes = vframes.flip(2).flip(3)
            elif rotation == 270:
                vframes = vframes.transpose(2, 3).flip(2)      # 90° CCW

        total_frames, C, H, W = vframes.shape
        original_shape = (total_frames, H, W)

        print(f"Input video: {total_frames} frames, {H}x{W}, fps={fps}"
              + (f" (rotated {rotation}°)" if rotation else ""))

        # Pad frames for VAE (requires 4k+1 frames) and temporal chunking
        # Even with shift-back strategy, we might need padding if total_frames < chunk_size
        pad_f = 0
        if chunk_size > 0 and total_frames < chunk_size:
             # Video shorter than one chunk: pad to chunk_size
             pad_f = chunk_size - total_frames
             last_frame = vframes[-1:].repeat(pad_f, 1, 1, 1)
             vframes = torch.cat([vframes, last_frame], dim=0)
        elif chunk_size == 0:
            # No chunking: still need to pad to 4k+1 for VAE
            k = 0
            while 4 * k + 1 < total_frames:
                k += 1
            target_frames = 4 * k + 1
            pad_f = target_frames - total_frames
            if pad_f > 0:
                last_frame = vframes[-1:].repeat(pad_f, 1, 1, 1)
                vframes = torch.cat([vframes, last_frame], dim=0)

        # Pad spatial dimensions to multiples of 32 (VAE stride=16, need even latent dims for mask)
        target_pad_h = (32 - H % 32) % 32
        target_pad_w = (32 - W % 32) % 32

        if target_pad_h > 0 or target_pad_w > 0:
            vframes = F.pad(vframes, (0, target_pad_w, 0, target_pad_h))  # pad right and bottom

        padded_frames, _, padded_h, padded_w = vframes.shape

        # Upscale input video (like DOVE)
        target_h = padded_h * upscale
        target_w = padded_w * upscale
        vframes = F.interpolate(
            vframes,
            size=(target_h, target_w),
            mode=upscale_mode,
            align_corners=False if upscale_mode != 'nearest' else None
        )

        print(f"Upscaled to: {padded_frames} frames, {target_h}x{target_w} (pad_f={pad_f}, pad_h={target_pad_h*upscale}, pad_w={target_pad_w*upscale})")

        # Convert to [B, C, T, H, W] format and normalize
        vframes = vframes.unsqueeze(0).permute(0, 2, 1, 3, 4).float()
        vframes = (vframes / 127.5) - 1.0  # Normalize to [-1, 1]

        B, C, num_frames, H, W = vframes.shape

        # Create temporal and spatial chunks (with shift-back strategy)
        time_chunks = self._make_temporal_chunks(num_frames, chunk_size, overlap_t)
        spatial_tiles = self._make_spatial_tiles(H, W, tile_size_hw, overlap_hw)

        print(f"Processing {len(time_chunks)} temporal chunks × {len(spatial_tiles)} spatial tiles = {len(time_chunks) * len(spatial_tiles)} total chunks")

        # Create output buffers
        output_video = torch.zeros_like(vframes)
        write_count = torch.zeros_like(vframes, dtype=torch.int)

        # Process each temporal chunk and spatial tile
        total_chunks = len(time_chunks) * len(spatial_tiles)
        pbar = tqdm(total=total_chunks, desc="Super-resolving")

        for t_start, t_end in time_chunks:
            for h_start, h_end, w_start, w_end in spatial_tiles:
                # Extract chunk [B, C, T, H, W]
                # Due to shift-back strategy, dimensions are guaranteed to be chunk_size/tile_size
                # (unless video/image was smaller than chunk/tile size, handled by padding above)
                chunk = vframes[:, :, t_start:t_end, h_start:h_end, w_start:w_end]

                # Check dimensions divisible by 32 (safety check for even latent dims)
                _, _, _, c_h, c_w = chunk.shape
                if c_h % 32 != 0 or c_w % 32 != 0:
                     # This should not happen with shift-back + initial padding logic
                     # But if it does (e.g. user set tile_size 500), pad locally
                     pad_h_local = (32 - c_h % 32) % 32
                     pad_w_local = (32 - c_w % 32) % 32
                     chunk = F.pad(chunk, (0, pad_w_local, 0, pad_h_local))
                
                # Process chunk: [B, C, T, H, W] -> [C, T, H, W]
                chunk = chunk.squeeze(0).to(self.device)
                
                sr_chunk = self.super_resolve(chunk)
                sr_chunk = sr_chunk.unsqueeze(0).cpu()

                # Remove local padding if added
                if sr_chunk.shape[-2] != (h_end - h_start) or sr_chunk.shape[-1] != (w_end - w_start):
                     sr_chunk = sr_chunk[:, :, :, :h_end-h_start, :w_end-w_start]

                # Write back to output
                # Accumulate overlap regions
                output_video[:, :, t_start:t_end, h_start:h_end, w_start:w_end] += sr_chunk
                write_count[:, :, t_start:t_end, h_start:h_end, w_start:w_end] += 1

                pbar.update(1)

        pbar.close()

        # Validate write count (like DOVE)
        if (write_count == 0).any():
            raise RuntimeError("Error: Some regions were not written!")
        if (write_count > 1).any():
            # Average overlapping regions
            output_video = output_video / write_count.float()

        # Remove batch dimension and convert to [C, T, H, W]
        sr_video = output_video.squeeze(0)

        # Remove padding (crop to original * upscale)
        sr_video = sr_video[:, :original_shape[0], :original_shape[1]*upscale, :original_shape[2]*upscale]

        # Denormalize from [-1, 1] to [0, 1]
        sr_video = (sr_video + 1.0) / 2.0
        sr_video = sr_video.clamp(0, 1)

        # Convert to [T, H, W, C] format
        sr_video = rearrange(sr_video, "C T H W -> T H W C")

        # Convert to uint8 numpy array
        frames = (sr_video * 255).clamp(0, 255).to(torch.uint8).cpu().numpy()

        # Save video using imageio
        os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)

        import imageio.v3 as iio

        # Build ffmpeg parameters based on quality
        if crf == 0:
            # Lossless mode: use yuv444p for no chroma subsampling
            pixelformat = 'yuv444p'
        else:
            # Lossy mode: use yuv420p for better compatibility and smaller size
            pixelformat = 'yuv420p'

        iio.imwrite(
            output_path,
            frames,
            fps=fps,
            codec='libx264',
            pixelformat=pixelformat,
            macro_block_size=None,
            ffmpeg_params=['-crf', str(crf)],
        )

        print(f"Saved to: {output_path} ({original_shape[0]} frames, {original_shape[1]*upscale}x{original_shape[2]*upscale})")

    @staticmethod
    def _get_video_rotation(path: str) -> int:
        """Read rotation metadata from video via ffprobe. Returns 0/90/180/270."""
        import subprocess, json
        try:
            r = subprocess.run(
                ["ffprobe", "-v", "error", "-select_streams", "v:0",
                 "-show_entries", "stream_tags=rotate:format_tags=rotate",
                 "-of", "json", path],
                capture_output=True, text=True, timeout=10,
            )
            data = json.loads(r.stdout)
            # Check stream tags first, then format tags
            for section in ["streams", "format"]:
                if section in data:
                    items = data[section] if isinstance(data[section], list) else [data[section]]
                    for item in items:
                        rot = item.get("tags", {}).get("rotate")
                        if rot is not None:
                            return int(rot) % 360
        except Exception:
            pass
        return 0

    def _make_temporal_chunks(self, total_frames, chunk_size, overlap):
        """
        Create temporal chunks with fixed size (shift-back strategy)
        """
        if chunk_size == 0 or total_frames <= chunk_size:
            return [(0, total_frames)]

        stride = chunk_size - overlap
        chunks = []
        
        # Iterate with stride
        for start in range(0, total_frames, stride):
            end = start + chunk_size
            
            # If end exceeds total_frames, shift back to fit exactly chunk_size
            if end > total_frames:
                end = total_frames
                start = max(0, end - chunk_size)
                
            chunks.append((start, end))
            
            if end >= total_frames:
                break
                
        return chunks

    def _make_spatial_tiles(self, height, width, tile_size_hw, overlap_hw):
        """
        Create spatial tiles with fixed size (shift-back strategy)
        """
        tile_h, tile_w = tile_size_hw
        overlap_h, overlap_w = overlap_hw

        # No tiling
        if tile_h == 0 or tile_w == 0:
            return [(0, height, 0, width)]

        tiles = []
        stride_h = tile_h - overlap_h
        stride_w = tile_w - overlap_w

        # If image is smaller than tile size, we've already padded it in process_video_file
        # so loop will run once with h_end <= height
        
        for h_start in range(0, height, stride_h):
            h_end = h_start + tile_h
            if h_end > height:
                h_end = height
                h_start = max(0, height - tile_h)
            
            for w_start in range(0, width, stride_w):
                w_end = w_start + tile_w
                if w_end > width:
                    w_end = width
                    w_start = max(0, width - tile_w)
                
                tiles.append((h_start, h_end, w_start, w_end))

                if w_end >= width:
                    break
            
            if h_end >= height:
                break

        return tiles

    def _merge_chunks(self, chunks, chunk_size, overlap, total_frames):
        """
        Merge overlapping chunks by averaging the overlapping regions

        Args:
            chunks: List of [C, T, H, W] tensors
            chunk_size: Size of each chunk
            overlap: Overlap between chunks
            total_frames: Total number of frames in output

        Returns:
            Merged video tensor [C, T, H, W]
        """
        C, _, H, W = chunks[0].shape
        output = torch.zeros(C, total_frames, H, W)
        count = torch.zeros(C, total_frames, H, W)

        stride = chunk_size - overlap
        for i, chunk in enumerate(chunks):
            start_idx = i * stride
            end_idx = start_idx + chunk_size
            output[:, start_idx:end_idx, :, :] += chunk
            count[:, start_idx:end_idx, :, :] += 1

        # Average overlapping regions
        output = output / count.clamp(min=1)
        return output

    def process_directory(
        self,
        input_dir: str,
        output_dir: str,
        chunk_size: int = 9,
        overlap_t: int = 1,
        upscale: int = 4,
        upscale_mode: str = 'bilinear',
        tile_size_hw: tuple = (0, 0),
        overlap_hw: tuple = (32, 32),
        crf: int = 23,
        resume: bool = False,
        auto_rotate: bool = False
    ):
        """
        Process all videos in a directory

        Args:
            input_dir: Input directory containing LR videos
            output_dir: Output directory for SR videos
            chunk_size: Number of frames per chunk (must be 4k+1)
            overlap_t: Temporal overlap between chunks
            upscale: Upscaling factor
            upscale_mode: Upscaling interpolation mode
            tile_size_hw: Spatial tile size
            overlap_hw: Spatial overlap
            crf: Video quality (0=lossless, 23=default, 51=worst)
            resume: If True, skip videos that already exist in output_dir
            auto_rotate: If True, apply rotation from video metadata before SR
        """
        input_dir = Path(input_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Find all video files
        video_files = list(input_dir.glob('*.mp4'))
        video_files.extend(input_dir.glob('*.avi'))
        video_files.extend(input_dir.glob('*.mov'))
        video_files.extend(input_dir.glob('*.mkv'))

        print(f"Found {len(video_files)} videos to process")

        # Filter out already processed videos if resume mode is enabled
        if resume:
            videos_to_process = []
            skipped_videos = []
            for video_file in video_files:
                output_path = output_dir / video_file.name
                if output_path.exists():
                    skipped_videos.append(video_file.name)
                else:
                    videos_to_process.append(video_file)

            if skipped_videos:
                print(f"Resume mode: Skipping {len(skipped_videos)} already processed videos:")
                for vid in skipped_videos[:5]:  # Show first 5
                    print(f"  - {vid}")
                if len(skipped_videos) > 5:
                    print(f"  ... and {len(skipped_videos) - 5} more")

            video_files = videos_to_process
            print(f"Remaining videos to process: {len(video_files)}")

        if len(video_files) == 0:
            print("No videos to process (all already exist or no videos found)")
            return

        for video_file in video_files:
            output_path = output_dir / video_file.name
            print(f"\nProcessing: {video_file.name}")
            self.process_video_file(
                str(video_file),
                str(output_path),
                chunk_size=chunk_size,
                overlap_t=overlap_t,
                upscale=upscale,
                upscale_mode=upscale_mode,
                tile_size_hw=tile_size_hw,
                overlap_hw=overlap_hw,
                crf=crf,
                auto_rotate=auto_rotate
            )

        print(f"\nProcessed {len(video_files)} videos")
        print(f"Results saved to: {output_dir}")
