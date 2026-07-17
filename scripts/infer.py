#!/usr/bin/env python3
"""
Inference script for LiteVSR
Super-resolve LR videos using trained model
"""

import os
import sys
import warnings
import argparse
import yaml
from pathlib import Path

# Suppress warnings
warnings.filterwarnings('ignore', category=UserWarning, module='torchvision.io._video_deprecation_warning')
warnings.filterwarnings('ignore', category=FutureWarning)

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.inference import VSRInferenceModule


def load_config(config_path: str) -> dict:
    """Load YAML configuration file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def main():
    parser = argparse.ArgumentParser(
        description="Super-resolve LR videos using trained LiteVSR model"
    )

    # Required arguments (checkpoint optional for baseline mode)
    parser.add_argument(
        '--checkpoint',
        type=str,
        default=None,
        help='Path to trained checkpoint (.ckpt file), not needed for --baseline mode'
    )
    parser.add_argument(
        '--config',
        type=str,
        default=None,
        help='Path to training config file (default: auto-detect from checkpoint directory)'
    )
    parser.add_argument(
        '--input_dir',
        type=str,
        required=True,
        help='Directory containing LR videos'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        required=True,
        help='Directory to save SR videos'
    )

    # Optional arguments
    parser.add_argument(
        '--chunk_len',
        type=int,
        default=0,
        help='Chunk length for temporal chunking, 0 for no chunking (default: 0)'
    )
    parser.add_argument(
        '--overlap_t',
        type=int,
        default=8,
        help='Temporal overlap between chunks (default: 8)'
    )
    parser.add_argument(
        '--upscale',
        type=int,
        default=4,
        help='Upscaling factor (default: 4 for 4x SR)'
    )
    parser.add_argument(
        '--upscale_mode',
        type=str,
        default='bilinear',
        help='Upscaling interpolation mode (default: bilinear)'
    )
    parser.add_argument(
        '--tile_size',
        type=int,
        nargs=2,
        default=[0, 0],
        help='Spatial tile size [h w], (0, 0) for no tiling (default: 0 0)'
    )
    parser.add_argument(
        '--overlap_hw',
        type=int,
        nargs=2,
        default=[32, 32],
        help='Spatial overlap [h w] (default: 32 32)'
    )
    parser.add_argument(
        '--num_steps',
        type=int,
        default=15,
        help='Number of diffusion sampling steps (default: 15)'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cuda',
        help='Device to use: cuda or cpu (default: cuda)'
    )
    parser.add_argument(
        '--inference_start_t',
        type=float,
        default=0.0,
        help='Starting t for multi-step noise_to_gt mode: 0.0=pure noise (default), >0=mixed state (faster but lower quality)'
    )
    parser.add_argument(
        '--baseline',
        action='store_true',
        help='Baseline mode: denoise without LR conditioning (tests pretrained model only)'
    )
    parser.add_argument(
        '--crf',
        type=int,
        default=23,
        help='Video quality: CRF value (0=lossless, 18=high, 23=medium, 28=low, 51=worst). Lower=better quality but larger file. (default: 23)'
    )
    parser.add_argument(
        '--use_cfg',
        action='store_true',
        help='Enable Classifier-Free Guidance (CFG) for better quality'
    )
    parser.add_argument(
        '--cfg_scale',
        type=float,
        default=5.0,
        help='CFG guidance scale (default: 5.0, typical range: 3.0-7.0)'
    )
    parser.add_argument(
        '--negative_prompt_path',
        type=str,
        default='checkpoints/embeddings/negative_prompts/wan_negative_prompt.pth',
        help='Path to pre-saved negative prompt embedding (default: checkpoints/embeddings/negative_prompts/wan_negative_prompt.pth)'
    )
    parser.add_argument(
        '--positive_prompt_path',
        type=str,
        default=None,
        help='Path to pre-saved positive prompt embedding (optional, uses null prompt if not provided)'
    )
    parser.add_argument(
        '--noise_seed',
        type=int,
        default=None,
        help='Fixed noise seed for reproducible results across chunks/tiles (default: None = random)'
    )
    parser.add_argument(
        '--resume',
        action='store_true',
        help='Resume from previous run: skip videos that already exist in output_dir'
    )
    parser.add_argument(
        '--auto_rotate',
        action='store_true',
        help='Apply rotation from video metadata before super-resolution (default: off)'
    )
    parser.add_argument(
        '--controlnet_end',
        type=float,
        default=0.0,
        help='ControlNet guidance ends at this progress (0=GT/always apply, 0.5=halfway, 1=noise/never apply). Default: 0.0'
    )
    parser.add_argument(
        '--control_chunk_size',
        type=int,
        default=0,
        help='Chunk size for Intra-Adapter temporal chunking (in latent frames), 0 to disable (default: 0)'
    )

    args = parser.parse_args()

    # Validate checkpoint
    if not args.baseline and args.checkpoint is None:
        print(f"Error: --checkpoint is required when not using --baseline mode")
        return

    if args.checkpoint is not None and not os.path.exists(args.checkpoint):
        print(f"Error: Checkpoint not found: {args.checkpoint}")
        return

    # Auto-detect config from checkpoint directory if not provided
    if args.config is None:
        if args.checkpoint is None:
            print(f"Error: --config is required when --checkpoint is not provided")
            return

        # Look for config.yaml in checkpoint's parent directory
        # Path structure: experiments/run_name/checkpoints/last.ckpt
        # Config is at: experiments/run_name/config.yaml
        checkpoint_dir = os.path.dirname(args.checkpoint)  # experiments/run_name/checkpoints
        experiment_dir = os.path.dirname(checkpoint_dir)    # experiments/run_name
        config_path = os.path.join(experiment_dir, 'config.yaml')

        if not os.path.exists(config_path):
            print(f"Error: Could not auto-detect config.yaml")
            print(f"Tried: {config_path}")
            print(f"Please provide --config explicitly")
            return

        args.config = config_path
        print(f"Auto-detected config: {args.config}")

    if not os.path.exists(args.config):
        print(f"Error: Config file not found: {args.config}")
        return

    if not os.path.exists(args.input_dir):
        print(f"Error: Input directory not found: {args.input_dir}")
        return

    # Load config
    config = load_config(args.config)

    # Initialize inference module
    print("="*50)
    print("LiteVSR Inference")
    print("="*50)
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Input dir: {args.input_dir}")
    print(f"Output dir: {args.output_dir}")
    print(f"Chunk length: {args.chunk_len} (0 = no chunking)")
    print(f"Temporal overlap: {args.overlap_t}")
    print(f"Upscale: {args.upscale}x ({args.upscale_mode})")
    print(f"Tile size: {args.tile_size[0]}x{args.tile_size[1]}")
    print(f"Spatial overlap: {args.overlap_hw[0]}x{args.overlap_hw[1]}")
    print(f"Euler ODE steps: {args.num_steps}")
    print(f"Baseline mode: {args.baseline} (no LR conditioning)" if args.baseline else "Baseline mode: False")
    print(f"CFG enabled: {args.use_cfg}" + (f" (scale={args.cfg_scale})" if args.use_cfg else ""))
    if args.use_cfg:
        print(f"  Negative prompt: {args.negative_prompt_path}")
        if args.positive_prompt_path:
            print(f"  Positive prompt: {args.positive_prompt_path}")
        else:
            print(f"  Positive prompt: null (no text guidance)")
    print(f"Video quality (CRF): {args.crf} ({'lossless' if args.crf == 0 else 'lossy'})")
    print(f"Device: {args.device}")
    if args.noise_seed is not None:
        print(f"Noise seed: {args.noise_seed} (fixed for reproducibility)")
    else:
        print(f"Noise seed: random")
    if args.resume:
        print(f"Resume mode: Enabled (skip existing videos)")
    if args.controlnet_end > 0:
        print(f"ControlNet guidance: ends at {args.controlnet_end:.1%} progress (0=GT)")
    if args.control_chunk_size > 0:
        print(f"Intra-Adapter Chunking: size={args.control_chunk_size} latent frames")
    print("="*50)

    inference_module = VSRInferenceModule(
        checkpoint_path=args.checkpoint,
        config=config,
        device=args.device,
        num_inference_steps=args.num_steps,
        inference_start_t=args.inference_start_t,
        use_baseline=args.baseline,
        use_cfg=args.use_cfg,
        cfg_scale=args.cfg_scale,
        negative_prompt_path=args.negative_prompt_path,
        positive_prompt_path=args.positive_prompt_path,
        noise_seed=args.noise_seed,
        controlnet_end=args.controlnet_end,
        control_chunk_size=args.control_chunk_size
    )

    # Process videos
    inference_module.process_directory(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        chunk_size=args.chunk_len,
        overlap_t=args.overlap_t,
        upscale=args.upscale,
        upscale_mode=args.upscale_mode,
        tile_size_hw=tuple(args.tile_size),
        overlap_hw=tuple(args.overlap_hw),
        crf=args.crf,
        resume=args.resume,
        auto_rotate=args.auto_rotate
    )

    print("\n" + "="*50)
    print("Inference completed!")
    print("="*50)


if __name__ == "__main__":
    main()
