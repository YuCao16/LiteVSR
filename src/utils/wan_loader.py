"""
Unified WAN model/VAE/scheduler loader
Handles version-specific imports and initialization
"""

import os
import sys
from pathlib import Path


def _setup_wan_path(model_type):
    """
    Setup sys.path for WAN version based on model type

    Args:
        model_type: Model type string (e.g., 'wan2_1_ti2v_1b', 'wan2_2_ti2v_5b')

    Returns:
        Path to WAN directory

    Raises:
        ValueError: If model type is not supported
    """
    # Determine WAN version directory
    utils_dir = Path(__file__).parent
    src_dir = utils_dir.parent

    if model_type in ['wan2_1_ti2v_1b']:
        wan_path = src_dir / 'Wan2.1'
    elif model_type in ['wan2_2_ti2v_5b']:
        wan_path = src_dir / 'Wan2.2'
    else:
        raise ValueError(
            f"Unsupported model type: {model_type}. "
            f"Supported models: ['wan2_1_ti2v_1b', 'wan2_2_ti2v_5b']"
        )

    # Add to sys.path if not already there
    wan_path_str = str(wan_path)
    if wan_path_str not in sys.path:
        sys.path.insert(0, wan_path_str)

    from .attention_compat import install_sdpa_fallback
    install_sdpa_fallback()

    return wan_path


def load_wan_model(config, device='cuda'):
    """
    Load WAN base model based on config

    Args:
        config: Config dict with keys:
            - model.type: Model type ('wan2_1_ti2v_1b' or 'wan2_2_ti2v_5b')
            - model.checkpoint_dir: Path to model checkpoint directory
        device: Device to load model on ('cuda' or 'cpu')

    Returns:
        WanModel instance

    Raises:
        ValueError: If model type is not supported
        FileNotFoundError: If checkpoint directory doesn't exist

    Example:
        >>> config = {'model': {'type': 'wan2_2_ti2v_5b', 'checkpoint_dir': 'checkpoints/Wan2.2-TI2V-5B'}}
        >>> model = load_wan_model(config, device='cuda')
    """
    model_config = config.get('model', {})
    model_type = model_config.get('type', 'wan2_2_ti2v_5b')
    checkpoint_dir = model_config.get('checkpoint_dir')

    # Setup WAN path and import
    _setup_wan_path(model_type)
    from wan.modules.model import WanModel

    # Load model
    if checkpoint_dir and os.path.exists(checkpoint_dir):
        model = WanModel.from_pretrained(checkpoint_dir)
    else:
        raise FileNotFoundError(
            f"Checkpoint directory not found: {checkpoint_dir}. "
            f"Please update config with correct checkpoint_dir."
        )

    # Move to device
    model = model.to(device)

    return model


def load_wan_vae(config, device='cuda'):
    """
    Load VAE based on model type

    Args:
        config: Config dict with keys:
            - model.type: Model type ('wan2_1_ti2v_1b' or 'wan2_2_ti2v_5b')
            - model.vae_path: Path to VAE checkpoint file
        device: Device to load VAE on ('cuda' or 'cpu')

    Returns:
        Tuple of (vae_wrapper, vae_model):
            - vae_wrapper: WanVAE or Wan2_2_VAE wrapper with encode/decode methods
            - vae_model: The underlying VAE model (vae_wrapper.model)

    Raises:
        ValueError: If model type is not supported
        FileNotFoundError: If VAE path doesn't exist

    Example:
        >>> config = {'model': {'type': 'wan2_2_ti2v_5b', 'vae_path': 'checkpoints/Wan2.2_VAE.pth'}}
        >>> vae_wrapper, vae = load_wan_vae(config, device='cuda')
    """
    model_config = config.get('model', {})
    model_type = model_config.get('type', 'wan2_2_ti2v_5b')
    vae_path = model_config.get('vae_path')

    # Validate VAE path
    if not vae_path or not os.path.exists(vae_path):
        raise FileNotFoundError(
            f"VAE checkpoint not found: {vae_path}. "
            f"Please update config with correct vae_path."
        )

    # Setup WAN path and import version-specific VAE
    _setup_wan_path(model_type)

    if model_type in ['wan2_1_ti2v_1b']:
        from wan.modules.vae import WanVAE
        vae_wrapper = WanVAE(vae_pth=vae_path, device=device)
        vae_info = "WAN 2.1 VAE (stride 4,8,8)"
    elif model_type in ['wan2_2_ti2v_5b']:
        from wan.modules.vae2_2 import Wan2_2_VAE
        vae_wrapper = Wan2_2_VAE(vae_pth=vae_path, device=device)
        vae_info = "WAN 2.2 VAE (stride 4,16,16)"

    vae_model = vae_wrapper.model

    return vae_wrapper, vae_model, vae_info


def load_wan_scheduler(config, device='cuda'):
    """
    Load Flow Matching scheduler

    Args:
        config: Config dict with keys:
            - model.type: Model type (determines which WAN version to import from)
        device: Device for scheduler (typically not used, kept for consistency)

    Returns:
        FlowUniPCMultistepScheduler instance

    Raises:
        ValueError: If model type is not supported

    Example:
        >>> config = {'model': {'type': 'wan2_2_ti2v_5b'}}
        >>> scheduler = load_wan_scheduler(config)
    """
    model_config = config.get('model', {})
    model_type = model_config.get('type', 'wan2_2_ti2v_5b')

    # Setup WAN path and import
    _setup_wan_path(model_type)
    from wan.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler

    # Create scheduler
    scheduler = FlowUniPCMultistepScheduler(
        num_train_timesteps=1000,
        shift=1,
        use_dynamic_shifting=False
    )

    # Initialize timesteps for add_noise to work
    scheduler.set_timesteps(1000)

    return scheduler
