"""SDPA fallback for Wan's ``flash_attention`` when flash-attn is not installed."""

import sys
import torch


def flash_attention_sdpa(q, k, v, q_lens=None, k_lens=None,
                         dropout_p=0., softmax_scale=None, q_scale=None,
                         causal=False, window_size=(-1, -1),
                         deterministic=False, dtype=torch.bfloat16, version=None):
    out_dtype = q.dtype
    if q.dtype not in (torch.float16, torch.bfloat16):
        q, k, v = q.to(dtype), k.to(dtype), v.to(dtype)
    if q_scale is not None:
        q = q * q_scale

    B, Lk = k.shape[0], k.shape[1]
    attn_mask = None
    if k_lens is not None:
        idx = torch.arange(Lk, device=k.device).unsqueeze(0)
        attn_mask = (idx < k_lens.to(k.device).unsqueeze(1)).view(B, 1, 1, Lk)

    out = torch.nn.functional.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
        attn_mask=attn_mask, is_causal=causal,
        dropout_p=dropout_p, scale=softmax_scale,
    )
    return out.transpose(1, 2).contiguous().to(out_dtype)


def install_sdpa_fallback():
    """Patch wan.modules.attention (and any importers) if flash-attn is missing."""
    from wan.modules import attention as _attn

    if _attn.FLASH_ATTN_2_AVAILABLE or _attn.FLASH_ATTN_3_AVAILABLE:
        return

    _attn.flash_attention = flash_attention_sdpa
    # model.py binds flash_attention at import time; rebind if it's already loaded.
    model_mod = sys.modules.get('wan.modules.model')
    if model_mod is not None:
        model_mod.flash_attention = flash_attention_sdpa
    print("[LiteVSR] flash-attn not found, using PyTorch SDPA fallback.")
