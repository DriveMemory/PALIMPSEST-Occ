"""Equation (5). Spatial replacement on the respaced DDPM schedule."""

import numpy as np


def thresholds(strength, steps=10, *, ceil=np.ceil):
    return ceil(strength * steps - 1e-6)


def replace_at(i, threshold, steps=10):
    return (i + 1 >= threshold) & (threshold < steps)


def endpoint(sample, anchor, threshold, *, where=np.where):
    return where(threshold == 0, anchor, sample)


def revise(anchor, strength, sample):
    """All-zero fields bypass the entire reverse call, including its RNG."""
    if bool((strength == 0).all()):
        return anchor.copy() if isinstance(anchor, np.ndarray) else anchor.clone()
    return sample(anchor, strength)


def placement(anchor, hard, pin, strength, mode, *, where=np.where):
    """Only pre-sampling variants change the anchor. Pin the whole latent cell."""
    if mode not in ("PAL_pre_free", "PAL_pre_pinned"):
        return anchor, strength
    return where(hard != 17, hard, anchor), (
        where(pin, 0.0, strength) if mode == "PAL_pre_pinned" else strength
    )


def sample_update(
    diffusion,
    model,
    history,
    composed,
    strength,
    model_kwargs,
    noise=None,
    observation_noise=None,
):
    import torch

    # history [B,4,C,H,W]; composed [B,C,H,W]; strength [B,H,W]
    if (
        history.ndim != 5
        or history.shape[1] != 4
        or composed.shape != history[:, 0].shape
    ):
        raise ValueError("expected four history frames and one composed frame")
    if strength.shape != (history.shape[0], history.shape[3], history.shape[4]):
        raise ValueError("invalid strength shape")
    if not torch.isfinite(strength).all() or ((strength < 0) | (strength > 1)).any():
        raise ValueError("strength must be in [0,1]")
    if "cfg_scale" in model_kwargs:
        raise ValueError("CFG is disabled")
    B, _, C, H, W = history.shape
    shape = (B, 11, C, H, W)
    device = history.device
    if noise is None:
        noise = torch.randn(shape, device=device, dtype=history.dtype)
    if tuple(noise.shape) != shape:
        raise ValueError("bad initial noise shape")
    img = noise.clone()
    img[:, :4] = history
    K = diffusion.num_timesteps
    threshold = thresholds(strength, K, ceil=torch.ceil).long()[:, None]
    if observation_noise is None and bool((threshold < K).any()):
        observation_noise = torch.randn_like(composed)
    for i in range(K - 1, -1, -1):
        t = torch.full((B,), i, device=device, dtype=torch.long)
        replace = replace_at(i, threshold, K)
        if bool(replace.any()):
            noised = diffusion.q_sample(composed, t, noise=observation_noise)
            img[:, 4] = torch.where(replace, noised, img[:, 4])
        img = diffusion.p_sample(
            model, img, t, clip_denoised=False, model_kwargs=model_kwargs
        )["sample"]
        img[:, :4] = history
        if i == 0:
            img[:, 4] = endpoint(img[:, 4], composed, threshold, where=torch.where)
    return img[:, 4], img[:, 5:]
