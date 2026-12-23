"""Fixed-history branches, Eqs. (4)-(6). Only this offline fork receives GT."""

import hashlib
import time

import torch

from .core.sampler import sample_update
from .core.writeback import decode_causal, encode


def tensor_sha(value):
    return hashlib.sha256(value.contiguous().cpu().numpy().tobytes()).hexdigest()


def confusion(gt, pred, mask):
    idx = gt[mask].long() * 18 + pred[mask].long()
    return torch.bincount(idx, minlength=324).reshape(18, 18).cpu().numpy()


@torch.inference_mode()
def branches(
    state,
    observed,
    available,
    gt,
    mask,
    um,
    vae,
    net,
    diff,
    scale,
    prior,
    rs,
    past,
    zc,
    vis,
    policy,
):
    history = state.latents[None]
    anchor = tensor_sha(history)
    ph = tensor_sha(prior)
    target = encode(vae, torch.cat((past[:, :3], gt[None, None]), 1), scale)[:, -1]
    hidden = (vis < 1)[None, None].expand_as(zc)
    out = []
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(rs)
        torch.cuda.manual_seed_all(rs)
        noise = torch.randn(
            (history.shape[0], 11, *history.shape[2:]),
            device=history.device,
            dtype=history.dtype,
        )
        obsnoise = torch.randn_like(zc)
        rng = torch.cuda.get_rng_state().clone()
        ns = tensor_sha(noise)
        oh = tensor_sha(obsnoise)
        strengths = (0.0, 0.2) if policy == "C" else (0.0, 0.1, 0.2, 0.3, 0.6)
        jobs = [(s, mode) for s in strengths for mode in ("control", "hidden", "full")]
        for strength, mode in jobs:
            start = time.perf_counter()
            z = (
                target.clone()
                if mode == "full"
                else torch.where(hidden, target, zc)
                if mode == "hidden"
                else zc.clone()
            )
            before = (
                float(((z.float() - target.float())[hidden] ** 2).mean())
                if hidden.any()
                else None
            )
            if mode in ["hidden", "full"]:
                assert before == 0.0
            if mode == "full":
                assert torch.equal(z, target)
            torch.manual_seed(rs)
            torch.cuda.set_rng_state(rng)
            if strength == 0:
                revised = z.clone()
            else:
                revised, _ = sample_update(
                    diff,
                    net,
                    history,
                    z,
                    (strength * (1 - vis))[None],
                    {"metas": um},
                    noise=noise,
                    observation_noise=obsnoise,
                )
            after = (
                float(((revised.float() - target.float())[hidden] ** 2).mean())
                if hidden.any()
                else None
            )
            if strength == 0:
                assert torch.equal(revised, z) and after == before
            decoded = decode_causal(
                vae, torch.cat((history[:, -3:], revised[:, None]), 1), scale
            )
            pre = decoded[0, -1]
            patched = torch.where(available, observed, pre)
            reencoded = encode(
                vae, torch.cat((decoded[:, :3], patched[None, None]), 1), scale
            )[:, -1]
            rd = decode_causal(
                vae, torch.cat((history[:, -3:], reencoded[:, None]), 1), scale
            )[0, -1]
            torch.cuda.synchronize()
            assert (
                tensor_sha(history) == anchor
                and tensor_sha(prior) == ph
                and torch.equal(patched[available], observed[available])
            )
            out.append(
                {
                    "strength": strength,
                    "target_mode": mode,
                    "changed_confusions": {
                        st: confusion(gt, p, mask).tolist()
                        for st, p in [("pre_patch", pre), ("redecoded", rd)]
                    },
                    "hidden_latent_mse_before": before,
                    "hidden_latent_mse_after": after,
                    "full_latent_mse_before": float(
                        ((z.float() - target.float()) ** 2).mean()
                    ),
                    "hidden_spatial_cells": int((vis < 1).sum()),
                    "history_sha256": anchor,
                    "prior_sha256": ph,
                    "initial_noise_sha256": ns,
                    "observation_noise_sha256": oh,
                    "revision_seed": rs,
                    "branch_s": time.perf_counter() - start,
                    "anchor_unchanged": True,
                    "visible_patch_exact": True,
                }
            )
    return out
