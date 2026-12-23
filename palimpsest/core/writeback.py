"""Eqs. (1) and (9). Causal label restoration and observation-only memory."""

import numpy as np

from .motion import DYNAMIC, ORIGIN, SHAPE, to_world


def hold_nearest(previous, previous_pose, current_pose):
    """Inverse gather at current voxel centers; nearest old voxel center; OOB free."""
    ix = np.indices(SHAPE, dtype=np.int32).reshape(3, -1).T
    world = to_world(ix, current_pose)
    old_local = (world - previous_pose[:3, 3]) @ previous_pose[:3, :3]
    q = np.floor((old_local - ORIGIN) / 0.4).astype(np.int64)
    ok = ((q >= 0) & (q < np.asarray(SHAPE))).all(1)
    out = np.full(np.prod(SHAPE), 17, np.int64)
    out[ok] = previous[tuple(q[ok].T)]
    return out.reshape(SHAPE)


def advance_age(age, available, p0, p1):
    return np.where(available, 0, hold_nearest(age, p0, p1) + 1).astype(np.int64)


def decay(memory, age, td, ts):
    tau = np.where(np.isin(memory, DYNAMIC), td, ts)
    alive = age <= tau * np.log(2.0)
    return np.where(alive, memory, 17).astype(np.int64)


def advance_memory(memory, age, observed, available, p0, p1):
    m = hold_nearest(memory, p0, p1)
    a = hold_nearest(age, p0, p1) + 1
    m = np.where(available, observed, m)
    a = np.where(available, 0, a)
    return m, a


def restore(observed, available, candidate, *, where=np.where):
    """Algorithm 1 line 6. Observations have the last word, including free space."""
    if observed.shape != candidate.shape or available.shape != candidate.shape:
        raise ValueError("expected matching shapes")
    return where(available, observed, candidate)


def encode(vae, x, scale):
    """Frozen posterior mean, without sampling the variance channels."""
    z, _ = vae.forward_encoder(x)
    return z[:, :64].permute(0, 2, 1, 3, 4) * scale


def encode_current(vae, past, current, scale):
    import torch

    if past.shape[1] != 3:
        raise ValueError("expected three decoded context frames")
    return encode(vae, torch.cat((past, current[None, None]), dim=1), scale)[:, -1]


def decode_causal(vae, window, scale):
    assert window.shape[1] == 4
    return vae.forward_decoder(
        (window / scale).permute(0, 2, 1, 3, 4),
        shapes=[[200, 200], [100, 100], [50, 50]],
        input_shape=[window.shape[0], 4, 200, 200, 16],
    ).argmax(-1)
