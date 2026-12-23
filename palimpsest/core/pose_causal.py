"""Policy C, Algorithm 1 lines 2 and 8. All poses map ego to world."""

import numpy as np

from .writeback import hold_nearest


def project(x):
    u, _, v = np.linalg.svd(x[:3, :3])
    x[:3, :3] = u @ v
    R = x[:3, :3]
    assert (
        np.linalg.norm(R.T @ R - np.eye(3), np.inf) < 1e-12
        and abs(np.linalg.det(R) - 1) < 1e-12
    )
    return x


def pose_err(x, y):
    R = y[:3, :3].T @ x[:3, :3]
    return [
        float(np.linalg.norm(x[:3, 3] - y[:3, 3])),
        float(abs(np.degrees(np.arctan2(R[1, 0], R[0, 0])))),
        float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))),
    ]


def warp(v, src, dst):
    # Offset every label to make fill 17 uniquely identifiable, invert after gather.
    y = hold_nearest(v + 18, src, dst)
    ok = y != 17
    y[ok] -= 18
    return y, ok


def window(poses, start, cutoff, policy):
    """Return eleven poses. Only policy O may read beyond the cutoff."""
    if cutoff - start not in (3, 4) or start < 0 or cutoff >= len(poses):
        raise ValueError("invalid temporal window")
    if policy == "O":
        if start + 11 > len(poses):
            raise ValueError("missing recorded poses")
        return np.stack(poses[start : start + 11])
    if policy != "C":
        raise ValueError(policy)
    return extrapolate(poses[: cutoff + 1], start, cutoff)


def extrapolate(prefix, start, cutoff):
    if len(prefix) != cutoff + 1 or cutoff - start not in (3, 4) or start < 0:
        raise ValueError("pass the observed prefix only")
    p = list(prefix[start:])
    step = project(np.linalg.inv(p[-2]) @ p[-1])
    while len(p) < 11:
        p.append(project(p[-1] @ step))
    return np.stack(p)


def check_prefix(poses, start, cutoff):
    """Replace unavailable poses outside the conditioning boundary."""
    ref = window(poses, start, cutoff, "C")
    rng = np.random.default_rng(100 + cutoff)
    for fill in (np.nan, rng.normal(size=np.shape(poses[cutoff + 1 :])) * 100):
        altered = np.array(poses, dtype=float, copy=True)
        altered[cutoff + 1 :] = fill
        if window(altered, start, cutoff, "C").tobytes() != ref.tobytes():
            raise AssertionError("future pose changed the prefix condition")
    return ref


def causal_aligned_anchor(prior, source, arrival, observed, available):
    """Align only the newest decoded grid before restoring observations."""
    from .writeback import restore

    aligned, valid = warp(prior, source, arrival)
    return restore(observed, available, aligned), valid
