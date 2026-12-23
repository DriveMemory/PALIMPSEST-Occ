import numpy as np
import pytest
from palimpsest.core.motion import SHAPE
from palimpsest.core.pose_causal import (
    causal_aligned_anchor,
    check_prefix,
    extrapolate,
    warp,
    window,
)

I = np.eye(4)


def test_identity_all_labels():
    x = (np.arange(np.prod(SHAPE)) % 18).reshape(SHAPE)
    y, valid = warp(x, I, I)
    assert valid.all() and np.array_equal(x, y)


def test_combined_rotation_translation():
    pose = I.copy()
    pose[:2, :2] = [[0, -1], [1, 0]]
    pose[0, 3] = 0.4
    v = np.full(SHAPE, 17)
    v[102, 103, 4] = 6
    r, ok = warp(v, I, pose)
    assert np.argwhere(r == 6).tolist() == [[103, 98, 4]]
    assert ok[103, 98, 4] and (~ok).any() and (r[~ok] == 17).all()
    a = np.zeros(SHAPE, bool)
    a[103, 98, 4] = True
    out, _ = causal_aligned_anchor(v, I, pose, np.full(SHAPE, 17), a)
    assert (out == 17).all()


@pytest.mark.parametrize("start", [0, 1])
def test_body_increment_and_poison(start):
    p = I.copy()
    p[1, 3] = 1
    step = I.copy()
    step[0, 3] = 0.4
    step[:2, :2] = [[0, -1], [1, 0]]
    poses = np.stack([p @ np.linalg.matrix_power(step, k) for k in range(12)])
    recorded = window(poses, start, 4, "O")
    causal = check_prefix(poses, start, 4)
    np.testing.assert_allclose(causal, recorded, atol=1e-12)
    for suffix in (np.nan, np.random.default_rng(10).normal(size=(7, 4, 4))):
        test = poses.copy()
        test[5:] = suffix
        assert window(test, start, 4, "C").tobytes() == causal.tobytes()
        assert window(test, start, 4, "O").tobytes() != recorded.tobytes()
    with pytest.raises(ValueError):
        extrapolate(poses, start, 4)
