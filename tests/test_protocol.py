import numpy as np
from palimpsest.protocol import masks, metrics
from palimpsest.protocol.splits import SCENES, seed_for


def test_events():
    # A broadcast view avoids allocating a sequence of full grids.
    labels = np.broadcast_to(np.array(4, dtype=np.uint8), (40, 200, 200, 16))
    a, events = masks.generate_one(SCENES["development"][0], labels)
    assert sorted(e["duration"] for e in events) == [2, 2, 4, 4, 8]
    assert a[:4].all() and a[-15:].all()
    assert (~a).any(axis=(1, 2)).sum() == 20
    assert sum(e["type"] == "target" for e in events) == 3
    assert np.array_equal(a, masks.generate_one(SCENES["development"][0], labels)[0])
    camera = np.ones((*a.shape, 2), bool)
    camera[..., 0] = False
    observed = masks.availability(a, camera)
    assert not observed[..., 0].any() and np.array_equal(observed[..., 1], a)


def test_frozen_counts():
    gt = np.array([4, 4, 17, 17])
    pred = np.array([7, 17, 4, 17])
    c = metrics.confusion(gt, pred, np.ones(4, bool))
    result = metrics.current(c, c)
    assert np.isclose(result["changed_iou"], 100 / 3)
    assert result["stale_false_free"] == result["stale_false_occupied"] == 50
    assert metrics.score(np.zeros_like(c))["iou"] is None


def test_seeds_and_noise():
    assert seed_for(1, "scene-0963", 4, "forecast") != seed_for(
        1, "scene-0963", 4, "revision"
    )
    a = np.ones((12, 12, 12), bool)
    a[0] = False
    gt = np.full_like(a, 17, dtype=int)
    gt[1:4] = 4
    x, m, _ = masks.noisy_observation(gt, a, "scene-0963", 1, 4, "heavy")
    gt[0] = 9
    y, n, _ = masks.noisy_observation(gt, a, "scene-0963", 1, 4, "heavy")
    assert np.array_equal(x, y) and np.array_equal(m, n) and (x[~m] == 17).all()
