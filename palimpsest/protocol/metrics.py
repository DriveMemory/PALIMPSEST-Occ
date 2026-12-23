"""Scene-level evaluation, Eqs. (2)-(3). Empty denominators remain undefined."""

import numpy as np

from ..core.writeback import hold_nearest


def score(c, classes=range(17)):
    c = np.asarray(c, float)
    diag = np.diag(c)
    d = c.sum(0) + c.sum(1) - diag
    i = np.asarray(list(classes))
    v = d[i] > 0
    inter = c[:17, :17].sum()
    u = c[:17, :].sum() + c[:, :17].sum() - inter
    return {
        "miou": float((diag[i][v] / d[i][v]).mean() * 100) if v.any() else None,
        "iou": float(inter / u * 100) if u else None,
    }


def interval(v):
    v = np.array([x for x in v if x is not None])
    rng = np.random.default_rng(2026)
    return {
        "mean": float(v.mean()) if len(v) else None,
        "ci95": np.percentile(
            v[rng.integers(len(v), size=(1000, len(v)))].mean(1), [2.5, 97.5]
        ).tolist()
        if len(v)
        else None,
        "scenes": len(v),
    }


def confusion(truth, pred, mask):
    codes = truth[mask].astype(np.int64) * 18 + pred[mask]
    return np.bincount(codes, minlength=324).reshape(18, 18)


def current(retained, changed):
    occ = changed[:17, :].sum()
    free = changed[17, :].sum()
    return dict(
        retained_iou=score(retained)["iou"],
        changed_iou=score(changed)["iou"],
        changed_miou=score(changed)["miou"],
        hidden_total_iou=score(retained + changed)["iou"],
        stale_false_free=float(100 * changed[:17, 17].sum() / occ) if occ else None,
        stale_false_occupied=float(100 * changed[17, :17].sum() / free)
        if free
        else None,
    )


def transport(mask, source, destination, camera):
    return (hold_nearest(mask.astype(np.int64), source, destination) == 1) & camera


def paired(left, right, complete=True, order=None):
    """Maps from (scene, seed) to scores. Pass frozen scene order for placement."""
    scenes = (
        sorted({s for s, _ in left.keys() & right.keys()}) if order is None else order
    )
    values = []
    for s in scenes:
        pairs = [(left.get((s, k)), right.get((s, k))) for k in (0, 1, 2)]
        delta = [
            a - b
            for a, b in pairs
            if a is not None and b is not None and np.isfinite([a, b]).all()
        ]
        if len(delta) == 3 or (not complete and delta):
            values.append(float(np.mean(delta)))
    return interval(values)
