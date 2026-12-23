"""Algorithm 1 lines 3 and 5. Selection precedes any post-sampling overlay."""

import numpy as np

from .motion import DYNAMIC, SHAPE, to_grid, to_world


def route(held, revised, available, method="HYB2"):
    """Eq. (7). Return pre-overlay labels and the hidden revision branch."""
    hd = np.isin(held, DYNAMIC)
    cd = np.isin(revised, DYNAMIC)
    hidden = ~available
    if method in ("HYB", "PAL_no_add"):
        return np.where(hidden & ~hd, held, revised), hidden & hd
    if method == "PAL_rule_clear":
        clear = hidden & hd & ~cd
        return np.where(
            clear, 17, np.where(hidden & ~cd & ~hd, held, revised)
        ), hidden & cd
    if method not in (
        "HYB2",
        "PAL_raw",
        "HYB2_anchor_bypass",
        "PAL_post",
        "PAL_pre_free",
        "PAL_pre_pinned",
        "HYB2_erase",
    ):
        raise ValueError(method)
    return np.where(hidden & ~cd & ~hd, held, revised), hidden & (hd | cd)


def insert(labels, hard, available, *, clear=False):
    """Overlay projected hidden labels. Hold+CV+Clear also frees unsupported dynamics."""
    if np.any((hard != 17) & available):
        raise ValueError("template intersects an observation")
    if clear:
        labels = np.where(
            ~available & np.isin(labels, DYNAMIC) & (hard == 17), 17, labels
        )
    return np.where(hard != 17, hard, labels)


def erasure(tracker, u, available, pose, previous_templates):

    # Cache the actually projected previous-frame template, including gap=0 frames.
    # Both cache and erase mask use visible-history tracking and ego only.
    current = {}
    new_union = u["hard"] != 17
    for k, tr in tracker.tracks.items():
        gap = tracker.frame - tr["last"]
        pts = tr["points"] + tr["velocity"] * 0.5 * gap
        q = to_grid(pts, pose)
        current[k] = {"points_world": to_world(q, pose), "class": tr["class"]}
    erase = np.zeros(SHAPE, bool)
    for tr in u["tracks"]:
        k = tr["id"]
        if k not in previous_templates:
            continue
        old = previous_templates[k]
        assert old["class"] == tr["class"] and tr["class"] in DYNAMIC
        q = to_grid(old["points_world"], pose)
        if len(q):
            erase[tuple(q.T)] = True
    erase &= ~available & ~new_union
    assert not (erase & available).any() and not (erase & new_union).any()

    return current, erase
