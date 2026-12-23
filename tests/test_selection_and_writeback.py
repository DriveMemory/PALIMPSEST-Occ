from itertools import product

import numpy as np
import pytest
from palimpsest.core.motion import SHAPE
from palimpsest.core.sampler import endpoint, placement, replace_at, revise, thresholds
from palimpsest.core.selection import insert, route
from palimpsest.core.writeback import advance_memory, decay, restore


@pytest.mark.parametrize(
    "method",
    ["HYB2", "PAL_raw", "HYB2_anchor_bypass", "PAL_no_add", "HYB", "PAL_rule_clear"],
)
def test_all_label_pairs(method):
    dynamic = {2, 3, 4, 5, 6, 7, 9, 10}
    cases = list(product(range(18), range(18), [False, True]))
    h, c, a = map(np.array, zip(*cases))
    selected, revised = route(h, c, a, method)
    for i, (held, candidate, visible) in enumerate(cases):
        if visible:
            expected = candidate
        elif method in ("HYB", "PAL_no_add"):
            expected = candidate if held in dynamic else held
        elif method == "PAL_rule_clear":
            expected = (
                candidate if candidate in dynamic else 17 if held in dynamic else held
            )
        else:
            expected = candidate if held in dynamic or candidate in dynamic else held
            assert revised[i] == (held in dynamic or candidate in dynamic)
        assert selected[i] == expected


def test_motion_then_observation():
    a = np.array([False, True, True, False])
    x = np.array([4, 4, 1, 4])
    hard = np.array([9, 17, 17, 17])
    result = restore(np.array([17, 17, 2, 17]), a, insert(x, hard, a, clear=True))
    assert result.tolist() == [9, 17, 2, 17]
    with pytest.raises(ValueError):
        insert(x, np.ones(4), a)


def test_observations_alone_refresh_raw_memory():
    old = np.full(SHAPE, 4)
    a = np.zeros(SHAPE, bool)
    a[0] = True
    out, age = advance_memory(
        old, np.ones_like(old), np.full(SHAPE, 17), a, np.eye(4), np.eye(4)
    )
    assert (out[0] == 17).all() and (age[0] == 0).all()
    assert (out[1:] == 4).all() and (age[1:] == 2).all()
    assert decay(np.array([4, 4, 1]), np.array([1, 2, 2]), 2, np.inf).tolist() == [
        4,
        17,
        1,
    ]


def test_bypass_is_an_independent_copy():
    x = np.array([1.0, 2.0])
    result = revise(x, np.zeros(2), lambda *_: pytest.fail("sampler called"))
    assert np.array_equal(x, result) and not np.shares_memory(x, result)


def test_released_and_pinned_endpoint():
    anchor = np.array([1, 2])
    hard = np.array([4, 17])
    strength = np.array([0.3, 0.3])
    pin = np.array([True, False])
    released, original = placement(anchor, hard, pin, strength, "PAL_pre_free")
    pinned, new = placement(anchor, hard, pin, strength, "PAL_pre_pinned")
    assert np.array_equal(released, pinned) and released.tolist() == [4, 2]
    assert original.tolist() == [0.3, 0.3] and new.tolist() == [0.0, 0.3]
    assert endpoint(np.array([9, 9]), pinned, thresholds(new)).tolist() == [4, 9]
    assert np.array_equal(placement(anchor, hard, pin, strength, "PAL_post")[0], anchor)
    assert revise(
        pinned, new, lambda z, s: endpoint(np.zeros(2), z, thresholds(s))
    ).tolist() == [4, 0]


@pytest.mark.parametrize(
    "s,last", [(0, 0), (0.1, 0), (0.2, 1), (0.3, 2), (0.6, 5), (1, None)]
)
def test_inclusive_last_replacement(s, last):
    active = [i for i in reversed(range(10)) if replace_at(i, thresholds(s))]
    assert (active[-1] if active else None) == last
