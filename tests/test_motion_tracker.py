import numpy as np
import pytest
from palimpsest.core.motion import SHAPE, Tracker, speed, to_world

I = np.eye(4)
blank = np.full(SHAPE, 17, np.uint8)
all_seen = np.ones(SHAPE, bool)
hidden = ~all_seen


def segment(x, n=10, label=4):
    z = blank.copy()
    z[x, 100 : 100 + n, 5] = label
    return z


@pytest.mark.parametrize("label,cap", [(2, 6), (9, 2), (7, 15), (4, 15)])
def test_speed_gate_and_clipping(label, cap):
    assert speed(label) == cap
    tr = Tracker("M1_post")
    tr.advance(segment(100, 1, label), all_seen, I)
    # Bias the predicted location to create an accepted high-speed observation.
    tr.tracks[1]["velocity"] = np.array([cap, 0.0, 0.0])
    x = 100 + int(cap * 0.9 / 0.4)
    tr.advance(segment(x, 1, label), all_seen, I)
    assert np.isclose(np.linalg.norm(tr.tracks[1]["velocity"]), cap)
    tr = Tracker("M1_post")
    tr.advance(segment(100, 1, label), all_seen, I)
    tr.advance(segment(100 + int(cap * 0.5 / 0.4) + 1, 1, label), all_seen, I)
    assert tr.uid == 2


def test_six_connected_and_masked():
    z = segment(100, 2)
    z[101, 102, 5] = 4
    z[110, 100, 1] = 4
    a = all_seen.copy()
    a[110] = False
    obs = Tracker("M1_post").components(z, a, I)
    assert sorted(len(o["points"]) for o in obs) == [1, 2]


@pytest.mark.parametrize("n,last", [(2, 0), (3, 1)])
def test_refresh_gate(n, last):
    tr = Tracker("M1_post")
    tr.advance(segment(100), all_seen, I)
    tr.advance(segment(100, n), all_seen, I)
    assert tr.uid == 1 and tr.tracks[1]["last"] == last
    assert len(tr.tracks[1]["points"]) == (n if last else 10)


@pytest.mark.parametrize("visible,writes", [(2, 8), (3, 0)])
def test_translate_before_gate_and_write_hidden_only(visible, writes):
    tr = Tracker("M1_post")
    tr.advance(segment(100), all_seen, I)
    tr.advance(segment(102), all_seen, I)
    a = hidden.copy()
    a[102] = True
    a[104, 100 : 100 + visible, 5] = True
    out = tr.advance(blank, a, I)["hard"]
    assert np.sum(out != 17) == writes and (out[a] == 17).all()
    assert (out[104, 100 + visible :, 5] == 4).sum() == writes


@pytest.mark.parametrize("last,winner", [(0, 9), (1, 4)])
def test_refresh_then_larger_id(last, winner):
    tr = Tracker("M1_post")
    tr.frame = 1
    points = to_world(np.array([[100, 100, 5]]), I)
    for k, c, t in [(2, 9, 0), (1, 4, last)]:
        tr.tracks[k] = {
            "class": c,
            "points": points,
            "center": points.mean(0),
            "velocity": np.zeros(3),
            "last": t,
        }
    assert tr.advance(blank, hidden, I)["hard"][100, 100, 5] == winner


def test_expiration():
    tr = Tracker("M1_post")
    tr.advance(segment(100), all_seen, I)
    for gap in range(1, 10):
        assert bool(tr.advance(blank, hidden, I)["tracks"]) == (gap <= 8)
