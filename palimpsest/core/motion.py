"""Eq. (8), Algorithm 1 lines 4-5. Visible-history tracking in world coordinates."""

import numpy as np
from scipy import ndimage as ndi

DYNAMIC = (2, 3, 4, 5, 6, 7, 9, 10)
SHAPE = (200, 200, 16)
ORIGIN = np.array([-40.0, -40.0, -1.0])


def speed(c):
    return 6.0 if c == 2 else 2.0 if c == 9 else 15.0


def to_world(indices, pose):
    p = (indices + 0.5) * 0.4 + ORIGIN
    return p @ pose[:3, :3].T + pose[:3, 3]


def to_grid(points, pose):
    p = (points - pose[:3, 3]) @ pose[:3, :3]
    q = np.floor((p - ORIGIN) / 0.4).astype(np.int64)
    return np.unique(q[((q >= 0) & (q < np.array(SHAPE))).all(1)], axis=0)


class Tracker:
    def __init__(self, mode):
        self.mode = mode
        self.tracks = {}
        self.uid = 0
        self.frame = -1
        self.current = None
        self.trace = []

    def components(self, observed, available, pose):
        out = []
        # Values outside availability never enter component labeling or centroid/velocity.
        for c in DYNAMIC:
            lab, n = ndi.label((observed == c) & available)
            for j, sl in enumerate(ndi.find_objects(lab), 1):
                if sl is None:
                    continue
                ix = np.argwhere(lab[sl] == j) + np.array([x.start for x in sl])
                points = to_world(ix, pose)
                out.append({"class": c, "points": points, "center": points.mean(0)})
        return out

    def advance(self, observed, available, pose):
        assert observed.shape == SHAPE and available.shape == SHAPE
        self.frame += 1
        t = self.frame
        obs = self.components(observed, available, pose)
        pairs = []
        for k, tr in self.tracks.items():
            gap = t - tr["last"]
            pred = tr["center"] + tr["velocity"] * 0.5 * gap
            for j, ob in enumerate(obs):
                if ob["class"] != tr["class"]:
                    continue
                d = float(np.linalg.norm(ob["center"] - pred))
                if d <= speed(tr["class"]) * 0.5:
                    pairs.append((d, k, j))
        used = set()
        matched = set()
        snap = []
        for d, k, j in sorted(pairs):
            if k in matched or j in used:
                continue
            matched.add(k)
            used.add(j)
            tr = self.tracks[k]
            ob = obs[j]
            # A partial visible fragment must not replace a mostly hidden object's template.
            if len(ob["points"]) / max(1, len(tr["points"])) >= 0.3:
                history = (tr["history"] + [(t, ob["center"])])[-3:]
                v = np.mean(
                    [
                        (b - a) / (0.5 * (tb - ta))
                        for (ta, a), (tb, b) in zip(history[:-1], history[1:])
                    ],
                    0,
                )
                norm = np.linalg.norm(v)
                v = v * min(1.0, speed(tr["class"]) / max(norm, 1e-12))
                tr.update(
                    points=ob["points"],
                    center=ob["center"],
                    last=t,
                    velocity=v,
                    history=history,
                )
        for j, ob in enumerate(obs):
            if j in used:
                continue
            self.uid += 1
            self.tracks[self.uid] = {
                **ob,
                "last": t,
                "velocity": np.zeros(3),
                "history": [(t, ob["center"])],
            }
        hard = np.full(SHAPE, 17, np.uint8)
        union = hard.copy()
        expire = []
        for k, tr in sorted(self.tracks.items(), key=lambda kv: (kv[1]["last"], kv[0])):
            gap = t - tr["last"]
            if gap > 8:
                expire.append(k)
                continue
            velocity = np.zeros(3) if self.mode == "M1_zero" else tr["velocity"]
            pts = tr["points"] + velocity * 0.5 * gap
            q = to_grid(pts, pose)
            if not len(q):
                continue
            frac = float(available[tuple(q.T)].mean())
            if gap and frac >= 0.3:
                if k not in matched:
                    expire.append(k)
                continue
            if gap == 0 or frac >= 0.3:
                continue
            q = q[~available[tuple(q.T)]]
            if not len(q):
                continue
            hard[tuple(q.T)] = tr["class"]
            union[tuple(q.T)] = tr["class"]
            radius = min(3.0, 0.5 + 0.25 * gap)
            if self.mode == "M2":
                # BEV disk: sweep longitudinal and lateral equally; preserve template height.
                r = int(np.ceil(radius / 0.4))
                d = np.array(
                    [
                        (x, y, 0)
                        for x in range(-r, r + 1)
                        for y in range(-r, r + 1)
                        if (x * 0.4) ** 2 + (y * 0.4) ** 2 <= radius**2
                    ]
                )
                for off in d:
                    z = q + off
                    z = z[((z >= 0) & (z < np.array(SHAPE))).all(1)]
                    z = z[~available[tuple(z.T)]]
                    union[tuple(z.T)] = tr["class"]
            snap.append(
                {
                    "id": k,
                    "class": tr["class"],
                    "last_visible": tr["last"],
                    "hidden_frames": gap,
                    "visible_fraction": frac,
                    "velocity_world_mps": velocity.tolist(),
                    "last_center_world": tr["center"].tolist(),
                    "predicted_center_world": (
                        tr["center"] + velocity * 0.5 * gap
                    ).tolist(),
                    "radius_m": radius,
                    "template_voxels": len(tr["points"]),
                    "written_voxels": len(q),
                }
            )
        for k in expire:
            del self.tracks[k]
        low = (union != 17) & (hard == 17)
        write = union if self.mode == "M2" else hard
        pin = (write != 17).reshape(25, 8, 25, 8, 16).any((1, 3, 4))
        self.current = {
            "hard": hard,
            "union": union,
            "low": low,
            "pin": pin,
            "tracks": snap,
            "available_bev": available.any(2),
        }
        self.trace.append(
            {
                "frame": t,
                "tracks_total": len(self.tracks),
                "extrapolated_tracks": snap,
                "hard_voxels": int((hard != 17).sum()),
                "low_confidence_voxels": int(low.sum()),
                "pin_cells": int(pin.sum()),
            }
        )
        assert not ((write != 17) & available).any()
        return self.current
