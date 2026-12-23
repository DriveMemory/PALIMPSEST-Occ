"""Controlled events use offline labels. Model inputs are masked separately."""

import hashlib
import random

import numpy as np
from scipy import ndimage as ndi

from ..core.motion import DYNAMIC
from .splits import seed_for

SEED = 2026


def rng_for(scene):
    return random.Random(
        int.from_bytes(hashlib.sha256(f"{SEED}/{scene}".encode()).digest()[:8], "big")
    )


def generate_one(scene, labels):
    rng = rng_for(scene)
    T = len(labels)
    valid_stop = T - 7
    available = valid_stop - 4 - 8
    base = [2, 4, 8]
    rng.shuffle(base)
    lengths = base + [2, 4]
    types = ["spatial", "target", "dropout", "target", "target"]
    pairs = list(zip(types, lengths))
    rng.shuffle(pairs)
    # Randomly distribute unused time around the five disjoint events.
    slack = available - sum(lengths)
    if slack < 0:
        raise ValueError(f"{scene} too short: {T}")
    bins = [0] * 6
    for _ in range(slack):
        bins[rng.randrange(6)] += 1
    starts = []
    pos = 4 + bins[0]
    for i, (typ, dur) in enumerate(pairs):
        starts.append(pos)
        pos += dur + bins[i + 1]
    mask = np.ones((T, 200, 200), dtype=bool)
    events = []
    for eid, ((typ, dur), start) in enumerate(zip(pairs, starts)):
        if typ == "dropout":
            area = np.ones((200, 200), dtype=bool)
            boxes = []
            target = None
        else:
            area = np.zeros((200, 200), dtype=bool)
            boxes = []
            target = None
            if typ == "target":
                # Search event frames first, then nearest other frames in this scene.
                # This is offline mask construction; target labels are never supplied to the model.
                candidates = list(range(start, start + dur)) + sorted(
                    (j for j in range(T) if not start <= j < start + dur),
                    key=lambda j: abs(j - start),
                )
                for target_frame in candidates:
                    sem = labels[target_frame]
                    coords = np.argwhere(np.isin(sem, DYNAMIC).any(axis=2))
                    if len(coords):
                        target = coords[rng.randrange(len(coords))].tolist()
                        break
            for attempt in range(100):
                w = rng.randint(20, 50)
                h = rng.randint(20, 50)
                if attempt == 0 and target is not None:
                    x = max(0, min(200 - w, target[0] - w // 2))
                    y = max(0, min(200 - h, target[1] - h // 2))
                else:
                    x = rng.randrange(201 - w)
                    y = rng.randrange(201 - h)
                area[x : x + w, y : y + h] = True
                boxes.append([x, y, w, h])
                if area.mean() >= 0.10:
                    break
            assert 0.10 <= area.mean() <= 0.30 and all(
                20 <= b[2] <= 50 and 20 <= b[3] <= 50 for b in boxes
            )
        mask[start : start + dur, :, :][:, area] = False
        events.append(
            dict(
                id=eid,
                type=typ,
                start=start,
                duration=dur,
                area=float(area.mean()),
                boxes=boxes,
                target_xy=target,
                target_found=(target is not None) if typ == "target" else None,
                target_frame=(target_frame if target is not None else None)
                if typ == "target"
                else None,
            )
        )
    return mask, events


def availability(av, cam):
    assert av.ndim == 3 and cam.ndim == 4 and cam.shape[:3] == av.shape
    return np.broadcast_to(av[:, :, :, None], cam.shape) & cam.astype(bool)


def noisy_observation(gt, a, scene, seed, t, level):
    assert level in ["light", "heavy"]
    miss, fp = {"light": (0.05, 0.02), "heavy": (0.15, 0.05)}[level]
    rng = np.random.default_rng(seed_for(seed, scene, t, "T18_noise_" + level))
    a = a.copy()
    obs = np.where(a, gt, 17).astype(np.int64)
    occ = a & (gt != 17)
    drop = occ & (rng.random(gt.shape) < miss)
    a[drop] = False
    obs[drop] = 17
    # False positives are originally visible free cells in the 26-neighbour one-voxel shell.
    surface = a & (gt == 17) & ndi.maximum_filter(occ, size=3, mode="constant", cval=0)
    add = surface & (rng.random(gt.shape) < fp)
    if add.any():
        nearest = ndi.distance_transform_edt(
            ~occ, return_distances=False, return_indices=True
        )
        obs[add] = gt[tuple(n[add] for n in nearest)]
    assert np.all(obs[~a] == 17) and np.all(obs[add] != 17)

    def h(x):
        return (
            __import__("hashlib").sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
        )

    return (
        obs,
        a,
        {
            "frame": t,
            "level": level,
            "missed_occupied": int(drop.sum()),
            "visible_occupied_before": int(occ.sum()),
            "false_positive_candidates": int(surface.sum()),
            "false_positives": int(add.sum()),
            "obs_sha256": h(obs),
            "available_sha256": h(a),
            "seed": int(seed_for(seed, scene, t, "T18_noise_" + level)),
        },
    )
