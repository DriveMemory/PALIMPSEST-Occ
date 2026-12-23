"""Eq. (2), offline evaluation only. Preserve float32 nearest sampling."""

import numpy as np
import torch
import torch.nn.functional as F

from ..core.motion import DYNAMIC


def warp_fields(ref, change, ttl, change_event, recovery_event, p0, p1):
    device = ref.device
    d = torch.float32
    T = torch.linalg.inv(torch.as_tensor(p0, device=device, dtype=d)) @ torch.as_tensor(
        p1, device=device, dtype=d
    )
    x = -40 + (torch.arange(200, device=device, dtype=d) + 0.5) * 0.4
    y = x
    z = -1 + (torch.arange(16, device=device, dtype=d) + 0.5) * 0.4
    zz, yy, xx = torch.meshgrid(z, y, x, indexing="ij")
    q = torch.stack((xx, yy, zz, torch.ones_like(xx)), -1) @ T.T
    g = torch.stack(
        (
            (q[..., 0] + 40) / 40 - 1,
            (q[..., 1] + 40) / 40 - 1,
            (q[..., 2] + 1) / 3.2 - 1,
        ),
        -1,
    )
    valid = ((g >= -1) & (g < 1)).all(-1)
    src = (
        torch.stack((ref, change, ttl, change_event, recovery_event))
        .permute(0, 3, 2, 1)[None]
        .float()
    )
    v = (
        F.grid_sample(
            src, g[None], mode="nearest", padding_mode="zeros", align_corners=False
        )[0]
        .permute(0, 3, 2, 1)
        .long()
    )
    valid = valid.permute(2, 1, 0)
    v[0][~valid] = 255
    return v[0], v[1].bool(), v[2], v[3], v[4], valid


@torch.inference_mode()
def process(labels, validity, poses, available, events):
    T = len(labels)
    packed = np.zeros((4, T, 80000), dtype=np.uint8)
    event_packed = np.zeros((len(events), T, 80000), dtype=np.uint8)
    prev_ref = None
    prev_change = None
    ttl = None
    prev_eid = None
    recovery_eid = None
    previous = None
    event_stats = {
        e["id"]: {"sum_voxel_frames": 0, "peak_frame_voxels": 0} for e in events
    }
    for t in range(T):
        gt = torch.as_tensor(labels[t].astype(np.int64), device="cuda")
        camera = torch.as_tensor(validity[t].astype(bool), device="cuda")
        av = torch.as_tensor(available[t], device="cuda")[:, :, None].expand_as(gt)
        current_pose = poses[t].astype(np.float32)
        if prev_ref is None:
            ref = torch.full_like(gt, 255)
            pc = torch.zeros_like(gt, dtype=torch.bool)
            ttl = torch.zeros_like(gt)
            prev_eid = torch.zeros_like(gt)
            recovery_eid = torch.zeros_like(gt)
        else:
            ref, pc, ttl, prev_eid, recovery_eid, _ = warp_fields(
                prev_ref,
                prev_change,
                ttl,
                prev_eid,
                recovery_eid,
                previous,
                current_pose,
            )
        known = ref != 255
        hidden = ~av
        dynamic = torch.zeros_like(gt, dtype=torch.bool)
        for cls in DYNAMIC:
            dynamic |= (gt == int(cls)) | (ref == int(cls))
        change = hidden & known & (ref != gt) & dynamic
        keep = hidden & known & (ref == gt)
        visible = av
        ttl = torch.clamp(ttl - 1, min=0)
        ttl = torch.where(av & pc, torch.full_like(ttl, 8), ttl)
        ttl = torch.where(hidden, torch.zeros_like(ttl), ttl)
        recovery_eid = torch.where(av & pc, prev_eid, recovery_eid)
        recovery_eid = torch.where(
            ttl > 0, recovery_eid, torch.zeros_like(recovery_eid)
        )
        recovery = av & (ttl > 0)
        maps = [keep & camera, change & camera, visible & camera, recovery & camera]
        bits = np.stack([np.packbits(m.cpu().numpy(), axis=None) for m in maps])
        packed[:, t] = bits
        for j, e in enumerate(events):
            event_packed[j, t] = np.packbits(
                (recovery & camera & (recovery_eid == int(e["id"]) + 1)).cpu().numpy(),
                axis=None,
            )
        if change.logical_and(camera).any():
            for e in events:
                if e["start"] <= t < e["start"] + e["duration"]:
                    n = int((change & camera).sum())
                    event_stats[e["id"]]["sum_voxel_frames"] += n
                    event_stats[e["id"]]["peak_frame_voxels"] = max(
                        event_stats[e["id"]]["peak_frame_voxels"], n
                    )
        prev_ref = torch.where(av, gt, ref)
        prev_change = hidden & (pc | change)
        prev_eid = torch.where(hidden, prev_eid, torch.zeros_like(prev_eid))
        for e in events:
            if e["start"] <= t < e["start"] + e["duration"]:
                prev_eid = torch.where(
                    change, torch.full_like(gt, int(e["id"]) + 1), prev_eid
                )
        previous = current_pose
    packed50 = packed.copy()
    for e in events:
        if event_stats[e["id"]]["peak_frame_voxels"] < 50:
            packed50[:2, e["start"] : e["start"] + e["duration"]] = 0
    qualified = [
        j
        for j, e in enumerate(events)
        if event_stats[e["id"]]["peak_frame_voxels"] >= 50
    ]
    packed50[3] = (
        np.bitwise_or.reduce(event_packed[qualified], axis=0) if qualified else 0
    )

    for e in events:
        e["peak_changed_voxels"] = event_stats[e["id"]]["peak_frame_voxels"]
    return packed50


def region(packed, frame):
    return (
        np.unpackbits(packed[:2, frame], axis=1).reshape(2, 200, 200, 16).astype(bool)
    )
