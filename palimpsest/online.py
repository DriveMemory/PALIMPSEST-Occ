"""Single-scene evaluation. Only offline scoring and isolated edit forks use hidden GT."""

from collections import defaultdict
from time import perf_counter

import numpy as np
import torch

from .adapters.regions import region
from .adapters.state import State, bootstrap_metadata, visibility, warp_metadata
from .core import pose_causal, sampler
from .core.motion import DYNAMIC, SHAPE, Tracker
from .core.selection import erasure, insert, route
from .core.writeback import (
    advance_age,
    advance_memory,
    decay,
    decode_causal,
    encode,
    encode_current,
    hold_nearest,
    restore,
)
from .diagnostic import branches
from .protocol import metrics
from .protocol.masks import noisy_observation
from .protocol.splits import seed_for

HOLD = {"NG_hold", "NG_hold_cv", "HoldCV_clear"}
PRE = {"PAL_pre_free", "PAL_pre_pinned"}
DIRECT = {"C1", "C1_post", "HYB2_anchor_bypass"}


def seed_rng(value):
    torch.manual_seed(value)
    torch.cuda.manual_seed_all(value)


def tensor(a):
    return torch.from_numpy(np.ascontiguousarray(a)).cuda()


def grid(t):
    return t.cpu().numpy()


class Update:
    """Algorithm 1. A new instance owns the memory of one scene and seed."""

    def __init__(self, model, method, policy, initial, availability, poses, camera):
        self.model = model
        self.method = method
        self.policy = policy
        self.no_revision = method in HOLD or method.startswith("LogOdds")
        self.use_motion = method not in {
            "C1",
            "C3",
            "NG_hold",
            "LogOdds_age",
            "LogOdds_age_raw",
        }
        self.tracker = Tracker("M1_post")
        self.previous = {}
        self.routing = np.zeros((18, 18), dtype=np.int64)
        self.alignments = []
        self.diagnostics = []
        self.age = np.zeros(SHAPE, dtype=np.int64)
        self.raw = method == "PAL_raw" or method.startswith("LogOdds_age_raw")
        self.memory = initial[-1].copy() if self.raw else None
        self.state = State.bootstrap(
            encode(model.vae, tensor(initial)[None], model.scale)[0]
        )
        if camera:
            bootstrap_metadata(self.state, availability, poses)
            if self.raw:
                self.memory = initial[0].copy()
                self.age = np.where(availability[0], 0, 255)
                for t in range(1, 4):
                    self.memory, self.age = advance_memory(
                        self.memory,
                        self.age,
                        initial[t],
                        availability[t],
                        poses[t - 1],
                        poses[t],
                    )
        if self.use_motion:
            for t in range(4):
                self.track(initial[t], availability[t], poses[t])

    def track(self, obs, a, pose):
        u = self.tracker.advance(obs, a, pose)
        if self.method == "HYB2_erase":
            self.previous, self.erase = erasure(self.tracker, u, a, pose, self.previous)
        return u["hard"].astype(np.int64), u["pin"]

    def hold(self, obs, a, p0, p1, history):
        if self.raw:
            self.memory, self.age = advance_memory(
                self.memory, self.age, obs, a, p0, p1
            )
            held = self.memory
        else:
            held = hold_nearest(grid(history[0, -1]), p0, p1)
            if self.method.startswith("LogOdds"):
                self.age = advance_age(self.age, a, p0, p1)
        if self.method.startswith("LogOdds"):
            # Frozen calibration optima in frames. Decay never refreshes memory.
            held = decay(held, self.age, 2 if self.use_motion else np.inf, np.inf)
        return held

    def step(
        self, obs, a, p0, p1, prior, prior_pose, meta, revision_seed, diagnostic=None
    ):
        """Update current state, without access to the forecast scorer."""
        m = self.model
        method = self.method
        history = self.state.latents[None]
        av = tensor(a)
        vis = visibility(av)
        held = None
        if self.no_revision or method not in {"C1", "C3", "M1_post", "C1_post"}:
            previous = decode_causal(m.vae, history, m.scale)
            held = self.hold(obs, a, p0, p1, previous)
        if self.use_motion:
            hard, pin = self.track(obs, a, p1)
        if self.no_revision:
            # Hold paths do not read the forecast. Use the last three *past* frames.
            pre = (
                insert(held, hard, a, clear=method == "HoldCV_clear")
                if self.use_motion
                else held
            )
            context = previous[:, -3:]
        else:
            assert prior.shape[1] == 10
            past = decode_causal(
                m.vae, torch.cat((history[:, -3:], prior[:, 4:5].clone()), 1), m.scale
            )
            if self.policy == "C":
                composed, valid = pose_causal.causal_aligned_anchor(
                    grid(past[0, -1]), prior_pose, p1, obs, a
                )
                self.alignments.append(
                    dict(
                        coverage=float(valid.mean()),
                        error=pose_causal.pose_err(prior_pose, p1),
                    )
                )
            else:
                composed = restore(obs, a, grid(past[0, -1]))
            strength = (0.0 if method in DIRECT else 0.3) * (1 - vis)
            if method in PRE:
                composed, strength = sampler.placement(
                    tensor(composed),
                    tensor(hard),
                    tensor(pin),
                    strength,
                    method,
                    where=torch.where,
                )
            else:
                composed = tensor(composed)
            anchor = encode_current(m.vae, past[:, :3], composed, m.scale)
            if diagnostic is not None:
                # Offline oracle edit. Neither the state nor the following RNG stream is replaced.
                gt, changed, event = diagnostic
                rows = branches(
                    self.state,
                    tensor(obs),
                    av,
                    tensor(gt),
                    tensor(changed),
                    meta,
                    m.vae,
                    m.world,
                    m.diff,
                    m.scale,
                    prior,
                    revision_seed,
                    past,
                    anchor,
                    vis,
                    self.policy,
                )
                self.diagnostics.append(dict(event=event, branches=rows))
            seed_rng(revision_seed)
            revised = sampler.revise(
                anchor,
                strength,
                lambda z, s: m.sample_revision(history, meta, av, z, s),
            )
            assert torch.equal(
                revised[:, :, strength == 0], anchor[:, :, strength == 0]
            )
            decoded = decode_causal(
                m.vae, torch.cat((history[:, -3:], revised[:, None]), 1), m.scale
            )
            context = decoded[:, :3]
            pre = grid(decoded[0, -1])
            if held is not None:
                codes = pre[~a] * 18 + held[~a]
                self.routing += np.bincount(codes, minlength=324).reshape(18, 18)
                pre, _ = route(held, pre, a, method)
            if self.use_motion and method not in PRE:
                pre = insert(pre, hard, a)
                if method == "HYB2_erase":
                    pre = np.where(self.erase & np.isin(pre, DYNAMIC), 17, pre)
        # Eqs. (1),(9). Do not feed the restored output back into raw memory.
        patched = restore(obs, a, pre)
        written = encode_current(m.vae, context, tensor(patched), m.scale)
        for key, fill in (
            ("age", self.state.max_age),
            ("vis", 0),
            ("last_obs_frame", -1),
        ):
            field, _ = warp_metadata(getattr(self.state, key), p0, p1, fill)
            setattr(self.state, key, field)
        self.state.writeback(written[0], vis)
        return pre


def score_future(
    counts, frames, t, forecast, poses, cam, unavailable, changed, labels, policy
):
    """Use true future poses only outside the online call under policy C."""
    hidden = unavailable & cam[t]
    for j, delta in enumerate((2, 4, 6), 1):
        dst = poses[t + delta]
        valid = cam[t + delta]
        masks = {"global": valid}
        for name, mask in (("current_hidden", hidden), ("current_changed50", changed)):
            masks[name] = metrics.transport(mask, poses[t], dst, valid)
        pred = frames[3 + delta]
        views = [("unaligned", pred, valid)]
        if policy == "C":
            aligned, ok = pose_causal.warp(pred, forecast[3 + delta], dst)
            views.extend(
                [("compensated", aligned, valid), ("intersection", aligned, ok)]
            )
        for kind, x, support in views:
            for name, mask in masks.items():
                counts[kind, name, j] += metrics.confusion(
                    labels[t + delta], x, mask & support
                )


@torch.inference_mode()
def evaluate(
    model,
    metadata,
    scene,
    seed,
    method,
    policy,
    labels,
    cam,
    poses,
    source,
    available,
    original,
    events,
    packed,
    *,
    noise=None,
    camera=False,
    washout=False,
    check_prefix=False,
):
    """Pool eligible frame counts before taking any ratio."""

    def observe(t):
        a = available[t]
        if noise:
            return noisy_observation(source[t], a, scene, seed, t, noise)[:2]
        return np.where(a, source[t], 17).astype(np.int64), a

    def condition(start, t):
        window = (
            pose_causal.check_prefix(poses, start, t)
            if check_prefix
            else pose_causal.window(poses, start, t, policy)
        )
        return window, [metadata(window)]

    initial, seen = zip(*(observe(t) for t in range(4)))
    stream = Update(
        model, method, policy, np.stack(initial), np.stack(seen), poses[:4], camera
    )
    forecast, fm = condition(0, 3)
    seed_rng(seed_for(seed, scene, 3, "bootstrap"))
    prior = model.generate(stream.state.latents[None], fm)
    mid = {
        e["start"] + e["duration"] // 2: e
        for e in events
        if e["peak_changed_voxels"] >= 50
    }
    stages = ("pre_patch", "redecoded")
    counts = {st: np.zeros((2, 18, 18), np.int64) for st in stages}
    future = defaultdict(lambda: np.zeros((18, 18), np.int64))
    timing = []
    errors = []

    def pose_errors(t):
        if policy == "C":
            for d in (1, 2, 4, 6):
                errors.append(
                    [t, d, *pose_causal.pose_err(forecast[3 + d], poses[t + d])]
                )

    pose_errors(3)
    for t in range(4, len(labels) - 7):
        obs, a = observe(t)
        masks = region(packed, t)
        diagnostic = (
            (labels[t].astype(np.int64), masks[1], mid[t])
            if washout and t in mid
            else None
        )
        update, um = condition(t - 4, t)
        if policy == "O":
            assert np.allclose(
                um[0]["rel_poses"][:10], fm[0]["rel_poses"][:10], atol=1e-7, rtol=0
            )
        else:
            assert np.array_equal(update[:4], forecast[:4])
        target = forecast[4]
        forecast, fm = condition(t - 3, t)
        assert np.array_equal(update[1:], forecast[:-1])
        torch.cuda.synchronize()
        start = perf_counter()
        pre = stream.step(
            obs,
            a,
            poses[t - 1],
            poses[t],
            prior,
            target,
            um,
            seed_for(seed, scene, t, "revision"),
            diagnostic,
        )
        torch.cuda.synchronize()
        before = perf_counter()
        seed_rng(seed_for(seed, scene, t, "forecast"))
        prior = model.generate(stream.state.latents[None], fm)
        torch.cuda.synchronize()
        end = perf_counter()
        timing.append(dict(frame=t, total_s=end - start, prediction_s=end - before))
        pose_errors(t)
        rd = grid(
            decode_causal(model.vae, stream.state.latents[None], model.scale)[0, -1]
        )
        for st, out in zip(stages, (pre, rd)):
            for i, mask in enumerate(masks):
                counts[st][i] += metrics.confusion(labels[t], out, mask)
        decoded = model.vae.forward_decoder(
            (prior / model.scale).permute(0, 2, 1, 3, 4),
            shapes=[[200, 200], [100, 100], [50, 50]],
            input_shape=[1, 10, 200, 200, 16],
        ).argmax(-1)[0]
        score_future(
            future,
            grid(decoded),
            t,
            forecast,
            poses,
            cam,
            ~original[t],
            masks[1],
            labels,
            policy,
        )
    scores = {st: metrics.current(*counts[st]) for st in stages}
    forecasts = {}
    for (kind, name, j), c in future.items():
        sc = metrics.score(c)
        for key, val in (
            ("iou", sc["iou"]),
            ("dynamic", metrics.score(c, DYNAMIC)["miou"]),
            ("17class", sc["miou"]),
        ):
            if key != "17class" or name == "global":
                forecasts[f"{kind}_{name}_{key}_{j}"] = val
    return dict(
        scene=scene,
        seed=seed,
        configuration=method,
        policy=policy,
        current=scores,
        forecasts=forecasts,
        timings=timing,
        pose_errors=errors,
        alignment=stream.alignments,
        candidate_by_held=stream.routing.tolist(),
        diagnostic=stream.diagnostics,
    )
