"""Torch state used only by online evaluation."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F


def warp_metadata(source, previous_to_world, current_to_world, fill):
    if tuple(source.shape) != (25, 25):
        raise ValueError("expected 25x25")
    device = source.device
    d = torch.float32
    T = torch.linalg.inv(
        torch.as_tensor(previous_to_world, device=device, dtype=d)
    ) @ torch.as_tensor(current_to_world, device=device, dtype=d)
    v = -40 + (torch.arange(25, device=device, dtype=d) + 0.5) * 3.2
    y, x = torch.meshgrid(v, v, indexing="ij")
    p = torch.stack((x, y, torch.zeros_like(x), torch.ones_like(x)), dim=-1) @ T.T
    grid = torch.stack(((p[..., 0] + 40) / 40 - 1, (p[..., 1] + 40) / 40 - 1), dim=-1)[
        None
    ]
    src = source.T[None, None].float()
    valid = F.grid_sample(
        torch.ones_like(src), grid, mode="nearest", align_corners=False
    )[0, 0].bool()
    out = F.grid_sample(src, grid, mode="nearest", align_corners=False)[0, 0]
    return torch.where(valid, out, torch.full_like(out, fill)).T.to(
        source.dtype
    ), valid.T


@dataclass
class State:
    latents: torch.Tensor  # [4,C,25,25], revised outputs only after bootstrap
    age: torch.Tensor  # [25,25]
    vis: torch.Tensor  # [25,25]
    last_obs_frame: torch.Tensor  # [25,25], -1 means never
    frame: int
    max_age: int = 255

    @classmethod
    def bootstrap(cls, latents, frame=3, max_age=255):
        if (
            latents.ndim != 4
            or latents.shape[0] != 4
            or tuple(latents.shape[-2:]) != (25, 25)
        ):
            raise ValueError("expected four latents [4,C,25,25]")
        device = latents.device
        return cls(
            latents.clone(),
            torch.zeros((25, 25), dtype=torch.int64, device=device),
            torch.ones((25, 25), device=device),
            torch.full((25, 25), frame, dtype=torch.int64, device=device),
            frame,
            max_age,
        )

    def writeback(self, revised, vis, visible_threshold=1.0):
        if revised.shape != self.latents.shape[1:] or vis.shape != self.age.shape:
            raise ValueError("invalid state writeback shape")
        if not torch.isfinite(vis).all() or ((vis < 0) | (vis > 1)).any():
            raise ValueError("vis must lie in [0,1]")
        frame = self.frame + 1
        seen = vis >= visible_threshold
        self.latents = torch.cat((self.latents[1:], revised.unsqueeze(0)), dim=0)
        self.age = torch.where(
            seen,
            torch.zeros_like(self.age),
            torch.clamp(self.age + 1, max=self.max_age),
        )
        self.last_obs_frame = torch.where(
            seen, torch.full_like(self.last_obs_frame, frame), self.last_obs_frame
        )
        self.vis = vis.clone()
        self.frame = frame


def compose(obs, available, prior):
    if obs.shape != prior.shape or available.shape != obs.shape:
        raise ValueError("shapes must agree")
    if obs.shape[-3:] != (200, 200, 16):
        raise ValueError("expected grid 200x200x16")
    mask = available.bool()
    result = torch.where(mask, obs, prior)
    vis = (
        mask.float().reshape(*mask.shape[:-3], 25, 8, 25, 8, 16).mean(dim=(-4, -2, -1))
    )
    return result, vis


def visibility(a):
    return a.float().reshape(25, 8, 25, 8, 16).mean((1, 3, 4))


def bootstrap_metadata(state, av, frames):
    # Keep original State threshold=1.0 and metadata ego-nearest warp. Unknown is never seen.
    state.age.fill_(state.max_age)
    state.last_obs_frame.fill_(-1)
    state.vis.zero_()
    for t in range(4):
        if t:
            for key, fill in [
                ("age", state.max_age),
                ("vis", 0),
                ("last_obs_frame", -1),
            ]:
                v, _ = warp_metadata(
                    getattr(state, key), frames[t - 1], frames[t], fill
                )
                setattr(state, key, v)
        vis = visibility(torch.from_numpy(av[t]).to(state.latents.device))
        seen = vis >= 1.0
        state.age = torch.where(
            seen,
            torch.zeros_like(state.age),
            torch.clamp(state.age + 1, max=state.max_age),
        )
        state.last_obs_frame = torch.where(
            seen, torch.full_like(state.last_obs_frame, t), state.last_obs_frame
        )
        state.vis = vis
    state.frame = 3
