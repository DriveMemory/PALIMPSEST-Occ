"""Frozen DOME adapter. Use trusted external checkouts and weights only."""

import ast
import importlib
import sys
from functools import lru_cache

import numpy as np
import torch
from mmengine import Config
from mmengine.registry import MODELS
from pyquaternion import Quaternion
from scipy.spatial.transform import Rotation

from ..core.sampler import sample_update


@lru_cache(maxsize=1)
def metadata_function(checkout):
    """Load only the upstream pose utility, without dataset registry side effects."""
    path = checkout / "dataset" / "dataset.py"
    tree = ast.parse(path.read_text(encoding="utf8"))
    (fn,) = [
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "get_meta_data"
    ]
    namespace = dict(np=np, Quaternion=Quaternion, Rotation=Rotation)
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[fn.name]


def register(checkout):
    sys.path.insert(0, str(checkout))
    # DOME and COME both own "model" and "diffusion". Run separately.
    from pathlib import Path

    for key in ("model", "diffusion"):
        module = importlib.import_module(key)
        if not Path(module.__file__).resolve().is_relative_to(checkout.resolve()):
            raise ImportError(f"{key} is already loaded from a different checkout")
    return module.create_diffusion


def pose(info):
    t = np.eye(4)
    t[:3, :3] = Quaternion(info["ego2global_rotation"]).rotation_matrix
    t[:3, 3] = info["ego2global_translation"]
    return t


def generate(diff, net, h, meta):
    B, _, C, H, W = h.shape
    dummy = torch.zeros((B, 10, C, H, W), device=h.device, dtype=h.dtype)
    dummy[:, :4] = h
    return diff.p_sample_loop(
        net,
        dummy.shape,
        clip_denoised=False,
        model_kwargs={"metas": meta},
        device="cuda",
        initial_cond_indices=[0, 1, 2, 3],
        initial_cond_frames=dummy,
    )


class Dome:
    def __init__(self, checkout, weights):
        create_diffusion = register(checkout)
        cfg = Config.fromfile(str(checkout / "config/train_dome.py"))
        cfg.model.world_model.attention_mode = "math"
        self.world = MODELS.build(cfg.model.world_model).cuda().eval()
        self.vae = MODELS.build(cfg.model.vae).cuda().eval()
        for model, path, key in (
            (self.world, weights / "dome_latest.pth", "ema"),
            (self.vae, weights / "occvae_latest.pth", "state_dict"),
        ):
            model.load_state_dict(
                torch.load(path, map_location="cpu", weights_only=False)[key],
                strict=True,
            )
        self.diff = create_diffusion(
            timestep_respacing="10",
            beta_start=cfg.schedule.beta_start,
            beta_end=cfg.schedule.beta_end,
            replace_cond_frames=True,
            cond_frames_choices=cfg.cond_frames_choices,
            predict_xstart=cfg.schedule.get("predict_xstart", False),
        )
        self.scale = cfg.model.vae.scaling_factor
        assert self.diff.num_timesteps == 10

    def generate(self, history, meta):
        return generate(self.diff, self.world, history, meta)

    def sample_revision(self, history, meta, available, anchor, strength, **noise):
        return sample_update(
            self.diff,
            self.world,
            history,
            anchor,
            strength[None],
            {"metas": meta},
            **noise,
        )[0]
