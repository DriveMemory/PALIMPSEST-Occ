"""COME ControlNet uses the complement of availability on the current slot."""

import numpy as np
import torch
from mmengine import Config
from mmengine.registry import MODELS
from pyquaternion import Quaternion

from ..core.writeback import decode_causal, encode
from .dome_adapter import register


class Models:
    def __init__(self, checkout, weights):
        from xformers.ops.fmha.dispatch import _set_use_fa3

        _set_use_fa3(False)
        create_diffusion = register(checkout)
        C = checkout
        torch.set_num_threads(2)
        cfg = Config.fromfile(
            str(C / "configs/train_dome_controlnet_mask_invisible_v2.py")
        )
        wc = Config.fromfile(str(C / cfg.world_model_config))
        sc = Config.fromfile(str(C / cfg.stage_one_config))
        a = weights
        items = [
            (
                "world",
                wc.model.world_model,
                a / "work_dir/dome_controlnet_3s/best_miou_world_model.pth",
                "state_dict",
            ),
            (
                "control",
                cfg.model.world_model,
                a / "work_dir/dome_controlnet_3s/best_miou_controlnet.pth",
                "ema",
            ),
            (
                "unet",
                sc.model,
                a / "work_dir/unet/unet_past2s_future3s.pth",
                "state_dict",
            ),
            ("vae", cfg.model.vae, a / "occvae_latest.pth", "state_dict"),
        ]
        self.loads = []
        for name, conf, p, key in items:
            m = MODELS.build(conf)
            ck = torch.load(p, map_location="cpu", weights_only=False)
            m.load_state_dict(ck[key], strict=True)
            del ck
            # Online inference is eval only; requires_grad flags never switched back on.
            m.cuda().eval().requires_grad_(False)
            setattr(self, name, m)
            self.loads.append(
                {"name": name, "checkpoint": str(p.name), "key": key, "strict": True}
            )
        self.diff = create_diffusion(
            timestep_respacing="10",
            beta_start=cfg.schedule.beta_start,
            beta_end=cfg.schedule.beta_end,
            replace_cond_frames=True,
            cond_frames_choices=cfg.cond_frames_choices,
            predict_xstart=False,
        )
        assert self.diff.num_timesteps == 10
        self.scale = cfg.model.vae.scaling_factor
        self.versions = {
            n: [p._version for p in getattr(self, n).parameters()]
            for n in ["world", "control", "unet", "vae"]
        }

    def check(self):
        for n, v in self.versions.items():
            m = getattr(self, n)
            assert (
                not m.training
                and v == [p._version for p in m.parameters()]
                and all(not p.requires_grad and p.grad is None for p in m.parameters())
            ), n

    @torch.inference_mode()
    def stage1(self, past, meta):
        poses = []
        for t, q in zip(meta[0]["e2g_t"][:10], meta[0]["e2g_r"][:10]):
            p = np.eye(4)
            p[:3, :3] = Quaternion(q).rotation_matrix
            p[:3, 3] = t
            poses.append(p)
        assert len(poses) == 10 and past.shape[1] == 4
        d = {
            "source_occs": past.permute(0, 1, 4, 3, 2).clone(),
            "source_metas": [{"ego2global": poses[:4]}],
            "target_metas": [{"ego2global": poses[4:]}],
            "metas": [{"scene_range": (-40, -40, -1, 40, 40, 5.4)}],
        }
        out = self.unet(d)
        return out["sem_preds"].permute(0, 1, 4, 3, 2).contiguous()

    @torch.inference_mode()
    def conditions(self, history, meta, current_available=None):
        past = decode_causal(self.vae, history, self.scale)
        pred = self.stage1(past, meta)
        condition = encode(self.vae, torch.cat((past, pred), 1), self.scale)
        # Only the current frame has a real availability mask. Future voxels have
        # no received observations. Never use future GT or its camera mask here.
        invisible = torch.ones_like(pred, dtype=torch.bool)
        if current_available is not None:
            invisible[:, 0] = ~current_available
        return {"condition": condition, "metas": meta, "invisible_mask": invisible}

    @torch.inference_mode()
    def step(self, img, t, kwargs):
        # Match official loop: ControlNet receives the respaced loop index, while
        # SpacedDiffusion remaps the world-model timestep.
        kw = dict(kwargs)
        kw.update(self.control(img, t, **kwargs))
        return self.diff.p_sample(
            self.world, img, t, clip_denoised=False, model_kwargs=kw
        )["sample"]

    @torch.inference_mode()
    def sample(self, history, kwargs, anchor=None, strength=None):
        bs, _, ch, h, w = history.shape
        img = torch.randn(
            (bs, 10, ch, h, w), device=history.device, dtype=history.dtype
        )
        img[:, :4] = history
        if anchor is not None:
            threshold = torch.ceil(strength * self.diff.num_timesteps - 1e-6).long()[
                :, None
            ]
            noise = torch.randn_like(anchor) if bool((threshold < 10).any()) else None
        for i in range(9, -1, -1):
            t = torch.full((bs,), i, device=history.device, dtype=torch.long)
            if anchor is not None:
                replace = (i + 1 >= threshold) & (threshold < 10)
                if bool(replace.any()):
                    img[:, 4] = torch.where(
                        replace, self.diff.q_sample(anchor, t, noise=noise), img[:, 4]
                    )
            img = self.step(img, t, kwargs)
            img[:, :4] = history
            if anchor is not None and i == 0:
                img[:, 4] = torch.where(threshold == 0, anchor, img[:, 4])
        assert torch.isfinite(img).all()
        return img

    @torch.inference_mode()
    def generate(self, history, meta):
        return self.sample(history, self.conditions(history, meta))

    def sample_revision(self, history, meta, available, anchor, strength):
        kwargs = self.conditions(history, meta, available)
        return self.sample(history, kwargs, anchor, strength[None])[:, 4]
