"""Inference-only API bridge: original official FlashOCC ASTs and BEVPoolv2 kernel.
No official source file is edited. Registry/training-only import side effects omitted.
All used forward/preprocessing bodies are compiled unchanged from pinned sources.
"""

import ast
import hashlib
import types
import warnings

import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.checkpoint as cp
from mmcv.cnn import ConvModule, build_conv_layer, build_norm_layer, build_plugin_layer
from mmengine.model import BaseModule, Sequential
from PIL import Image
from pyquaternion import Quaternion
from torch import nn
from torch.nn.modules.batchnorm import _BatchNorm

from ..protocol.data import camera_path

AST_AUDIT = []


def original_nodes(path, names, ns):
    raw = path.read_bytes()
    try:
        text = raw.decode("utf8")
    except UnicodeDecodeError:
        text = raw.decode("gb18030")
    tree = ast.parse(text)
    nodes = [
        x
        for x in tree.body
        if isinstance(x, (ast.ClassDef, ast.FunctionDef)) and x.name in names
    ]
    assert set(x.name for x in nodes) == set(names), (path, names)
    for x in nodes:
        before = ast.dump(x, include_attributes=False)
        # Registering a class is the only top-level decorator omitted.
        x.decorator_list = [
            d
            for d in x.decorator_list
            if not (
                isinstance(d, ast.Call)
                and isinstance(d.func, ast.Attribute)
                and d.func.attr == "register_module"
            )
        ]
        AST_AUDIT.append(
            {
                "source": path.name,
                "sha256": hashlib.sha256(raw).hexdigest(),
                "node": x.name,
                "official_AST_sha256": hashlib.sha256(before.encode()).hexdigest(),
                "only_change": "omit registry decorator; forward/preprocessing bodies unchanged",
            }
        )
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), ns)


def identity_precision(*args, **kwargs):
    def wrap(f):
        return f

    return wrap


class NoTrainingLoss(nn.Module):
    def forward(self, *args, **kwargs):
        raise RuntimeError("Inference-only: training loss forbidden")


class CenterPointBridge(nn.Module):
    def __init__(self, img_backbone, img_neck, pts_bbox_head=None, **kwargs):
        super().__init__()
        self.img_backbone = build(img_backbone)
        self.img_neck = build(img_neck)
        assert pts_bbox_head is None
        self.pts_bbox_head = None

    @property
    def with_img_neck(self):
        return self.img_neck is not None


NS = dict(
    torch=torch,
    nn=nn,
    np=np,
    F=F,
    BaseModule=BaseModule,
    Sequential=Sequential,
    ConvModule=ConvModule,
    build_conv_layer=build_conv_layer,
    build_norm_layer=build_norm_layer,
    build_plugin_layer=build_plugin_layer,
    cp=cp,
    checkpoint=cp,
    _BatchNorm=_BatchNorm,
    warnings=warnings,
    force_fp32=identity_precision,
    auto_fp16=identity_precision,
    Image=Image,
    Quaternion=Quaternion,
    build_loss=lambda cfg: NoTrainingLoss(),
    CenterPoint=CenterPointBridge,
)


def build(cfg):
    x = dict(cfg)
    name = x.pop("type")
    return NS[name](**x)


NS["builder"] = types.SimpleNamespace(build_neck=build, build_backbone=build)
NS["build_head"] = build


def make_model(checkout, mmdet, weights, build_dir):
    OFF = checkout
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    from torch.utils.cpp_extension import load

    directory = build_dir
    directory.mkdir(exist_ok=True)
    ext = load(
        name="flashocc_bev_pool_v2_ext",
        sources=[
            str(OFF / "projects/mmdet3d_plugin/ops/bev_pool_v2/src/bev_pool.cpp"),
            str(OFF / "projects/mmdet3d_plugin/ops/bev_pool_v2/src/bev_pool_cuda.cu"),
        ],
        extra_cuda_cflags=["-O3"],
        extra_cflags=["-O3"],
        build_directory=str(directory),
        verbose=True,
    )
    NS["bev_pool_v2_ext"] = ext
    original_nodes(
        OFF / "projects/mmdet3d_plugin/ops/bev_pool_v2/bev_pool.py",
        ["QuickCumsumCuda", "bev_pool_v2"],
        NS,
    )
    original_nodes(mmdet / "mmdet/models/utils/res_layer.py", ["ResLayer"], NS)
    original_nodes(
        mmdet / "mmdet/models/backbones/resnet.py",
        ["BasicBlock", "Bottleneck", "ResNet"],
        NS,
    )
    original_nodes(
        OFF / "projects/mmdet3d_plugin/models/backbones/resnet.py", ["CustomResNet"], NS
    )
    original_nodes(
        OFF / "projects/mmdet3d_plugin/models/necks/fpn.py", ["CustomFPN"], NS
    )
    original_nodes(
        OFF / "projects/mmdet3d_plugin/models/necks/lss_fpn.py", ["FPN_LSS"], NS
    )
    original_nodes(
        OFF / "projects/mmdet3d_plugin/models/necks/view_transformer.py",
        ["LSSViewTransformer"],
        NS,
    )
    original_nodes(
        OFF / "projects/mmdet3d_plugin/models/dense_heads/bev_occ_head.py",
        ["BEVOCCHead2D"],
        NS,
    )
    original_nodes(
        OFF / "projects/mmdet3d_plugin/models/detectors/bevdet.py", ["BEVDet"], NS
    )
    original_nodes(
        OFF / "projects/mmdet3d_plugin/models/detectors/bevdet_occ.py",
        ["BEVDetOCC"],
        NS,
    )
    original_nodes(
        OFF / "projects/mmdet3d_plugin/datasets/pipelines/loading.py",
        ["mmlabNormalize", "PrepareImageInputs"],
        NS,
    )
    cfg = {}
    exec((OFF / "projects/configs/flashocc/flashocc-r50.py").read_text(), cfg)
    model = build(cfg["model"])
    ckpt = torch.load(
        weights / "flashocc-r50-256x704.pth", map_location="cpu", weights_only=False
    )
    state = ckpt.get("state_dict", ckpt)
    assert not any(k.startswith("module.") for k in state)
    matched = model.load_state_dict(state, strict=True)
    model.eval()
    model.cuda()
    # Public predictor inference is frozen; PALIMPSEST native flags stay separate.
    model.requires_grad_(False)
    loader = NS["PrepareImageInputs"](
        cfg["data_config"], is_train=False, sequential=False
    )
    return (
        model,
        loader,
        {
            "strict_load": str(matched),
            "parameters": sum(x.numel() for x in model.parameters()),
            "checkpoint_meta": {
                k: str(v)[:500] for k, v in ckpt.get("meta", {}).items()
            },
            "AST_nodes": AST_AUDIT,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "precision": "FP32; no autocast/TF32",
            "CUDA_kernel": "unchanged official BEVPoolv2",
        },
    )


@torch.inference_mode()
def predict(model, loader, info):
    # Image paths and six camera calibrations only. No GT/masks available here.
    clean = {"cams": info["cams"]}
    inputs = loader.get_inputs({"curr": clean})
    inputs = [x.unsqueeze(0).cuda() for x in inputs] + [
        torch.eye(3, device="cuda")[None]
    ]
    out = model.simple_test(None, [{}], img=inputs)
    assert len(out) == 1 and out[0].shape == (200, 200, 16) and out[0].dtype == np.uint8
    assert out[0].min() >= 0 and out[0].max() < 18
    return out[0]


def source_grids(frames, data, model, loader):
    """Resolve paths in a copy of the calibration records."""
    outputs = []
    for frame in frames:
        cams = {}
        for name, raw in frame["cams"].items():
            path = camera_path(data, name, raw["data_path"])
            cams[name] = dict(raw, data_path=str(path))
        outputs.append(predict(model, loader, {"cams": cams}))
    return np.stack(outputs)
