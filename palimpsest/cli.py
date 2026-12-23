"""Resolve a frozen evaluation design before importing any model dependencies."""

import argparse
import json
import pickle
from os import getenv
from pathlib import Path

import numpy as np
import yaml

from .protocol.data import load_labels
from .protocol.masks import availability, generate_one
from .protocol.splits import SCENES, SEEDS

ROOT = Path(__file__).resolve().parents[1]
BYPASS = "HYB2_anchor_bypass"
MAIN = ["C1", "C3", "NG_hold", "NG_hold_cv", "C1_post", "M1_post", "HYB2"]
STUDIES = {
    "main_eval": MAIN,
    "anchor_bypass": [BYPASS, "HYB2", "C1_post", "M1_post", "NG_hold_cv"],
    "placement_ablation": ["PAL_pre_free", "PAL_pre_pinned", "PAL_post"],
    "washout_diagnostic": ["C3"],
    "causal_pose": ["HYB2", "M1_post", BYPASS, "C3"],
    "come": MAIN,
    "camera": ["C3", "M1_post", "NG_hold_cv", "HoldCV_clear", "HYB2", "PAL_raw"],
    "noise": ["C3", "M1_post", "NG_hold_cv", "HoldCV_clear", "HYB2"],
    "age": ["LogOdds_age", "LogOdds_age_cv", "LogOdds_age_raw", "LogOdds_age_raw_cv"],
    "memory": ["HYB2", "PAL_raw", "M1_post", "NG_hold_cv"],
    "selection": ["HYB2", "PAL_no_add", "PAL_rule_clear", "HoldCV_clear", "HYB2_erase"],
    "s1": ["HYB2", "PAL_raw", "M1_post", "NG_hold_cv", "C3"],
}


def arguments(experiment):
    parser = argparse.ArgumentParser(description=experiment.replace("_", " "))
    if experiment == "robustness":
        parser.add_argument(
            "--study",
            choices=["come", "camera", "noise", "age", "memory", "selection", "s1"],
            required=True,
        )
    if experiment == "main_eval":
        parser.add_argument("--split", choices=["development", "confirmation"])
    if experiment == "causal_pose":
        parser.add_argument(
            "--check-prefix",
            action="store_true",
            help="Also test both poisoned suffixes at every cutoff",
        )
    parser.add_argument("--config", type=Path)
    parser.add_argument("--scene", help="One member of the frozen split")
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--method", help="Select one CSV identifier from --plan")
    parser.add_argument(
        "--plan",
        action="store_true",
        help="Print design only, without data or model imports",
    )
    parser.add_argument(
        "--frame-key", help="Optional temporal record field naming the label directory"
    )
    for key in ("data", "weights", "dome", "come", "flashocc", "mmdet", "output"):
        parser.add_argument(
            "--" + key,
            type=Path,
            default=getenv("PAL_" + key.upper()),
            help="Path or PAL_" + key.upper(),
        )
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=getenv("PAL_INDEX_DIR"),
        help="Temporal index location (defaults to data root)",
    )
    args = parser.parse_args()
    study = getattr(args, "study", experiment)
    default = {
        "come": "come_transfer",
        "camera": "flashocc_camera",
        "causal_pose": "causal_pose_policy_c",
    }.get(study, "default_dome")
    cfg = args.config or ROOT / "configs" / (default + ".yaml")
    design = yaml.safe_load(cfg.read_text(encoding="utf8"))
    policy = "C" if study == "causal_pose" else "O"
    backend = "come" if study == "come" else "dome"
    camera = study == "camera"
    if (design["policy"], design["backend"], design["observation"]) != (
        policy,
        backend,
        "camera" if camera else "controlled",
    ):
        parser.error(f"incompatible design, see {default}.yaml")
    split = "s1" if study == "s1" else getattr(args, "split", None) or design["split"]
    if split not in (
        ["development", "confirmation"]
        if study == "main_eval"
        else ["s1" if study == "s1" else "development"]
    ):
        parser.error("study not defined on this split")
    methods = STUDIES[study].copy()
    if study == "main_eval":
        methods += ["PAL_raw", BYPASS] if split == "development" else ["HYB2_erase"]
    if args.method and args.method not in methods:
        parser.error("methods: " + ", ".join(methods))
    if args.scene and args.scene not in SCENES[split]:
        parser.error("unknown scene for this split")
    seeds = [args.seed] if args.seed is not None else design["seeds"]
    if not seeds or len(set(seeds)) != len(seeds) or not set(seeds) <= set(SEEDS):
        parser.error("invalid seeds")
    groups = (
        ["gt", "pred"]
        if camera
        else ["light", "heavy"]
        if study == "noise"
        else ["clean"]
    )
    plan = dict(
        study=study,
        backend=backend,
        policy=policy,
        split=split,
        seeds=seeds,
        scenes=[args.scene] if args.scene else SCENES[split],
        groups=groups,
        methods=[args.method] if args.method else methods,
    )
    if not args.plan:
        paths = (
            ["data", "weights", "dome", "output"]
            + (["come"] if backend == "come" else [])
            + (["flashocc", "mmdet"] if camera else [])
        )
        for key in paths:
            value = getattr(args, key)
            if not value or (key != "output" and not value.is_dir()):
                parser.error("provide --" + key)
            setattr(args, key, value.resolve())
        if args.output.is_relative_to(ROOT) or args.output.exists():
            parser.error("choose a new output directory outside this checkout")
    return args, plan


def main(experiment):
    args, plan = arguments(experiment)
    print(json.dumps(plan, indent=2))
    if args.plan:
        return
    if not __debug__:
        raise RuntimeError("Online checks require assertions")
    import torch

    from .adapters.dome_adapter import Dome, metadata_function, pose
    from .adapters.regions import process
    from .online import evaluate

    study = plan["study"]
    split = plan["split"]
    partition = "train" if split == "s1" else "val"
    # Only load the trusted upstream temporal index after explicit online invocation.
    with (
        (args.index_dir or args.data)
        / f"nuscenes_infos_{partition}_temporal_v3_scene.pkl"
    ).open("rb") as f:
        infos = pickle.load(f)["infos"]
    if not set(plan["scenes"]) <= infos.keys():
        raise ValueError("temporal index does not cover this split")
    args.output.mkdir(parents=True)
    (args.output / "plan.json").write_text(json.dumps(plan, indent=2), encoding="utf8")
    torch.set_num_threads(2)
    meta = metadata_function(args.dome)
    if study == "come":
        from .adapters.come_adapter import Models

        model = Models(args.come, args.weights)
    else:
        model = Dome(args.dome, args.weights)
    if study == "camera":
        from .adapters.flashocc_adapter import make_model, source_grids

        predictor, loader, _ = make_model(
            args.flashocc, args.mmdet, args.weights, args.output / "build"
        )
    for scene in plan["scenes"]:
        frames = infos[scene]
        poses = np.stack([pose(f) for f in frames])
        labels, cam = load_labels(args.data, scene, frames, args.frame_key)
        mask, events = generate_one(scene, labels)
        packed = process(labels, cam, poses, mask, events)
        original = np.broadcast_to(mask[..., None], labels.shape).copy()
        available = availability(mask, cam) if study == "camera" else original
        for group in plan["groups"]:
            source = (
                source_grids(frames, args.data, predictor, loader)
                if group == "pred"
                else labels
            )
            for seed in plan["seeds"]:
                for method in plan["methods"]:
                    run = evaluate(
                        model,
                        meta,
                        scene,
                        seed,
                        method,
                        plan["policy"],
                        labels,
                        cam,
                        poses,
                        source,
                        available,
                        original,
                        events,
                        packed,
                        noise=group if study == "noise" else None,
                        camera=study == "camera",
                        washout=method == "C3"
                        and study in ("washout_diagnostic", "causal_pose"),
                        check_prefix=getattr(args, "check_prefix", False),
                    )
                    if study == "come":
                        model.check()
                    dest = args.output / f"{group}_{method}_{scene}_{seed}.json"
                    with dest.open("x", encoding="utf8") as f:
                        json.dump(
                            dict(run, group=group, events=events), f, allow_nan=False
                        )
                    print(dest.name, flush=True)
