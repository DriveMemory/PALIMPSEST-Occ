"""Validate a trusted temporal index and optionally write a separate portable copy."""

import argparse
import copy
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
from palimpsest.protocol.data import camera_path, read_grid, sample_name, scene_root
from palimpsest.protocol.splits import SCENES


def adapt(data, scene, frames, field=None, cameras=False, check_arrays=False):
    root = scene_root(data, scene)
    names = {d.name for d in root.iterdir() if d.is_dir()}
    result = []
    seen = set()
    for frame in frames:
        key = sample_name(frame, names, field)
        if key in seen:
            raise ValueError(f"duplicate sample in {scene}")
        seen.add(key)
        path = root / key / "labels.npz"
        if not path.is_file():
            raise FileNotFoundError(path)
        if check_arrays:
            read_grid(path)
        item = copy.copy(frame)
        for k, n in (("ego2global_translation", 3), ("ego2global_rotation", 4)):
            value = np.asarray(item[k], dtype=float)
            if value.shape != (n,) or not np.isfinite(value).all():
                raise ValueError(f"bad pose in {scene}")
        item["sample_id"] = key
        if cameras:
            if len(frame["cams"]) != 6:
                raise ValueError("expected six camera views")
            item["cams"] = {}
            for name, camera in frame["cams"].items():
                p = camera_path(data, name, camera["data_path"])
                item["cams"][name] = dict(
                    camera, data_path=p.relative_to(data).as_posix()
                )
        result.append(item)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument(
        "--index-dir",
        type=Path,
        help="Directory containing the original trusted temporal index",
    )
    parser.add_argument("--partition", choices=["val", "train"], default="val")
    parser.add_argument("--frame-key")
    parser.add_argument(
        "--cameras",
        action="store_true",
        help="Check the six views and rebase image paths",
    )
    parser.add_argument(
        "--check-arrays",
        action="store_true",
        help="Read grids to check shapes and label ranges",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional directory outside the checkout. Existing indices are never replaced.",
    )
    args = parser.parse_args()
    name = f"nuscenes_infos_{args.partition}_temporal_v3_scene.pkl"
    data = args.data.resolve()
    with ((args.index_dir or data) / name).open("rb") as f:
        original = pickle.load(f)
    scenes = (
        SCENES["s1"]
        if args.partition == "train"
        else SCENES["development"] + SCENES["confirmation"]
    )
    selected = {}
    for scene in scenes:
        frames = original["infos"][scene]
        if len(frames) < 39:
            raise ValueError(f"insufficient frames in {scene}")
        selected[scene] = adapt(
            data, scene, frames, args.frame_key, args.cameras, args.check_arrays
        )
    print(
        f"Checked {len(selected)} scenes and {sum(map(len, selected.values()))} frames."
    )
    if args.output:
        dest = args.output.resolve() / name
        if dest.is_relative_to(ROOT):
            parser.error("write the derived index outside this repository")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("xb") as f:
            pickle.dump(dict(original, infos=selected), f, protocol=4)
        print(f"Wrote {dest}. Keep this derived metadata private.")


if __name__ == "__main__":
    main()
