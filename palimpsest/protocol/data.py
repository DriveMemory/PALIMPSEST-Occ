"""Read existing data layouts without moving or copying sensor data."""

from pathlib import Path

import numpy as np

from ..core.motion import SHAPE


def scene_root(data, scene):
    for base in ("nuscenes", "trainval", ""):
        root = data / base / "gts" / scene
        if root.is_dir():
            return root
    raise FileNotFoundError(f"missing gts for {scene}")


def sample_name(frame, names, field=None):
    if field:
        name = frame[field]
    else:
        matches = {v for v in frame.values() if isinstance(v, str) and v in names}
        if len(matches) != 1:
            raise ValueError(
                "ambiguous or missing frame directory, specify --frame-key"
            )
        name = matches.pop()
    if name not in names:
        raise ValueError("sample directory missing")
    return name


def camera_path(data, camera, original):
    """Keep the camera and file name, discard the original machine prefix."""
    path = Path(str(original).replace("\\", "/"))
    if not camera.startswith("CAM_") or "/" in camera or "\\" in camera:
        raise ValueError("invalid camera name")
    if path.parent.name != camera:
        raise ValueError(f"camera and filename disagree for {camera}")
    for folder in (
        "nuscenes/samples",
        "trainval/imgs",
        "imgs",
        "samples",
        "nuscenes/imgs",
    ):
        resolved = data / folder / camera / path.name
        if resolved.is_file():
            return resolved
    raise FileNotFoundError(f"missing image for {camera}: {path.name}")


def read_grid(path):
    with np.load(path, allow_pickle=False) as f:
        labels = f["semantics"]
        camera = f["mask_camera"].astype(bool)
    if (
        labels.shape != SHAPE
        or camera.shape != SHAPE
        or not np.issubdtype(labels.dtype, np.integer)
        or labels.min() < 0
        or labels.max() > 17
    ):
        raise ValueError(f"unexpected Occ3D grid in {path}")
    return labels, camera


def load_labels(data, scene, frames, field=None):
    root = scene_root(data, scene)
    names = {d.name for d in root.iterdir() if d.is_dir()}
    grids = [
        read_grid(root / sample_name(frame, names, field) / "labels.npz")
        for frame in frames
    ]
    labels, camera = zip(*grids)
    return np.stack(labels), np.stack(camera)
