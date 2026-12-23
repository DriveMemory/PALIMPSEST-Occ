import pytest
from palimpsest.protocol.data import camera_path, sample_name
from scripts.prepare_occ3d import adapt


def test_rebase_without_modifying_source(tmp_path):
    root = tmp_path / "trainval"
    labels = root / "gts" / "example" / "key"
    labels.mkdir(parents=True)
    (labels / "labels.npz").touch()
    cams = {}
    for i in range(6):
        name = f"CAM_{i}"
        d = root / "imgs" / name
        d.mkdir(parents=True)
        (d / "example").touch()
        cams[name] = {"data_path": f"previous/samples/{name}/example"}
    source = {
        "cams": cams,
        "id": "key",
        "ego2global_translation": [0, 0, 0],
        "ego2global_rotation": [1, 0, 0, 0],
    }
    out = adapt(tmp_path, "example", [source], cameras=True)
    assert out[0]["sample_id"] == "key" and "sample_id" not in source
    assert out[0]["cams"]["CAM_0"]["data_path"] == "trainval/imgs/CAM_0/example"
    assert cams["CAM_0"]["data_path"] == "previous/samples/CAM_0/example"
    with pytest.raises(ValueError, match="duplicate"):
        adapt(tmp_path, "example", [source] * 2)


def test_ambiguous_key_and_wrong_view(tmp_path):
    frame = {"primary": "a", "secondary": "b"}
    with pytest.raises(ValueError):
        sample_name(frame, {"a", "b"})
    assert sample_name(frame, {"a", "b"}, "primary") == "a"
    with pytest.raises(ValueError):
        camera_path(tmp_path, "CAM_LEFT", "views/CAM_RIGHT/example")
