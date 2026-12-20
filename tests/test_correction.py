"""Physical maps, the scene loader and the corrections (Phase 3 Step 2)."""

import json
from pathlib import Path

import numpy as np
import pytest

from bokehfid import maps
from bokehfid.correction import correct_A, correct_none
from bokehfid.io import save_png, srgb_to_linear
from bokehfid.optics import Camera
from bokehfid.response import ResponseCurve

CAM = Camera()
CURVE_C = ResponseCurve.from_json(
    Path(__file__).resolve().parents[1] / "reports" / "response" / "response_texture_c.json")


def test_physical_r_star_matches_the_thin_lens():
    depth = np.array([[1.5, np.inf], [0.5, 3.0]], dtype=np.float32)
    r = maps.physical_r_star(depth, 1.5, 1.8, CAM)
    assert r.dtype == np.float32 and r.shape == depth.shape
    np.testing.assert_allclose(r, [[0.0, 26.3], [52.7, 13.2]], atol=0.06)


def test_naive_defocus_follows_the_units_and_the_clip(monkeypatch):
    assert maps.NAIVE_UNITS == "radius"
    np.testing.assert_allclose(maps.naive_defocus([0, 20, 500]), [0, 10, 100])
    monkeypatch.setattr(maps, "NAIVE_UNITS", "diameter")
    np.testing.assert_allclose(maps.naive_defocus([0, 20, 500]), [0, 20, 100])


def test_corrections_return_valid_maps():
    r = np.linspace(0, 300, 64 * 64).reshape(64, 64)
    for D in (correct_none(r), correct_A(r, CURVE_C)):
        assert D.dtype == np.float32 and D.shape == r.shape
        assert D.min() >= 0 and D.max() <= 100


def test_A_asks_for_more_where_bokehnet_under_blurs():
    r = np.array([15.0, 20, 30, 50, 100, 150])
    assert np.all(correct_A(r, CURVE_C) > correct_none(r))


def _scene(folder, with_depth=True):
    folder.mkdir()
    (folder / "meta.json").write_text(json.dumps({
        "scene_id": folder.name, "z_pass_is_planar": True,
        "camera": {"f_mm": 50.0, "sensor_mm": 36.0, "width_px": 8, "height_px": 8}}))
    save_png(folder / "aif.png", np.full((8, 8, 3), 0.5))
    return folder


def test_load_scene(tmp_path, monkeypatch):
    folder = _scene(tmp_path / "s")
    depth = np.full((8, 8), 2.0, np.float32)
    monkeypatch.setattr(maps, "load_depth", lambda path: depth)
    monkeypatch.setattr(maps, "load_exr", lambda path: path.name)
    scene = maps.load_scene(folder)
    assert scene["dir"] == folder.resolve() and scene["cam"].width_px == 8
    assert scene["depth_planar"] is depth
    np.testing.assert_allclose(scene["aif_lin"], srgb_to_linear(scene["aif"]))
    assert scene["gt"]("f1.5_N1.8") == "gt_f1.5_N1.8.exr"


def test_load_scene_without_depth_needs_no_depth_file(tmp_path):
    assert maps.load_scene(_scene(tmp_path / "s"), with_depth=False)["depth_planar"] is None


def test_load_scene_refuses_the_test_scenes():
    with pytest.raises(ValueError, match="locked"):
        maps.load_scene(maps.LOCKED_TEST_DIR / "anything")
