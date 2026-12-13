"""Fake scenes with known blur, with the EXR files replaced by arrays in memory."""

import json
import math

import numpy as np
import pytest

from bokehfid import validation
from bokehfid.measure import disc_blur
from bokehfid.optics import Camera, coc_diameter_px

CAMERA = {"f_mm": 50.0, "sensor_mm": 36.0, "width_px": 1024, "height_px": 1024}
CONFIGS = [{"name": "f1.5_N1.8", "focus_m": 1.5, "N": 1.8},
           {"name": "f4.0_N4.0", "focus_m": 4.0, "N": 4.0}]


def write_scene(tmp_path, monkeypatch, meta, images):
    meta = {"scene_id": "fake", "camera": CAMERA, **meta}
    (tmp_path / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    monkeypatch.setattr(validation, "load_exr", lambda path: images[path.name])
    return tmp_path


def disc(size, center, diameter):
    """Anti-aliased disc of value 1 on black."""
    ss = 8
    points = (np.arange(size * ss) + 0.5) / ss
    inside = (points[None, :] - center[0]) ** 2 + (points[:, None] - center[1]) ** 2
    return (inside <= (diameter / 2) ** 2).reshape(size, ss, size, ss).mean(axis=(1, 3))


def coc(depth, config):
    return float(coc_diameter_px(depth, config["focus_m"], config["N"], Camera()))


def test_patch_boxes_stay_inside_the_shrunk_box():
    boxes = validation.patch_boxes([12, 524, 329, 1012])
    assert len(boxes) == 3 * 6
    assert all(x0 >= 52 and y0 >= 564 and x1 <= 289 and y1 <= 972 for x0, y0, x1, y1 in boxes)
    assert all(x1 - x0 == 64 and y1 - y0 == 64 for x0, y0, x1, y1 in boxes)


def test_point_scene(tmp_path, monkeypatch):
    spheres = [{"id": 0, "depth_m": 0.5, "center_px": [100.2, 100.4], "diameter_px": 2.5},
               {"id": 1, "depth_m": 3.0, "center_px": [300.0, 100.0], "diameter_px": 2.5},
               # Nothing is drawn for this one.
               {"id": 2, "depth_m": 8.0, "center_px": [100.0, 300.0], "diameter_px": 2.5}]
    images = {
        f"gt_{config['name']}.exr": sum(
            disc(400, s["center_px"], math.hypot(coc(s["depth_m"], config), 2.5))
            for s in spheres[:2])
        for config in CONFIGS
    }
    scene = write_scene(tmp_path, monkeypatch,
                        {"kind": "points", "configs": CONFIGS, "spheres": spheres}, images)
    rows = validation.validate_scene(scene)

    assert len(rows) == 6 and set(rows[0]) == set(validation.COLUMNS)
    first = rows[0]
    assert first["object"] == "sphere_0" and first["side"] == "front"
    assert first["coc"] == pytest.approx(coc(0.5, CONFIGS[0]))
    assert first["expected"] == pytest.approx(math.hypot(first["coc"], 2.5))
    for row in rows:
        if row["object"] == "sphere_2":
            assert row["measured"] is None and not row["used"]
        else:
            # Under 4 px only a handful of pixels exist, and the reading jumps by up to 1 px
            # with the disc's sub-pixel position.
            tolerance = 0.5 if row["expected"] >= validation.SMALL_PX else 1.1
            assert row["measured"] == pytest.approx(row["expected"], abs=tolerance)
            assert row["used"]
    assert sum(r["failed"] for r in validation.summarise(rows)) == 2


def test_texture_scene(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    sharp = np.kron(rng.random((160, 160, 3)), np.ones((2, 2, 1)))
    configs = CONFIGS[:1]
    plane = {"id": 0, "depth_m": 3.0, "bbox_px": [20, 20, 300, 300]}
    true = coc(3.0, configs[0])
    images = {"aif.exr": sharp, "gt_f1.5_N1.8.exr": disc_blur(sharp, true)}
    scene = write_scene(tmp_path, monkeypatch,
                        {"kind": "texture", "configs": configs, "planes": [plane]}, images)
    rows = validation.validate_scene(scene)

    assert len(rows) == 9  # 200 px of shrunk box hold 3 x 3 patches
    for row in rows:
        assert row["side"] == "behind" and row["expected"] == row["coc"] == pytest.approx(true)
        assert row["measured"] == pytest.approx(true, abs=0.5)
        assert row["used"] and row["confidence"] > 0.9


def test_flat_patches_are_kept_in_the_rows_but_not_used(tmp_path, monkeypatch):
    flat = np.full((320, 320, 3), 0.3)
    plane = {"id": 0, "depth_m": 3.0, "bbox_px": [20, 20, 220, 220]}
    scene = write_scene(tmp_path, monkeypatch,
                        {"kind": "texture", "configs": CONFIGS[:1], "planes": [plane]},
                        {"aif.exr": flat, "gt_f1.5_N1.8.exr": flat})
    rows = validation.validate_scene(scene)
    assert rows and not any(row["used"] for row in rows)
    large = validation.summarise(rows)[0]
    assert large["n"] == 0 and large["dropped"] == len(rows)
    assert large["median_abs_error"] is None
    assert "texture" in validation.format_summary([large])


def test_summary_splits_small_and_large():
    def row(expected, measured):
        return {"kind": "points", "expected": expected, "measured": measured, "used": True}

    large, small = validation.summarise([row(10, 11), row(20, 19), row(2, 3)])
    assert large["n"] == 2 and large["median_abs_error"] == pytest.approx(0.075)
    assert large["median_signed_error"] == pytest.approx(0.025)
    assert small["n"] == 1 and small["median_signed_error"] == pytest.approx(0.5)


def test_refuses_the_test_scenes():
    with pytest.raises(ValueError, match="locked"):
        validation.validate_scene(validation.LOCKED_TEST_DIR / "living_room")
