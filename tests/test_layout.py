import itertools
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender"))

import layout  # noqa: E402
from bokehfid.optics import coc_diameter_px  # noqa: E402

SEEDS = range(200)
SLUGS = [f"texture_{i}" for i in range(8)]


def test_configs():
    names = [c["name"] for c in layout.all_configs()]
    assert len(set(names)) == 6
    assert layout.parse_config("f1.5_N1.8") == {"name": "f1.5_N1.8", "focus_m": 1.5, "N": 1.8}
    assert "f4.0_N4.0" in names
    with pytest.raises(ValueError):
        layout.parse_config("f2.0_N1.8")


def test_projection_round_trip():
    u, v = layout.world_to_pixel(layout.pixel_to_world(100.0, 900.0, 3.0))
    assert (u, v) == pytest.approx((100.0, 900.0))
    # Top-left of the image is left and up in the world, in front of the camera.
    x, y, z = layout.pixel_to_world(0.0, 0.0, 2.0)
    assert x < 0 < y and z == -2.0
    # The image edge at depth z is half the sensor scaled by z / f.
    assert layout.pixel_to_world(1024.0, 512.0, 50.0)[0] == pytest.approx(18.0)


@pytest.mark.parametrize("seed", SEEDS)
def test_point_layout_limits(seed):
    spheres = layout.point_layout(seed)
    depths = [s["depth_m"] for s in spheres]
    unique = sorted(set(depths))
    assert len(unique) == 10
    assert unique[0] == pytest.approx(0.5) and unique[-1] == pytest.approx(20.0)
    assert all(depths.count(d) in (3, 4) for d in unique)
    centres = np.array([s["center_px"] for s in spheres])
    assert centres.min() >= 80 and centres.max() <= 1024 - 80
    distances = np.linalg.norm(centres[:, None] - centres[None, :], axis=-1)
    assert distances[np.triu_indices(len(spheres), 1)].min() >= 120


def test_point_discs_do_not_touch():
    spheres = layout.point_layout(0)
    for config in layout.all_configs():
        radii = [
            (float(coc_diameter_px(s["depth_m"], config["focus_m"], config["N"], layout.CAMERA))
             + s["diameter_px"]) / 2
            for s in spheres
        ]
        for (a, ra), (b, rb) in itertools.combinations(zip(spheres, radii), 2):
            assert math.dist(a["center_px"], b["center_px"]) > ra + rb
        for sphere, radius in zip(spheres, radii):
            assert radius < min(min(sphere["center_px"]), 1024 - max(sphere["center_px"]))


def test_sphere_size_and_position():
    for sphere in layout.point_layout(3):
        assert 2.5 <= sphere["diameter_px"] < 2.75
        assert layout.world_to_pixel(sphere["xyz"]) == pytest.approx(sphere["center_px"])


@pytest.mark.parametrize("seed", SEEDS)
def test_texture_layout_limits(seed):
    planes = layout.texture_layout(seed, SLUGS)
    assert len(planes) in (4, 5, 6)
    assert len({p["texture"] for p in planes}) == len(planes)
    assert all(0.6 <= p["depth_m"] <= 12.0 for p in planes)
    for p in planes:
        u0, v0, u1, v1 = p["bbox_px"]
        assert 0 < u0 < u1 < 1024 and 0 < v0 < v1 < 1024
        assert min(u1 - u0, v1 - v0) >= 300
        assert layout.world_to_pixel(p["corners"][0]) == pytest.approx((u0, v0))
        assert layout.world_to_pixel(p["corners"][2]) == pytest.approx((u1, v1))
    for a, b in itertools.combinations(planes, 2):
        ax0, ay0, ax1, ay1 = a["bbox_px"]
        bx0, by0, bx1, by1 = b["bbox_px"]
        assert ax1 < bx0 or bx1 < ax0 or ay1 < by0 or by1 < ay0


def test_card_layout():
    cards = [layout.card_layout(seed, SLUGS) for seed in range(4)]
    assert len({c["texture"] for c in cards}) == 4
    for card in cards:
        assert card["depth_m"] == 2.0
        u0, v0 = layout.world_to_pixel(card["corners"][0])
        u1, v1 = layout.world_to_pixel(card["corners"][2])
        assert (u0, v0) == pytest.approx((-8, -8))
        assert (u1, v1) == pytest.approx((1032, 1032))
    assert layout.card_layout(5, SLUGS) == layout.card_layout(5, list(reversed(SLUGS)))
    assert layout.card_layout(5, SLUGS) != layout.card_layout(6, SLUGS)


def test_layouts_are_reproducible():
    assert layout.point_layout(7) == layout.point_layout(7)
    assert layout.point_layout(7) != layout.point_layout(8)
    assert layout.texture_layout(7, SLUGS) == layout.texture_layout(7, list(reversed(SLUGS)))


@pytest.mark.parametrize("size", [8.0, 16.0])
def test_point_layout_size_keeps_positions(size):
    small, big = layout.point_layout(0), layout.point_layout(0, diameter_px=size)
    assert len(small) == len(big)
    for s, b in zip(small, big):
        assert b["center_px"] == s["center_px"] and b["depth_m"] == s["depth_m"]
        assert b["radius_m"] == pytest.approx(s["radius_m"] * size / layout.POINT_DIAMETER_PX)
        assert b["diameter_px"] == pytest.approx(s["diameter_px"] * size / layout.POINT_DIAMETER_PX)
        assert size <= b["diameter_px"] < size * 1.1
