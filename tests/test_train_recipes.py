import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "blender"), str(ROOT / "scripts")]

import layout  # noqa: E402
import train_recipes as tr  # noqa: E402
import write_split  # noqa: E402

POOLS = tr.load_pools()
IDS = [f"train_{i:04d}" for i in range(240)]
PLANS = [tr.build(scene_id, 1000 + i, POOLS) for i, scene_id in enumerate(IDS)]


def background_m(plan):
    """Depth that everything must stay in front of."""
    return plan["wall"]["nearest_m"] if plan["wall"] else tr.OPEN_FLOOR_END_M


@pytest.mark.parametrize("slug", [POOLS["train"]["textures"][0], "bark_brown_02", "wood_floor"])
def test_overlapping_pools_are_refused(tmp_path, slug):
    """A training, a calibration and a test texture in the validation pool."""
    pools = json.loads(json.dumps(POOLS))
    pools["val"]["textures"].append(slug)
    path = tmp_path / "pools.json"
    path.write_text(json.dumps(pools))
    with pytest.raises(ValueError, match=slug):
        tr.load_pools(path)


def test_split():
    sides = [tr.split_of(scene_id) for scene_id in IDS]
    assert sides[:120].count("val") == 18
    assert "val" in sides[:6]  # the trial covers both pools
    with pytest.raises(ValueError):
        tr.split_of("texture_00")


def test_scenes_use_only_their_own_pool():
    for plan in PLANS:
        pool = POOLS[plan["split"]]
        surfaces = [s for s in (plan["wall"], plan["floor"]) if s]
        surfaces += [o for o in plan["objects"] if o["kind"] != "model"]
        assert all(s["texture"] in pool["textures"] for s in surfaces)
        assert all(o["slug"] in pool["models"] for o in plan["objects"] if o["kind"] == "model")
        assert plan["hdri"] is None or plan["hdri"]["slug"] in pool["hdris"]


def test_same_seed_same_scene():
    assert tr.build("train_0007", 1007) == PLANS[7]
    assert tr.build("train_0007", 5) != PLANS[7]
    json.dumps(PLANS[7])  # goes into meta.json


def test_objects():
    for plan in PLANS:
        objects = plan["objects"]
        depths = [o["depth_m"] for o in objects]
        assert 5 <= len(objects) <= 10
        assert min(depths) < 1.5 and max(depths) > 4 and any(1.5 < d < 4 for d in depths)
        for o in objects:
            reach = tr.REACH * o["longest_m"]
            assert o["depth_m"] - reach > 0.3  # common.render_depth refuses anything nearer
            assert o["depth_m"] + reach <= background_m(plan) + 1e-6
            size = o["longest_m"] * layout.focal_px() / o["depth_m"] / 1024
            assert 0.12 - 1e-9 <= size <= 0.45 + 1e-9
            u, v = layout.world_to_pixel(o["xyz"])
            assert 0 < u < 1024 and 0 < v < 1024
            if plan["floor"]:
                below_center = o["height_m"] / 2 if o["on_floor"] else reach
                assert o["xyz"][1] - below_center >= -plan["floor"]["below_m"] - 1e-9
            if o["kind"] != "model":
                texels_per_pixel = 1024 / (o["tile_m"] * layout.focal_px() / o["depth_m"])
                assert 0.7 < texels_per_pixel <= 1 + 1e-9


def test_wall_fills_the_frame_and_keeps_the_texture_square():
    walls = [plan["wall"] for plan in PLANS if plan["wall"]]
    assert any(w["tilt_deg"] for w in walls) and any(not w["tilt_deg"] for w in walls)
    for wall in walls:
        corners, along = wall["corners"], wall["along_m"]
        # Order: bottom left, bottom right, top right, top left.
        for corner, (right, bottom) in zip(corners, ((0, 1), (1, 1), (1, 0), (0, 0))):
            u, v = layout.world_to_pixel(corner)
            assert (u > 1024 if right else u < 0) and (v > 1024 if bottom else v < 0)
        for i in range(4):
            for j in range(i):  # distances on the texture are distances on the wall
                assert math.dist(along[i], along[j]) == pytest.approx(
                    math.dist(corners[i], corners[j]))
        assert wall["farthest_m"] < 40  # common.render_depth refuses anything farther


def test_lighting_and_backdrop():
    for plan in PLANS:
        if plan["hdri"]:
            assert not plan["area_lights"] and plan["ambient"] is None
        else:  # a wall, so no plain background shows
            assert plan["wall"] and len(plan["area_lights"]) == 2
    assert 0.6 < sum(bool(p["hdri"]) for p in PLANS) / len(PLANS) < 0.8
    assert 0.4 < sum(bool(p["floor"]) for p in PLANS) / len(PLANS) < 0.6


def test_highlights():
    assert {len(plan["lights"]) for plan in PLANS} == set(range(9))
    for plan in PLANS:
        for light in plan["lights"]:
            assert 4.9 < light["diameter_px"] < 5.6
            assert light["depth_m"] < background_m(plan)
            if plan["floor"]:
                assert light["xyz"][1] > -plan["floor"]["below_m"]


def test_write_split_lists_finished_scenes(tmp_path):
    for name in ("train_0000", "train_0003"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "meta.json").write_text("{}")
    (tmp_path / "train_0001").mkdir()  # not finished
    write_split.write_split(tmp_path)
    assert json.loads((tmp_path / "split.json").read_text()) == {
        "train": ["train_0000"], "val": ["train_0003"]}
    assert [p.name for p in tmp_path.glob("split*")] == ["split.json"]
