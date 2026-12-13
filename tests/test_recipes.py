import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "blender"), str(ROOT / "scripts")]

import fetch_polyhaven  # noqa: E402
import layout  # noqa: E402
import recipes  # noqa: E402

SEEDS = range(20)


def test_eight_scenes():
    assert len(recipes.SCENE_IDS) == 8


def test_test_textures_are_not_calibration_textures():
    assert not set(recipes.assets()["textures"]) & set(fetch_polyhaven.TEXTURES)


@pytest.mark.parametrize("scene_id", recipes.SCENE_IDS)
def test_lights(scene_id):
    for seed in SEEDS:
        plan = recipes.build(scene_id, seed)
        lights = plan["lights"]
        assert 3 <= len(lights) <= 6
        depths = [light["depth_m"] for light in lights]
        assert any(d < 1.5 for d in depths)
        assert any(1.5 < d < 4.0 for d in depths)
        assert any(d > 4.0 for d in depths)
        for light in lights:
            x, y, z = light["xyz"]
            u, v = light["center_px"]
            assert layout.world_to_pixel(light["xyz"]) == pytest.approx((u, v))
            assert recipes.LIGHT_MARGIN_PX <= u <= 1024 - recipes.LIGHT_MARGIN_PX
            assert v >= recipes.LIGHT_MARGIN_PX
            assert light["diameter_px"] == pytest.approx(recipes.LIGHT_DIAMETER_PX, rel=0.05)
            # Above the floor and the table, in front of the wall.
            assert y > -plan["floor"]["below_m"]
            assert light["depth_m"] < plan["floor"].get("end_m", 15.5)
            table = plan["table"]
            if table and table["x_m"][0] <= x <= table["x_m"][1]:
                near, far = table["depth_m"]
                if near <= -z <= far:
                    assert y > -table["below_m"]


@pytest.mark.parametrize("scene_id", recipes.SCENE_IDS)
def test_objects_stand_on_their_support_and_in_view(scene_id):
    for seed in SEEDS:
        plan = recipes.build(scene_id, seed)
        for obj in plan["objects"]:
            x, y, z = obj["xyz"]
            depth = obj["depth_m"]
            assert 0.6 <= depth <= 15.0 and -z == depth
            u = layout.world_to_pixel(obj["xyz"])[0]
            assert 80 <= u <= 950
            if obj["support"] == "table":
                table = plan["table"]
                near, far = table["depth_m"]
                assert near < depth < far
                assert table["x_m"][0] < x < table["x_m"][1]
                assert y == -table["below_m"]
            else:
                assert obj["support"] == "floor"
                assert y == -plan["floor"]["below_m"]
                assert depth < plan["floor"]["end_m"]
                # Its base is inside the picture.
                assert layout.world_to_pixel(obj["xyz"])[1] < 1024


def test_depth_range_reaches_far_and_near():
    for scene_id in recipes.SCENE_IDS:
        plan = recipes.build(scene_id, 0)
        assert plan["table"]["depth_m"][0] <= 0.7
        assert plan["floor"]["end_m"] <= 16.0


def test_same_seed_same_scene_and_seeds_differ():
    assert recipes.build("cafe_table", 3) == recipes.build("cafe_table", 3)
    assert recipes.build("cafe_table", 3) != recipes.build("cafe_table", 4)


def test_unknown_scene():
    with pytest.raises(KeyError):
        recipes.build("attic", 0)


def test_render_script_lists_the_same_scenes():
    script = (ROOT / "jobs" / "render_phase1.sh").read_text(encoding="utf-8")
    listed = script.split('TEST_SCENES="', 1)[1].split('"', 1)[0].split()
    assert tuple(listed) == recipes.SCENE_IDS


@pytest.mark.parametrize("name, collections", [
    ("Sphere_stash_0", ["book_encyclopedia_set_01"]),
    ("wdg_auto_free", []),
    ("wdg_crank.001", ["wdg_widgets.002"]),
    ("lamp_target", ["desk_lamp_arm_01", "hlp_helpers"]),
    ("shrub_01_a_LOD2", ["shrub_01_LOD2"]),
    ("tree_small_02_leaves_a_LOD1.001", []),
])
def test_helpers_are_switched_off(name, collections):
    assert recipes.is_helper(name, collections)


@pytest.mark.parametrize("name, collections", [
    ("alarm_clock_01", ["alarm_clock_01"]),
    ("rig_bench_vice", ["bench_vice_01"]),
    ("shrub_01_a_LOD0", ["shrub_01", "shrub_01_LOD0"]),
    ("cur_top_wire", ["desk_lamp_arm_01"]),
    ("binder_notebook_closed", ["binder_notebook"]),
])
def test_model_parts_are_kept(name, collections):
    assert not recipes.is_helper(name, collections)


class TestFetch:
    def test_include_cannot_leave_the_model_folder(self, tmp_path, monkeypatch):
        entry = {"url": "u", "md5": fetch_polyhaven.md5(b"x"),
                 "include": {"../../evil": {"url": "u", "md5": fetch_polyhaven.md5(b"x")}}}
        monkeypatch.setattr(fetch_polyhaven, "file_listing",
                            lambda slug: {"blend": {"1k": {"blend": entry}}})
        monkeypatch.setattr(fetch_polyhaven, "fetch", lambda url: b"x")
        with pytest.raises(RuntimeError, match="unsafe"):
            fetch_polyhaven.download_model("thing", tmp_path)
        assert not (tmp_path.parent / "evil").exists()

    def test_missing_resolution_is_named(self):
        with pytest.raises(RuntimeError, match="thing: no hdri / 8k"):
            fetch_polyhaven.pick({"hdri": {"4k": {}}}, "thing", "hdri", "8k", "exr")
