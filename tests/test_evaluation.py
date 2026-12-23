"""Phase 5 evaluation logic on a small fake scene (no GPU, no model, no locked scenes)."""

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from bokehfid import evaluation as ev
from bokehfid.io import linear_to_srgb, srgb_to_linear
from bokehfid.measure import disc_blur
from bokehfid.optics import Camera

SIZE = 256
CAM = Camera(50.0, 18.0, SIZE, SIZE)
CONFIG = {"name": "f1.5_N1.8", "focus_m": 1.5, "N": 1.8}


@pytest.fixture(scope="module")
def scene():
    rng = np.random.default_rng(0)
    aif_lin = gaussian_filter(rng.random((SIZE, SIZE, 3)), (1.0, 1.0, 0)) * 0.5 + 0.25
    depth = np.full((SIZE, SIZE), 0.8)
    depth[:, SIZE // 2:] = np.inf  # right half: background
    probe = ev.target({"depth_planar": depth, "cam": CAM}, CONFIG)
    left, right = (float(np.median(probe[:, a:b])) for a, b in ((0, SIZE // 2), (SIZE // 2, SIZE)))
    gt = np.where(np.arange(SIZE)[None, :, None] < SIZE // 2, disc_blur(aif_lin, left),
                  disc_blur(aif_lin, right))
    return {"meta": {"configs": [CONFIG]}, "aif_lin": aif_lin, "aif": linear_to_srgb(aif_lin),
            "depth_planar": depth, "cam": CAM, "gt": lambda name: gt}


def fake_image_fn(out, gt, mask):
    return {"lpips": 0.1, "ssim": 0.9, "psnr": 30.0 if mask is None else 31.0}


def test_plan_counts_and_order():
    plan = ev.make_plan([f"s{i}" for i in range(8)])
    methods = {"untiled": 3, "tiled": 4}  # B is left out until it is available
    assert len(plan) == 8 * 4 * 2 * (3 + 4)
    assert len({run["run_id"] for run in plan}) == len(plan)
    assert all(run["tiled"] == (run["mode"] == "tiled") for run in plan)
    assert {m: sum(r["mode"] == m and r["scene"] == "s0" and r["config"] == ev.CONFIGS[0]
                   and r["seed"] == 0 for r in plan) for m in methods} == methods
    full = ev.make_plan(["s0"], b_available={"untiled": True, "tiled": True})
    assert len(full) == 1 * 4 * 2 * (4 + 5)  # 4 untiled and 5 tiled methods
    assert plan[0]["scene"] == "s0" and plan[-1]["scene"] == "s7"  # a scene stays together


def test_maps_of_each_method_for_both_modes():
    res = ev.load_resources([{"mode": mode, "method": method, "tiled": mode == "tiled"}
                             for mode, methods in ev.METHODS.items() for method in methods
                             if method != "B"])
    r_star = np.full((1024, 1024), 20.0, dtype=np.float32)
    r_star[:, 512:] = 40.0
    aif = np.zeros((1024, 1024, 3), dtype=np.float32)
    maps = {}
    for mode, methods in ev.METHODS.items():
        for method in methods:
            if method == "B":
                continue
            D, info = ev.build_map(mode, method, r_star, aif, res)
            assert D.shape == (1024, 1024) and D.dtype == np.float32
            assert 0 <= D.min() and D.max() <= 100
            maps[mode, method] = D
    assert np.allclose(maps["untiled", "none"], 10.0, atol=1e-4) is False  # r* is not constant
    assert maps["untiled", "none"][0, 0] == pytest.approx(10.0)  # none: D = r*/2
    # A asks for more or less than the naive D: untiled blurs 17-27% too much on varied scenes
    assert maps["untiled", "A_scene"][0, 0] < maps["untiled", "none"][0, 0]
    assert (maps["tiled", "A_anchor"] == 0).any()  # the anchor windows
    assert not (maps["tiled", "A_card"] == 0).any()


def test_wrong_tiling_of_a_curve_is_refused(monkeypatch):
    monkeypatch.setitem(ev.CURVES, ("untiled", "A_card"), ev.CURVES[("tiled", "A_card")])
    with pytest.raises(ValueError, match="measured without tiles"):
        ev.load_resources([{"mode": "untiled", "method": "A_card", "tiled": False}])


def _fake_forward_module(monkeypatch, saved):
    import sys
    import types

    module = types.ModuleType("bokehfid.forward_net")
    module.load_checkpoint = lambda path: (object(), saved)
    monkeypatch.setitem(sys.modules, "bokehfid.forward_net", module)


def _tiled_b_saved(**changes):
    card = ev.ResponseCurve.from_json(ev.CURVES[("tiled", "A_card")])
    tile = ev.TileModel.from_json(ev.TILE_MODEL)
    return {"tiled": True, "tile_model": tile.to_dict(), "curve": vars(card), "r_max": 56.0, "epoch": 7,
            **changes}


def test_tiled_b_is_loaded_and_run_through_the_inversion(monkeypatch):
    _fake_forward_module(monkeypatch, _tiled_b_saved())
    runs = [{"mode": "tiled", "method": "B", "tiled": True}]
    res = ev.load_resources(runs)
    assert res["b"]["tiled"][1]["epoch"] == 7 and res["tile_model"] is not None
    seen = {}

    def fake_inversion(model, r_star, aif, curve, r_max):
        seen.update(curve=curve, r_max=r_max)
        return np.zeros((4, 4), np.float32), {"rounds": 5, "settled": True, "at_cap": 0.0,
                                              "A_info": {"settled": True}}

    monkeypatch.setattr("bokehfid.correction.correct_B_forward", fake_inversion)
    D, info = ev.build_map("tiled", "B", np.ones((4, 4)), np.zeros((4, 4, 3)), res)
    assert D.shape == (4, 4) and info == {"b_epoch": 7, "rounds": 5, "settled": True, "at_cap": 0.0,
                                          "A_settled": True}
    assert seen["curve"] is res["curves"][("tiled", "A_card")] and seen["r_max"] == 56.0


@pytest.mark.parametrize("changes, message", [({"tiled": False}, "untiled forward model"),
                                              ({"tile_model": {"other": 1}}, "same g"),
                                              ({"curve": {"other": 1}}, "same g")])
def test_tiled_b_resting_on_another_g_is_refused(monkeypatch, changes, message):
    _fake_forward_module(monkeypatch, _tiled_b_saved(**changes))
    with pytest.raises(ValueError, match=message):
        ev.load_resources([{"mode": "tiled", "method": "B", "tiled": True}])


def test_tiled_b_is_in_the_plan_only_when_asked_for():
    asked = ev.make_plan(["s0"], b_available={"tiled": True})
    assert any(r["mode"] == "tiled" and r["method"] == "B" for r in asked)
    assert not any(r["mode"] == "tiled" and r["method"] == "B" for r in ev.make_plan(["s0"]))


def test_reference_row_is_near_zero(scene):
    row, result = ev.evaluate_gt(scene, CONFIG)
    assert row["all_n"] > 5
    assert row["all_median_abs_px"] < 0.8


def test_output_row_has_blur_both_image_columns_and_background(scene):
    out = linear_to_srgb(disc_blur(scene["aif_lin"], 2 * 1.2 * 3))  # a different blur from the GT
    row, result = ev.evaluate_output(out, scene, CONFIG, fake_image_fn)
    assert row["psnr_masked"] == 31.0 and row["psnr_full"] == 30.0
    assert row["background_share"] == pytest.approx(0.5)
    assert {"all_median_abs_px", "front_n", "bands_2-13_n", "near_focus_n"} <= set(row)
    assert result["all"]["n"] == row["all_n"]


def test_lock_needs_env_and_a_committed_protocol(tmp_path, monkeypatch):
    locked = ev.LOCKED_TEST_DIR / "any_scene"
    assert ev.ensure_unlocked(tmp_path) is False  # not a test folder: nothing needed
    with pytest.raises(PermissionError, match="UNLOCK_TEST"):
        ev.ensure_unlocked(locked, env={})
    with pytest.raises(PermissionError, match="UNLOCK_TEST"):
        ev.ensure_unlocked(locked, env={"UNLOCK_TEST": "true"})
    untracked = tmp_path / "phase5.md"
    untracked.write_text("draft")
    with pytest.raises(PermissionError, match="committed"):
        ev.ensure_unlocked(locked, protocol=untracked, env={"UNLOCK_TEST": "True"})
