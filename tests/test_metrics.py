"""Phase 5 metrics on synthetic images (no GPU, no scenes)."""

import math

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from bokehfid import metrics
from bokehfid.measure import disc_blur

SIZE = 256
GRID = np.arange(0, 41, 1.0)  # a short trial range keeps the test fast


@pytest.fixture(scope="module")
def aif():
    rng = np.random.default_rng(0)
    texture = gaussian_filter(rng.random((SIZE, SIZE, 3)), (1.0, 1.0, 0)) * 0.5 + 0.25
    return texture


def _run(aif, drawn, wanted, side="front", depth_value=None):
    out = disc_blur(aif, drawn)
    r_star = np.full((SIZE, SIZE), wanted)
    depth = np.full((SIZE, SIZE), 1.0 if side == "front" else 3.0)
    return metrics.blur_size_error(out, aif, r_star, depth, 2.0, d_grid=GRID)


def test_exact_blur_has_no_error(aif):
    result = _run(aif, 10.0, 10.0)
    assert result["all"]["n"] > 20
    assert result["all"]["median_abs_px"] < 0.6
    assert abs(result["all"]["bias_px"]) < 0.6


def test_too_much_blur_gives_positive_bias(aif):
    result = _run(aif, 12.0, 10.0)  # 1.2 x r*
    assert result["all"]["bias_px"] > 1.0
    assert result["all"]["median_abs_px"] == pytest.approx(2.0, abs=0.7)
    assert result["all"]["median_rel"] == pytest.approx(0.2, abs=0.07)


def test_front_and_behind_are_split_by_depth(aif):
    front, behind = _run(aif, 10.0, 10.0, "front"), _run(aif, 10.0, 10.0, "behind")
    assert front["front"]["n"] > 0 and front["behind"]["n"] == 0
    assert behind["behind"]["n"] > 0 and behind["front"]["n"] == 0
    assert math.isnan(front["behind"]["median_abs_px"])


def test_bands_and_dead_zone(aif):
    result = _run(aif, 10.0, 10.0)  # r* = 10: in the 2-13 band and in the dead zone (< 15)
    assert result["bands"]["2-13"]["n"] == result["all"]["n"]
    assert result["bands"]["13-30"]["n"] == 0
    assert result["near_focus"]["n"] == result["all"]["n"]
    assert result["far_from_focus"]["n"] == 0


def test_patch_across_a_depth_edge_does_not_count(aif):
    out = disc_blur(aif, 10.0)
    r_star = np.full((SIZE, SIZE), 10.0)
    depth = np.full((SIZE, SIZE), 1.0)
    depth[:, SIZE // 2:] = 3.0
    r_star[:, SIZE // 2:] = 10.0  # the same blur on both sides, but front and behind meet
    table = metrics.patch_table(out, aif, r_star, depth, 2.0, d_grid=GRID)
    n_cols = (SIZE - 64) // 32 + 1
    valid = table["valid"].reshape(-1, n_cols)
    assert valid[:, 0].all() and valid[:, -1].all()
    # signed D jumps from +5 to -5 across the edge, so the middle patches fail the disc rule
    assert not valid[:, n_cols // 2 - 1: n_cols // 2 + 1].any()


def test_unreadable_blur_is_not_counted(aif):
    out = disc_blur(aif, 80.0)  # beyond the trial range: the best fit lies at its end
    r_star = np.full((SIZE, SIZE), 80.0)
    result = metrics.blur_size_error(out, aif, r_star, np.full((SIZE, SIZE), 1.0), 2.0,
                                     d_grid=GRID)
    assert result["all"]["n"] == 0


def test_shape_mismatch_raises(aif):
    with pytest.raises(ValueError, match="same height and width"):
        metrics.blur_size_error(aif, aif, np.ones((8, 8)), np.ones((8, 8)), 2.0)


def test_error_stats_ignores_tiny_wanted_blur_in_relative_error():
    stats = metrics.error_stats([1.5, 12.0], [0.5, 10.0])  # 200% error on a 0.5 px target
    assert stats["median_rel"] == pytest.approx(0.2)
    assert stats["bias_px"] == pytest.approx(1.5)


def test_flatten_makes_one_row():
    result = {"all": {"n": 3, "median_abs_px": 1.0}, "bands": {"2-13": {"n": 1}},
              "patches": {"r": []}}
    assert metrics.flatten(result) == {"all_n": 3, "all_median_abs_px": 1.0, "bands_2-13_n": 1}


# --- highlights ---

META = {"camera": {"f_mm": 50.0, "sensor_mm": 18.0, "width_px": 512, "height_px": 512},
        "spheres": [{"id": 0, "center_px": [128, 128], "depth_m": 0.5, "diameter_px": 5.0},
                    {"id": 1, "center_px": [384, 128], "depth_m": 0.5, "diameter_px": 5.0},
                    {"id": 2, "center_px": [128, 384], "depth_m": 1.5, "diameter_px": 5.0}]}
CONFIG = {"focus_m": 1.5, "N": 1.8}


def _lights(blur_first: float | None):
    """Light 0 drawn as a disc of ``blur_first`` px (None: sharp), light 1 erased, 2 in focus."""
    image = np.zeros((512, 512))
    yy, xx = np.mgrid[:512, :512]

    def disc(cx, cy, d):
        return (((xx - cx) ** 2 + (yy - cy) ** 2) <= (d / 2) ** 2).astype(float)

    image += disc(128, 128, blur_first if blur_first else 5.0)
    image += disc(128, 384, 5.0)
    return np.repeat(image[..., None], 3, axis=2)


def test_highlight_blurred_erased_and_in_focus():
    rows = metrics.highlight_disc_errors(_lights(50.0), META, CONFIG)
    by_id = {row["id"]: row for row in rows}
    assert by_id[0]["should_blur"] and by_id[0]["blurred"]
    assert by_id[0]["measured"] == pytest.approx(50.0, abs=1.5)
    assert by_id[1]["measured"] is None and not by_id[1]["blurred"]  # erased
    assert not by_id[2]["should_blur"]  # in focus: nothing to blur
    assert metrics.share_blurred(rows) == pytest.approx(0.5)  # 1 of the 2 that should blur


def test_highlight_left_sharp_does_not_count_as_blurred():
    rows = metrics.highlight_disc_errors(_lights(None), META, CONFIG)
    assert not rows[0]["blurred"]
    assert metrics.share_blurred(rows) == 0.0


# --- image similarity (needs torch and lpips) ---

def test_image_metrics_identical_and_masked():
    pytest.importorskip("torch")
    pytest.importorskip("lpips")
    rng = np.random.default_rng(1)
    gt = rng.random((64, 64, 3))
    same = metrics.image_metrics(gt, gt)
    assert same["lpips"] == pytest.approx(0, abs=1e-6)
    assert same["ssim"] == pytest.approx(1.0)
    assert math.isinf(same["psnr"])
    other = np.clip(gt + 0.1, 0, 1)
    mask = np.zeros((64, 64), dtype=bool)
    mask[:, :32] = True
    other[:, 32:] = gt[:, 32:]  # identical outside the mask
    full, masked = metrics.image_metrics(other, gt), metrics.image_metrics(other, gt, mask)
    assert masked["psnr"] < full["psnr"]  # the error is all inside the mask
    assert masked["ssim"] < full["ssim"]


def test_image_metrics_psnr_of_a_constant_shift():
    pytest.importorskip("torch")
    pytest.importorskip("lpips")
    gt = np.full((64, 64, 3), 0.5)
    result = metrics.image_metrics(gt + 0.1, gt)
    assert result["psnr"] == pytest.approx(20.0, abs=0.01)


def test_test_scenes_call_their_lights_lights():
    renamed = {**META, "lights": META["spheres"]}
    del renamed["spheres"]
    assert metrics.lights_of(renamed) == META["spheres"]
    rows = metrics.highlight_disc_errors(_lights(50.0), renamed, CONFIG)
    assert [row["id"] for row in rows] == [0, 1, 2] and rows[0]["blurred"]
    assert metrics.lights_of({"camera": {}}) == []
