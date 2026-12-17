"""Probe maps and their measurement (Phase 2 Step 3), on synthetic images, without the model."""

import math

import numpy as np
import pytest

from bokehfid.maps import POINT_LEVELS, PROBE_LEVELS
from bokehfid.measure import disc_blur, disc_kernel
from bokehfid.probe import (
    GRID_N,
    build_probe,
    check_not_test,
    measure_probe,
    parse_run_spec,
    probe_levels,
    region_marks,
)
from bokehfid.validation import LOCKED_TEST_DIR

SHAPE = (1024, 1024)
# A 4 x 4 board with 200 px between spheres, like a sparse point board.
CENTERS = [(212.5 + 200 * i, 212.5 + 200 * j) for j in range(4) for i in range(4)]
SPHERE_PX = 5.0
POINTS_META = {"kind": "points", "seed": 1,
               "spheres": [{"id": k, "center_px": list(c)} for k, c in enumerate(CENTERS)]}
CARD_META = {"kind": "card", "seed": 2}


def board_image():
    """Small bright discs on black, linear light, HxW."""
    img = np.zeros(SHAPE)
    kernel = disc_kernel(SPHERE_PX)
    half = kernel.shape[0] // 2
    for x, y in CENTERS:
        col, row = int(x), int(y)
        img[row - half:row + half + 1, col - half:col + half + 1] += kernel / kernel.max()
    return img


def card_image(seed=0):
    """A random texture with detail at several scales, HxW in [0, 1]."""
    rng = np.random.default_rng(seed)
    img = rng.random(SHAPE)
    img = 0.5 * img + 0.5 * disc_blur(rng.random(SHAPE), 9)
    return img


# --- levels ---------------------------------------------------------------------------------

@pytest.mark.parametrize("n, levels", [(9, PROBE_LEVELS), (16, POINT_LEVELS), (38, POINT_LEVELS)])
def test_probe_levels_two_shuffles_are_balanced(n, levels):
    both = np.concatenate([probe_levels(n, 3, 0, levels), probe_levels(n, 3, 1, levels)])
    assert len(both) == 2 * n
    assert set(both) <= set(levels)
    counts = [np.sum(both == level) for level in levels]
    assert max(counts) - min(counts) <= 1


def test_probe_levels_reproducible_and_seed_free():
    # Only the scene seed and the shuffle choose the levels.
    assert np.array_equal(probe_levels(9, 0, 1), probe_levels(9, 0, 1))
    assert not np.array_equal(probe_levels(9, 0, 0), probe_levels(9, 1, 0))


def test_probe_levels_bad_shuffle():
    with pytest.raises(ValueError):
        probe_levels(9, 0, 2)


# --- maps -----------------------------------------------------------------------------------

def test_voronoi_probe():
    probe = build_probe(POINTS_META, "voronoi", shuffle=1)
    assert probe["map"].shape == SHAPE and probe["map"].dtype == np.float32
    assert len(probe["regions"]) == len(CENTERS)
    for region in probe["regions"]:
        x, y = region["center"]
        assert probe["map"][int(y), int(x)] == region["D"]
        assert region["D"] in POINT_LEVELS
    assert region_marks(probe) == [tuple(c) for c in CENTERS]


def test_grid_probe():
    probe = build_probe(CARD_META, "grid")
    regions = probe["regions"]
    assert len(regions) == GRID_N * GRID_N
    assert [r["id"] for r in regions][:3] == ["cell_00", "cell_01", "cell_02"]
    for region in regions:
        x0, y0, x1, y1 = region["box"]
        assert 95 <= x1 - x0 <= 105 and 95 <= y1 - y0 <= 105
        assert np.all(probe["map"][y0:y1, x0:x1] == region["D"])


def test_const_card_boxes_are_larger():
    grid = build_probe(CARD_META, "grid")["regions"]
    const = build_probe(CARD_META, "const", level=40)["regions"]
    for g, c in zip(grid, const):
        assert 255 <= c["box"][2] - c["box"][0] <= 265
        assert 95 <= g["box"][2] - g["box"][0] <= 105
        # Same cells, same centres.
        assert (c["box"][0] + c["box"][2]) / 2 == pytest.approx((g["box"][0] + g["box"][2]) / 2)


@pytest.mark.parametrize("spec, expected", [
    ("data/scenes/calib/card_00:grid", ("data/scenes/calib/card_00", "grid", None)),
    ("points_00:voronoi", ("points_00", "voronoi", None)),
    ("card_00:const:65", ("card_00", "const", 65.0)),
    ("C:/x/card_00:const:6.5", ("C:/x/card_00", "const", 6.5)),
])
def test_parse_run_spec(spec, expected):
    assert parse_run_spec(spec) == expected


@pytest.mark.parametrize("spec", ["card_00", "card_00:blobs", ":grid", "card_00:const",
                                  "card_00:grid:20", "card_00:const:abc"])
def test_parse_run_spec_rejects(spec):
    with pytest.raises(ValueError):
        parse_run_spec(spec)


@pytest.mark.parametrize("meta", [POINTS_META, CARD_META])
def test_const_probe(meta):
    probe = build_probe(meta, "const", level=65)
    assert np.all(probe["map"] == 65)
    assert all(r["D"] == 65 for r in probe["regions"])


@pytest.mark.parametrize("meta, map_type, level", [
    (CARD_META, "voronoi", None),
    (POINTS_META, "grid", None),
    (CARD_META, "const", None),
    (CARD_META, "grid", 20),
    (CARD_META, "blobs", None),
    ({"kind": "texture", "seed": 0}, "grid", None),
])
def test_bad_probe_raises(meta, map_type, level):
    with pytest.raises(ValueError):
        build_probe(meta, map_type, level=level)


def test_test_scenes_are_locked():
    with pytest.raises(ValueError):
        check_not_test(LOCKED_TEST_DIR / "anything")


# --- measuring ------------------------------------------------------------------------------

def test_points_measured():
    probe = build_probe(POINTS_META, "const", level=10)
    aif = board_image()
    out = disc_blur(aif, 20.0)
    rows = measure_probe(aif, out, probe)
    assert len(rows) == len(CENTERS)
    for row in rows:
        assert row["status"] == "ok"
        assert row["r"] == pytest.approx(math.hypot(20.0, SPHERE_PX), abs=1.5)
        assert row["r_aif"] == pytest.approx(SPHERE_PX, abs=1.5)
        assert row["confidence"] is None


def test_too_large_disc_fails():
    probe = build_probe(POINTS_META, "const", level=40)
    aif = board_image()
    rows = measure_probe(aif, disc_blur(aif, 110.0), probe)
    assert all(row["r"] is None and row["status"].startswith("failed") for row in rows)
    assert all(row["r_aif"] is not None for row in rows)


def test_card_measured():
    probe = build_probe(CARD_META, "const", level=6)
    aif = card_image()
    out = disc_blur(aif, 12.0)
    rows = measure_probe(aif, out, probe, d_grid=np.arange(0, 30.5, 0.5))
    assert len(rows) == GRID_N * GRID_N
    for row in rows:
        assert row["r"] == pytest.approx(12.0, abs=0.75)
        assert row["confidence"] > 0.5
        assert row["texture_energy"] > 0
        assert row["r_aif"] is None and row["status"] == "ok"


# --- figures --------------------------------------------------------------------------------

def test_figures_draw(tmp_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from bokehfid import probe_plots

    board = board_image()
    for map_type, level in (("voronoi", None), ("const", 40)):
        probe = build_probe(POINTS_META, map_type, level=level)
        out = disc_blur(board, 20.0 if level is None else 110.0)
        rows, details = measure_probe(board, out, probe, details=True)
        rgb = np.repeat(np.clip(out, 0, 1)[..., None], 3, axis=2)
        figures = [probe_plots.sheet_figure(rgb, None, probe["map"], rgb, rgb, rows, "points"),
                   probe_plots.point_regions_figure(out, rows, details),
                   probe_plots.point_profiles_figure(out, rows, details)]
        for k, figure in enumerate(figures):
            figure.savefig(tmp_path / f"{map_type}_{k}.png", dpi=30)
            plt.close(figure)

    card = card_image()
    probe = build_probe(CARD_META, "grid")
    out = disc_blur(card, 8.0)
    rows, details = measure_probe(card, out, probe, d_grid=np.arange(0, 20.5, 1.0), details=True)
    assert len(details[0]["err_curve"]) == 21
    rgb_in = np.repeat(card[..., None], 3, axis=2)
    rgb_out = np.repeat(out[..., None], 3, axis=2)
    depth = np.full(SHAPE, 2.0, dtype=np.float32)
    figures = [probe_plots.sheet_figure(rgb_in, depth, probe["map"], rgb_out, rgb_out, rows, "card"),
               probe_plots.card_regions_figure(rgb_in, rgb_out, rows, probe),
               probe_plots.card_error_figure(rows, details),
               probe_plots.depth_figure(depth)]
    for k, figure in enumerate(figures):
        figure.savefig(tmp_path / f"card_{k}.png", dpi=30)
        plt.close(figure)
    assert len(list(tmp_path.glob("*.png"))) == 10


def test_radial_profile_of_a_disc():
    from bokehfid.probe_plots import radial_profile

    img = np.zeros((101, 101))
    rows, cols = np.indices(img.shape)
    img[np.hypot(cols + 0.5 - 50.5, rows + 0.5 - 50.5) <= 20] = 1.0
    profile = radial_profile(img, (50.5, 50.5), 50)
    assert np.all(profile[:19] == 1.0) and np.all(profile[21:] == 0.0)
