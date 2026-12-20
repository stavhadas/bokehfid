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


# --- the sweep ------------------------------------------------------------------------------

def test_grid_levels_capped_at_40():
    from bokehfid.probe import GRID_LEVELS

    assert max(GRID_LEVELS) == 40 and len(GRID_LEVELS) == 11
    for seed in range(4):
        both = np.concatenate([probe_levels(9, seed, s, GRID_LEVELS) for s in (0, 1)])
        assert set(both) == set(GRID_LEVELS)  # each card covers every level
        assert np.all(build_probe({"kind": "card", "seed": seed}, "grid")["map"] <= 40)


def test_flat_box_is_unmeasured():
    # A blur far beyond the trial range: the error keeps falling to the last trial diameter.
    probe = build_probe(CARD_META, "const", level=40)
    aif = card_image()
    rows = measure_probe(aif, disc_blur(aif, 60.0), probe, d_grid=np.arange(0, 20.5, 1.0))
    from bokehfid.probe import UNMEASURED

    assert all(row["r"] is None and row["status"] == UNMEASURED for row in rows)


def test_sweep_plan():
    from bokehfid.probe import sweep_plan

    plan = sweep_plan()
    ids = [run["run_id"] for run in plan]
    assert len(ids) == len(set(ids)) == 50
    assert plan == sweep_plan()  # deterministic
    parts = [part for run in plan for part in run["parts"]]
    assert parts.count("grid") == 24 and parts.count("const") == 16 and parts.count("tiling") == 12
    assert sum(not run["tiled"] for run in plan) == 6
    assert all(run["level"] > 40 for run in plan if run["parts"] == ["const"])
    assert "card_01_const_L65_s0_untiled" in ids and "card_03_grid_sh1_s2" in ids
    shared = [run for run in plan if len(run["parts"]) == 2]
    assert {run["run_id"] for run in shared} == {"card_00_const_L65_s0", "card_01_const_L65_s0"}


def test_sweep_rows_and_collect(tmp_path):
    from bokehfid.probe import (SWEEP_COLUMNS, collect_samples, sweep_plan, sweep_rows,
                                write_csv)

    plan = sweep_plan()
    rows = [{"region": "cell_00", "x": 1.0, "y": 2.0, "D": 8.0, "r": 16.5, "r_aif": None,
             "confidence": 0.9, "texture_energy": 0.01, "status": "ok"},
            {"region": "cell_01", "x": 3.0, "y": 4.0, "D": 40.0, "r": None, "r_aif": None,
             "confidence": 0.9, "texture_energy": 0.01, "status": "unmeasured: x"}]
    done = [plan[3], plan[0]]  # finished out of order
    for run in done:
        records = sweep_rows(run, "card", rows)
        assert list(records[0]) == list(SWEEP_COLUMNS)
        assert records[0]["run_id"] == run["run_id"] and records[0]["kind"] == "card"
        write_csv(tmp_path / run["run_id"] / "samples.csv", records)
        (tmp_path / run["run_id"] / "run.json").write_text("{}")
    # A run without run.json (killed) is left out.
    write_csv(tmp_path / plan[1]["run_id"] / "samples.csv", sweep_rows(plan[1], "card", rows))
    out = tmp_path / "samples.csv"
    assert collect_samples(tmp_path, out) == 4
    lines = out.read_text().splitlines()
    assert lines[0] == ",".join(SWEEP_COLUMNS)
    assert lines[1].startswith(plan[0]["run_id"])  # plan order
    assert ",16.5000," in lines[1] and ",,0.9000," in lines[2]  # empty r for unmeasured


def test_untiled_sweep_plan():
    from bokehfid.probe import sweep_plan

    plan, tiled = sweep_plan(tiled=False), sweep_plan()
    assert len(plan) == 40 and not any(run["tiled"] for run in plan)
    strip = lambda runs: {(r["scene"], r["map_type"], r["seed"], r["shuffle"], r["level"])  # noqa: E731
                          for r in runs if set(r["parts"]) & {"grid", "const"}}
    assert strip(plan) == strip(tiled)  # the same maps and seeds as Phase 2
