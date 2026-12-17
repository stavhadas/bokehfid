from collections import Counter

import numpy as np
import pytest

from bokehfid import maps

SHAPES = [(1024, 1024), (37, 53)]


def test_level_lists():
    assert maps.PROBE_LEVELS == [0, 2, 4, 6, 8, 12, 16, 20, 25, 30, 40, 50, 65, 80, 100]
    assert maps.POINT_LEVELS == [0, 2, 4, 6, 8, 12, 16, 20, 25, 30, 40]


@pytest.mark.parametrize("n", [1, 9, 15, 33, 38, 100])
def test_assign_levels_even_within_a_run(n):
    levels = maps.assign_levels(n, np.random.default_rng(0))
    assert levels.shape == (n,)
    assert set(levels.tolist()) <= set(maps.PROBE_LEVELS)
    counts = Counter(levels.tolist())
    full = [counts.get(level, 0) for level in maps.PROBE_LEVELS]
    assert max(full) - min(full) <= 1


def test_assign_levels_two_shuffles_cover_all_levels():
    rng = np.random.default_rng(1)
    first = maps.assign_levels(9, rng, start=0)
    second = maps.assign_levels(9, rng, start=9)
    assert set(first.tolist()) | set(second.tolist()) == set(maps.PROBE_LEVELS)


def test_assign_levels_balanced_over_the_card_sweep():
    """4 cards x 2 shuffles of a 3x3 grid, 18 cells drawn per card: every level gets 4 or 5
    cells, each card covers all 15 levels, and each run mixes low and high levels."""
    rng = np.random.default_rng(2)
    counts = Counter()
    for card in range(4):
        cells = maps.assign_levels(18, rng, start=18 * card)
        assert set(cells.tolist()) == set(maps.PROBE_LEVELS)
        counts.update(cells.tolist())
        runs = cells.reshape(2, 3, 3)
        assert all(run.min() < 30 for run in runs)
    assert sorted(counts) == maps.PROBE_LEVELS
    assert set(counts.values()) <= {4, 5}


def test_assign_levels_reproducible_and_shuffled():
    a = maps.assign_levels(38, np.random.default_rng(5), maps.POINT_LEVELS)
    b = maps.assign_levels(38, np.random.default_rng(5), maps.POINT_LEVELS)
    c = maps.assign_levels(38, np.random.default_rng(6), maps.POINT_LEVELS)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)
    assert a.max() <= 40
    assert not np.array_equal(a, np.sort(a))


@pytest.mark.parametrize("shape", SHAPES)
def test_constant_map(shape):
    m = maps.constant_map(65, shape)
    assert m.shape == shape and m.dtype == np.float32
    assert np.all(m == 65)


@pytest.mark.parametrize("shape", SHAPES)
def test_voronoi_shapes_and_own_pixel(shape):
    h, w = shape
    rng = np.random.default_rng(0)
    centers = rng.uniform([0, 0], [w, h], size=(7, 2))
    levels = np.arange(7, dtype=np.float32) * 10
    m, region = maps.voronoi_level_map(centers, levels, shape)
    assert m.shape == region.shape == shape
    assert m.dtype == np.float32 and region.dtype == np.int32
    for i, (x, y) in enumerate(centers):
        assert region[int(y), int(x)] == i
        assert m[int(y), int(x)] == levels[i]
    np.testing.assert_array_equal(m, levels[region])


def test_voronoi_matches_brute_force_nearest_centre():
    shape = (1024, 1024)
    rng = np.random.default_rng(3)
    centers = rng.uniform(80, 944, size=(35, 2))
    _, region = maps.voronoi_level_map(centers, np.zeros(35), shape)
    for x, y in rng.integers(0, 1024, size=(500, 2)):
        d = np.hypot(centers[:, 0] - (x + 0.5), centers[:, 1] - (y + 0.5))
        assert d[region[y, x]] == pytest.approx(d.min())


def test_voronoi_two_centres_split_at_the_bisector():
    m, _ = maps.voronoi_level_map([(25, 10), (75, 10)], [5, 50], (20, 100))
    assert np.all(m[:, :50] == 5)
    assert np.all(m[:, 50:] == 50)


def test_voronoi_needs_one_level_per_centre():
    with pytest.raises(ValueError):
        maps.voronoi_level_map([(1, 1), (5, 5)], [1], (10, 10))


@pytest.mark.parametrize("shape", SHAPES)
def test_grid_tiles_the_image(shape):
    levels = np.arange(9).reshape(3, 3) * 10
    margin = 120 if shape == (1024, 1024) else 3
    m, cells = maps.grid_level_map(levels, shape, margin=margin)
    assert m.shape == shape and m.dtype == np.float32
    assert len(cells) == 9
    cover = np.zeros(shape, dtype=int)
    for cell in cells:
        x0, y0, x1, y1 = cell["cell_box"]
        cover[y0:y1, x0:x1] += 1
        assert cell["level"] == levels[cell["row"], cell["col"]]
        assert np.all(m[y0:y1, x0:x1] == cell["level"])
        assert cell["inner_box"] == (x0 + margin, y0 + margin, x1 - margin, y1 - margin)
    assert np.all(cover == 1)


def test_grid_default_margin_leaves_about_100_px():
    _, cells = maps.grid_level_map(np.zeros((3, 3)), (1024, 1024))
    for cell in cells:
        x0, y0, x1, y1 = cell["inner_box"]
        assert 100 <= x1 - x0 <= 102 and 100 <= y1 - y0 <= 102


def test_grid_margin_too_large():
    with pytest.raises(ValueError):
        maps.grid_level_map(np.zeros((4, 4)), (1024, 1024), margin=128)
    with pytest.raises(ValueError):
        maps.grid_level_map(np.zeros((2, 3)), (1024, 1024))


@pytest.mark.parametrize("as_uint8", [False, True])
def test_overlay_numbers(as_uint8):
    img = np.full((200, 300, 3), 0.5, dtype=np.float32)
    if as_uint8:
        img = (img * 255).astype(np.uint8)
    before = img.copy()
    regions = [(10, 10, 140, 190), (220.0, 100.0)]
    out = maps.overlay_numbers(img, regions, [12, 40], [24.3, float("nan")])
    assert out.shape == (200, 300, 3) and out.dtype == np.uint8
    np.testing.assert_array_equal(img, before)
    base = before if as_uint8 else (before * 255 + 0.5).astype(np.uint8)
    changed = np.any(out != base, axis=2)
    assert changed[60:140, 40:110].any()  # text in the box
    assert changed[70:110, 190:250].any()  # circle and text at the centre
    assert not changed[150:190, 200:290].any()  # far from both
    # Requested only.
    assert maps.overlay_numbers(img, regions, [12, 40]).shape == (200, 300, 3)
