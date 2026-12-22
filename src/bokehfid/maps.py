"""Defocus maps.

Phase 2: probe maps, which give image regions blur levels we choose.
Phase 3: physical maps, the blur a real lens would give (r_star, a diameter in px) from the scene's
depth, and the naive conversion from r_star to D. ``load_scene`` loads a scene for
runs and measurements (``browse.load_scene`` only serves the viewing notebook).

Every defocus map is a float32 HxW array in Genfocus units (0-100), the value before dividing by
MAX_COC, ready for ``genfocus_wrapper.run_bokeh(defocus_map=...)``. Boxes are (x0, y0, x1, y1) in
pixels, end exclusive, as in ``measure.measure_effective_blur``. Pixel (col, row) has its centre at
(col + 0.5, row + 0.5), as in ``blender/layout.py``.
"""

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from bokehfid.io import load_depth, load_exr, load_image_float, srgb_to_linear
from bokehfid.optics import Camera, coc_diameter_px
from bokehfid.validation import LOCKED_TEST_DIR

# What a map unit means to a user following the paper: BokehMe, the renderer behind Genfocus's
# training data, uses the value as a disc radius in px, so the naive (uncorrected) request for a
# blur diameter r_star is D = r_star / 2 (Phase 2 Step 6). Based on BokehMe, not on our fit.
NAIVE_UNITS = "radius"

PROBE_LEVELS = [0, 2, 4, 6, 8, 12, 16, 20, 25, 30, 40, 50, 65, 80, 100]
# Point boards stop at 40. If map units are a radius, D draws a disc of about 2*D px, and the
# 100 px window of measure_disc holds discs up to D of about 48 (Phase 2 Step 1, phase2.md).
POINT_LEVELS = [level for level in PROBE_LEVELS if level <= 40]
# Inner margin of a grid cell. A neighbour at D = 100 blurs about 100 px into the cell (radius
# hypothesis), plus about 20 px because the map reaches BokehNet in 16 px latent tokens, so a
# step in the map is soft. On a 3x3 grid at 1024 px this leaves inner patches of about 101 px.
GRID_MARGIN_PX = 120


def check_not_test(scene_dir, unlock_test: bool = False) -> Path:
    """The resolved scene folder; refuses the test scenes, which are locked until Phase 5.

    ``unlock_test`` is only for Phase 5's evaluation (``evaluation.ensure_unlocked`` checks that the
    protocol is committed first); nothing else should pass it.
    """
    scene_dir = Path(scene_dir).resolve()
    if not unlock_test and (scene_dir == LOCKED_TEST_DIR or LOCKED_TEST_DIR in scene_dir.parents):
        raise ValueError(f"{scene_dir}: the test scenes are locked until Phase 5")
    return scene_dir


def load_scene(scene_dir, with_depth: bool = True, unlock_test: bool = False) -> dict:
    """A rendered scene. Refuses the locked test scenes.

    Returns a dict:
        dir: the resolved folder.
        meta: its meta.json.
        aif: the all-in-focus 8-bit sRGB PNG, float in [0, 1]. This is the image BokehNet gets.
        aif_lin: ``aif`` in linear light, the sharp reference for measuring BokehNet's output
            (as in Phase 2, so readings compare with the curve).
        cam: the scene's Camera.
        depth_planar: planar depth in metres, inf where there is no object. None with
            ``with_depth=False``, for probe runs, where depth plays no role.
        gt: function, config name -> Blender's render with that lens, linear float (EXR).
    """
    scene_dir = check_not_test(scene_dir, unlock_test)
    meta = json.loads((scene_dir / "meta.json").read_text(encoding="utf-8"))
    camera = meta["camera"]
    aif = load_image_float(scene_dir / "aif.png")

    def gt(config: str) -> np.ndarray:
        return load_exr(scene_dir / f"gt_{config}.exr")

    return {"dir": scene_dir, "meta": meta, "aif": aif, "aif_lin": srgb_to_linear(aif),
            "cam": Camera(camera["f_mm"], camera["sensor_mm"], camera["width_px"],
                          camera["height_px"]),
            "depth_planar": load_depth(scene_dir) if with_depth else None, "gt": gt}


def physical_r_star(depth_planar_m, focus_m: float, N: float, cam: Camera) -> np.ndarray:
    """Desired blur diameter per pixel (px, float32): what a thin lens would give at that depth.

    Background pixels (depth inf) get the blur of a point at infinity, which is finite:
    K / focus_m, at most 26.3 px in our configs. They hold no object, so leave them out of any
    metric (``np.isfinite(depth_planar_m)`` is the mask of real pixels).
    """
    return coc_diameter_px(depth_planar_m, focus_m, N, cam).astype(np.float32)


def naive_defocus(r_star) -> np.ndarray:
    """The uncorrected request: trust the map's units, D = r_star / 2 for a radius. In [0, 100]."""
    if NAIVE_UNITS not in ("radius", "diameter"):
        raise ValueError(f"NAIVE_UNITS must be radius or diameter, got {NAIVE_UNITS!r}")
    D = np.asarray(r_star, dtype=np.float32) / (2 if NAIVE_UNITS == "radius" else 1)
    return np.clip(D, 0, 100)


def assign_levels(n_regions: int, rng: np.random.Generator, levels=PROBE_LEVELS,
                  start: int = 0) -> np.ndarray:
    """Levels for ``n_regions`` regions, spread over ``levels`` as evenly as possible, shuffled.

    Region i gets ``levels[(start + i) % len(levels)]`` before shuffling, so within one call the
    counts of any two levels differ by at most 1. Consecutive calls that continue the cycle
    (``start`` = number of regions handed out so far) stay balanced together.

    For the two 3x3 shuffles of one card, draw all 18 cells in one call
    (``assign_levels(18, rng, start=18 * card)``) and split the result into two grids of 9.
    Both runs then cover all 15 levels together, and each run holds a random mix of low and
    high levels. Two separate calls with start 0 and 9 would put levels 0-30 in one run and the
    high ones in the other.
    """
    if n_regions < 0:
        raise ValueError("n_regions must be >= 0")
    levels = np.asarray(levels, dtype=np.float32)
    picked = levels[(start + np.arange(n_regions)) % len(levels)]
    return rng.permutation(picked)


def constant_map(level: float, shape) -> np.ndarray:
    """The whole map at one level."""
    return np.full(shape, level, dtype=np.float32)


def voronoi_level_map(centers_px, levels, shape) -> tuple[np.ndarray, np.ndarray]:
    """Each pixel gets the level of its nearest centre.

    Args:
        centers_px: (n, 2) centres as (x, y) in pixels, e.g. a point board's ``center_px``.
        levels: n levels, one per centre.
        shape: (H, W).

    Returns:
        (map, region_id): float32 levels and int32 index of the nearest centre, both HxW.
    """
    centers = np.asarray(centers_px, dtype=np.float64).reshape(-1, 2)
    levels = np.asarray(levels, dtype=np.float32)
    if len(centers) == 0 or len(levels) != len(centers):
        raise ValueError(f"need one level per centre, got {len(levels)} for {len(centers)}")
    height, width = shape
    xs = np.arange(width) + 0.5
    region_id = np.empty((height, width), dtype=np.int32)
    dx2 = (xs[None, :] - centers[:, 0:1]) ** 2  # (n, W)
    chunk = 64
    for y0 in range(0, height, chunk):
        ys = np.arange(y0, min(y0 + chunk, height)) + 0.5
        dy2 = (ys[None, :] - centers[:, 1:2]) ** 2  # (n, rows)
        distances = dy2[:, :, None] + dx2[:, None, :]  # (n, rows, W)
        region_id[y0:y0 + len(ys)] = np.argmin(distances, axis=0)
    return levels[region_id], region_id


def grid_level_map(levels_grid, shape, margin: int = GRID_MARGIN_PX) -> tuple[np.ndarray, list]:
    """An n x n grid of cells, each at one level, with an inner box for measuring.

    Args:
        levels_grid: (n, n) levels, [row][col].
        shape: (H, W).
        margin: pixels between a cell's edge and its inner box, so blur from a neighbouring cell
            does not reach the inner box.

    Returns:
        (map, cells): cells is a list of dicts (row, col, level, cell_box, inner_box), row-major.

    Raises:
        ValueError: the margin leaves no inner box.
    """
    grid = np.asarray(levels_grid, dtype=np.float32)
    if grid.ndim != 2 or grid.shape[0] != grid.shape[1]:
        raise ValueError(f"levels_grid must be n x n, got shape {grid.shape}")
    n = grid.shape[0]
    height, width = shape
    xs = [round(k * width / n) for k in range(n + 1)]
    ys = [round(k * height / n) for k in range(n + 1)]
    out = np.empty((height, width), dtype=np.float32)
    cells = []
    for row in range(n):
        for col in range(n):
            x0, x1, y0, y1 = xs[col], xs[col + 1], ys[row], ys[row + 1]
            inner = (x0 + margin, y0 + margin, x1 - margin, y1 - margin)
            if inner[0] >= inner[2] or inner[1] >= inner[3]:
                raise ValueError(f"a {margin} px margin leaves no inner box in a "
                                 f"{x1 - x0}x{y1 - y0} px cell")
            level = float(grid[row, col])
            out[y0:y1, x0:x1] = level
            cells.append({"row": row, "col": col, "level": level,
                          "cell_box": (x0, y0, x1, y1), "inner_box": inner})
    return out, cells


def _font(size: int):
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf", size)
    except OSError:
        try:
            return ImageFont.truetype("arialbd.ttf", size)
        except OSError:
            return ImageFont.load_default()


def _fmt(value) -> str:
    if value is None or math.isnan(float(value)):
        return "–"
    return f"{float(value):.1f}".removesuffix(".0")


def overlay_numbers(img, boxes_or_centers, requested, measured=None,
                    font_size: int = 18) -> np.ndarray:
    """A copy of ``img`` with "req / meas" printed on each region, for looking.

    Args:
        img: HxWx3 (or HxW) image, float in [0, 1] or uint8.
        boxes_or_centers: per region, a box (x0, y0, x1, y1), drawn as a rectangle with the
            text at its centre, or a centre (x, y), drawn as a small circle with the text above.
        requested: requested level per region.
        measured: measured blur per region; None or NaN (a failed measurement) prints "–".
            Omit it to print the requested levels only.

    Returns:
        HxWx3 uint8 image.
    """
    arr = np.asarray(img)
    if arr.dtype != np.uint8:
        arr = (np.clip(arr, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    canvas = Image.fromarray(np.ascontiguousarray(arr[:, :, :3]))
    draw = ImageDraw.Draw(canvas)
    font = _font(font_size)
    show_measured = measured is not None
    if not show_measured:
        measured = [None] * len(requested)
    if not len(boxes_or_centers) == len(requested) == len(measured):
        raise ValueError("boxes_or_centers, requested and measured must have the same length")
    for region, req, meas in zip(boxes_or_centers, requested, measured):
        region = [float(v) for v in region]
        text = f"{_fmt(req)} / {_fmt(meas)}" if show_measured else _fmt(req)
        if len(region) == 4:
            x0, y0, x1, y1 = region
            draw.rectangle((x0, y0, x1 - 1, y1 - 1), outline=(255, 255, 0), width=2)
            anchor_xy, anchor = ((x0 + x1) / 2, (y0 + y1) / 2), "mm"
        elif len(region) == 2:
            x, y = region
            draw.ellipse((x - 6, y - 6, x + 6, y + 6), outline=(255, 255, 0), width=2)
            anchor_xy, anchor = (x, y - 10), "mb"
        else:
            raise ValueError(f"a region must be a box (4 numbers) or a centre (2), got {region}")
        draw.text(anchor_xy, text, fill=(255, 255, 255), font=font, anchor=anchor,
                  stroke_width=2, stroke_fill=(0, 0, 0))
    return np.asarray(canvas)
