"""Phase 2 probe runs: build a probe map for a calibration scene and measure what BokehNet drew.

A probe run hands BokehNet a map we designed (depth plays no role) and measures the blur in every
region. Point boards get a Voronoi map, one level per sphere, measured with ``measure_disc``.
Texture cards get a 3x3 grid, measured with ``measure_effective_blur`` on each cell's inner box.
Either kind can also get a constant map.

The levels depend on the scene and the shuffle number only, not on the run seed. The seeds of one
shuffle therefore repeat exactly the same map, and their spread is BokehNet's own randomness.

No torch here, so this module can be tested without the model.
"""

from pathlib import Path

import numpy as np

from bokehfid.maps import (
    POINT_LEVELS,
    PROBE_LEVELS,
    assign_levels,
    constant_map,
    grid_level_map,
    voronoi_level_map,
)
from bokehfid.measure import DEFAULT_D_GRID, measure_disc, measure_effective_blur_boxes
from bokehfid.validation import LOCKED_TEST_DIR, WINDOW_PX

GRID_N = 3
# A constant map has no neighbouring levels whose blur could leak in, so its measuring boxes only
# keep away from the image border and cell edges a little. Larger boxes hold more texture, which
# makes the ruler's minimum deeper at high D. Inner boxes are then about 261 px.
CONST_MARGIN_PX = 40
N_SHUFFLES = 2
MAP_TYPES = ("voronoi", "grid", "const")
COLUMNS = ("region", "x", "y", "D", "r", "r_aif", "confidence", "texture_energy", "status")
SHAPE = (1024, 1024)


def check_not_test(scene_dir) -> Path:
    """The resolved scene folder; refuses the test scenes, which are locked until Phase 5."""
    scene_dir = Path(scene_dir).resolve()
    if scene_dir == LOCKED_TEST_DIR or LOCKED_TEST_DIR in scene_dir.parents:
        raise ValueError(f"{scene_dir}: the test scenes are locked until Phase 5")
    return scene_dir


def probe_levels(n_regions: int, scene_seed: int, shuffle: int, levels=PROBE_LEVELS) -> np.ndarray:
    """The levels of one shuffle of one scene.

    Both shuffles of a scene are drawn in one ``assign_levels`` call and then split, so together
    they are balanced over ``levels``, and each holds a random mix of low and high levels. The
    cycle starts where the previous scene's left off, so scenes stay balanced together too.
    """
    if not 0 <= shuffle < N_SHUFFLES:
        raise ValueError(f"shuffle must be in 0..{N_SHUFFLES - 1}, got {shuffle}")
    total = N_SHUFFLES * n_regions
    rng = np.random.default_rng(scene_seed)
    both = assign_levels(total, rng, levels, start=total * scene_seed)
    return both[shuffle * n_regions:(shuffle + 1) * n_regions]


def _grid_regions(cells) -> list[dict]:
    return [{"id": f"cell_{c['row']}{c['col']}", "D": c["level"], "box": c["inner_box"]}
            for c in cells]


def build_probe(meta: dict, map_type: str, shuffle: int = 0, level=None, shape=SHAPE) -> dict:
    """The probe map and its measuring regions for one scene.

    Args:
        meta: the scene's meta.json. Its ``kind`` is "points" or "card", its ``seed`` picks the
            levels together with ``shuffle``.
        map_type: "voronoi" (point boards), "grid" (cards) or "const" (either; needs ``level``).
        shuffle: which of the scene's two level shuffles (voronoi and grid only).
        level: the constant map's level.
        shape: (H, W).

    Returns:
        {"map": float32 HxW, "map_type", "kind", "regions"}, where each region is
        {"id", "D", "center": (x, y)} on boards or {"id", "D", "box": (x0, y0, x1, y1)} on cards.
        Card regions are the inner boxes of a 3x3 grid: 120 px inside each cell for grid maps,
        CONST_MARGIN_PX for constant maps, which have no neighbouring levels to keep out.
    """
    kind = meta["kind"]
    if kind not in ("points", "card"):
        raise ValueError(f"probe runs use point boards and cards, not {kind!r} scenes")
    if map_type not in MAP_TYPES:
        raise ValueError(f"map_type must be one of {MAP_TYPES}, got {map_type!r}")
    if (map_type == "const") != (level is not None):
        raise ValueError("a constant map needs a level, and only a constant map takes one")
    if map_type == "voronoi" and kind != "points":
        raise ValueError("Voronoi maps are for point boards")
    if map_type == "grid" and kind != "card":
        raise ValueError("grid maps are for cards")

    if kind == "points":
        spheres = meta["spheres"]
        centers = [tuple(s["center_px"]) for s in spheres]
        if map_type == "voronoi":
            levels = probe_levels(len(spheres), meta["seed"], shuffle, POINT_LEVELS)
            probe_map, _ = voronoi_level_map(centers, levels, shape)
        else:
            levels = np.full(len(spheres), level, dtype=np.float32)
            probe_map = constant_map(level, shape)
        regions = [{"id": f"sphere_{s['id']}", "D": float(d), "center": c}
                   for s, c, d in zip(spheres, centers, levels)]
    else:
        if map_type == "grid":
            levels = probe_levels(GRID_N * GRID_N, meta["seed"], shuffle)
            probe_map, cells = grid_level_map(levels.reshape(GRID_N, GRID_N), shape)
        else:
            _, cells = grid_level_map(np.full((GRID_N, GRID_N), level), shape,
                                      margin=CONST_MARGIN_PX)
            probe_map = constant_map(level, shape)
        regions = _grid_regions(cells)
    return {"map": probe_map, "map_type": map_type, "kind": kind, "regions": regions}


def _row(region, **values) -> dict:
    row = dict.fromkeys(COLUMNS)
    if "center" in region:
        x, y = region["center"]
    else:
        x0, y0, x1, y1 = region["box"]
        x, y = (x0 + x1) / 2, (y0 + y1) / 2
    row.update(region=region["id"], x=x, y=y, D=region["D"], **values)
    return row


def _disc(img_lin, center):
    """(diameter, status, fit). A sphere is there, so finding nothing is a failure too."""
    try:
        fit = measure_disc(img_lin, center, WINDOW_PX)
    except ValueError as error:
        return None, f"failed: {error}", None
    if fit["diameter_px"] <= 0:
        return None, "failed: nothing above the background", fit
    return fit["diameter_px"], "ok", fit


def measure_probe(aif_lin, out_lin, probe: dict, d_grid=None, details: bool = False):
    """One row (see COLUMNS) per region of the probe, measured in linear light.

    Boards: ``r`` is the disc diameter in the output, ``r_aif`` the same measurement on the sharp
    image (the sphere's own size). A disc that does not fit its window, or that cannot be found,
    gets ``r = None`` and a status starting with "failed".
    Cards: ``r`` is the effective disc blur of the inner box, with its confidence and texture
    energy. ``d_grid`` is passed to the texture ruler (default: its own grid).

    With ``details=True`` returns (rows, details), one dict per region with what the ruler saw,
    for the figures: on boards ``plateau`` and ``background`` of the output disc (None when
    measure_disc raised), on cards ``d_grid`` and ``err_curve``.
    """
    regions = probe["regions"]
    rows, extra = [], []
    if probe["kind"] == "points":
        for region in regions:
            r, status, fit = _disc(out_lin, region["center"])
            r_aif, _, _ = _disc(aif_lin, region["center"])
            rows.append(_row(region, r=r, r_aif=r_aif, status=status))
            extra.append({"plateau": fit["plateau"] if fit else None,
                          "background": fit["background"] if fit else None})
    else:
        grid = DEFAULT_D_GRID if d_grid is None else np.asarray(d_grid, dtype=np.float64)
        fits = measure_effective_blur_boxes(aif_lin, [out_lin], [reg["box"] for reg in regions],
                                            grid)[0]
        for region, fit in zip(regions, fits):
            rows.append(_row(region, r=fit["d_eff"], confidence=fit["confidence"],
                             texture_energy=fit["texture_energy"], status="ok"))
            extra.append({"d_grid": grid, "err_curve": fit["err_curve"]})
    return (rows, extra) if details else rows


def region_marks(probe: dict) -> list[tuple]:
    """Per region, the centre or box to draw with ``maps.overlay_numbers``."""
    return [reg["center"] if "center" in reg else reg["box"] for reg in probe["regions"]]


def parse_run_spec(spec: str) -> tuple[str, str, float | None]:
    """"SCENE:MAP" or "SCENE:const:LEVEL" -> (scene, map_type, level).

    Split from the right, so a scene path may itself contain a colon.
    """
    parts = spec.split(":")
    if len(parts) >= 2 and parts[-1] in MAP_TYPES:
        scene, map_type, level = ":".join(parts[:-1]), parts[-1], None
    elif len(parts) >= 3 and parts[-2] in MAP_TYPES:
        scene, map_type = ":".join(parts[:-2]), parts[-2]
        try:
            level = float(parts[-1])
        except ValueError:
            raise ValueError(f"{spec!r}: the level {parts[-1]!r} is not a number") from None
    else:
        raise ValueError(f"{spec!r}: expected SCENE:MAP or SCENE:const:LEVEL, MAP one of "
                         f"{MAP_TYPES}")
    if not scene:
        raise ValueError(f"{spec!r}: no scene")
    if (map_type == "const") != (level is not None):
        raise ValueError(f"{spec!r}: a level goes with const, and const needs one")
    return scene, map_type, level
