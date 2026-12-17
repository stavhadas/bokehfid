"""Phase 2 probe runs: build a probe map for a calibration scene and measure what BokehNet drew.

A probe run hands BokehNet a map we designed (depth plays no role) and measures the blur in every
region. Point boards get a Voronoi map, one level per sphere, measured with ``measure_disc``.
Texture cards get a 3x3 grid, measured with ``measure_effective_blur`` on each cell's inner box.
Either kind can also get a constant map.

Since Step 3, the response curve comes from texture only (BokehNet does not blur point lights
into discs), so grid maps use levels up to 40 and constant maps carry 50-100. The Step 4 sweep is
planned here too (``sweep_plan``), so that scripts/sweep_probe.py only runs it.

The levels depend on the scene and the shuffle number only, not on the run seed. The seeds of one
shuffle therefore repeat exactly the same map, and their spread is BokehNet's own randomness.

No torch here, so this module can be tested without the model.
"""

from pathlib import Path

import csv
import json

import numpy as np

from bokehfid.maps import (
    POINT_LEVELS,
    PROBE_LEVELS,
    assign_levels,
    constant_map,
    grid_level_map,
    voronoi_level_map,
)
from bokehfid.io import load_image_float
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
# Grid cells are 101 px boxes, which can't measure blurs much above 100 px (they come out flat),
# so grid maps stop at 40 (r about 80 px). Levels 50-100 are measured with constant maps.
GRID_LEVELS = [level for level in PROBE_LEVELS if level <= 40]
CONST_LEVELS = [level for level in PROBE_LEVELS if level > 40]
UNMEASURED = "unmeasured: error minimum at the end of the trial range"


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
            levels = probe_levels(GRID_N * GRID_N, meta["seed"], shuffle, GRID_LEVELS)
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
    energy. ``d_grid`` is passed to the texture ruler (default: its own grid). If the error is
    lowest at the largest trial diameter, the box was blurred flat and the true blur may be
    anywhere above it: ``r = None`` and status UNMEASURED (its confidence is meaningless then).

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
            at_end = int(np.argmin(fit["err_curve"])) == len(grid) - 1
            rows.append(_row(region, r=None if at_end else fit["d_eff"],
                             confidence=fit["confidence"], texture_energy=fit["texture_energy"],
                             status=UNMEASURED if at_end else "ok"))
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


# --- running a probe -----------------------------------------------------------------------------

def load_scene(scene_dir) -> tuple[Path, dict, np.ndarray]:
    """(resolved folder, meta.json, AIF). The AIF is the 8-bit sRGB PNG, float in [0, 1]: the
    image BokehNet gets. Refuses the locked test scenes."""
    scene_dir = check_not_test(scene_dir)
    meta = json.loads((scene_dir / "meta.json").read_text(encoding="utf-8"))
    return scene_dir, meta, load_image_float(scene_dir / "aif.png")


def execute(pipe, aif, probe_map, seed: int, steps: int = 28, tiled: bool = True):
    """Run BokehNet on one probe map: (output, info with "seconds" and "peak_memory_bytes")."""
    from bokehfid.genfocus_wrapper import run_bokeh  # torch only here

    return run_bokeh(pipe, aif, probe_map, seed=seed, steps=steps, tiled=tiled, return_info=True)


# --- the Step 4 sweep ----------------------------------------------------------------------------

SWEEP_CARDS = ("card_00", "card_01", "card_02", "card_03")
SWEEP_SEEDS = (0, 1, 2)
TILING_CARDS = ("card_00", "card_01")
TILING_LEVELS = (10, 30, 65)
SWEEP_COLUMNS = ("run_id", "scene", "kind", "map_type", "shuffle", "level", "seed", "tiled",
                 "region", "x", "y", "D", "r", "confidence", "texture_energy", "status")


def run_id(scene: str, map_type: str, seed: int, tiled: bool = True, shuffle: int = 0,
           level=None) -> str:
    """A run's name, e.g. card_00_grid_sh1_s2 or card_01_const_L65_s0_untiled."""
    name = f"{scene}_{map_type}"
    name += f"_L{level:g}" if map_type == "const" else f"_sh{shuffle}"
    name += f"_s{seed}"
    return name if tiled else name + "_untiled"


def sweep_plan() -> list[dict]:
    """Every run of the Phase 2 sweep, in a fixed order (see phase2.md, Step 4).

    - grid: 4 cards x 2 shuffles x 3 seeds, levels 0-40;
    - const: 4 cards x (50, 65, 80, 100) x seed 0;
    - tiling: constant D = 10, 30, 65 on 2 cards, tiled and untiled, seed 0.
    A run that two parts share (tiled constant 65 on card_00 and card_01) is listed once, with
    both parts in ``parts``.
    """
    runs: dict[str, dict] = {}

    def add(part, scene, map_type, seed, tiled=True, shuffle=0, level=None):
        rid = run_id(scene, map_type, seed, tiled, shuffle, level)
        if rid in runs:
            runs[rid]["parts"].append(part)
            return
        runs[rid] = {"run_id": rid, "scene": scene, "map_type": map_type, "seed": seed,
                     "tiled": tiled, "shuffle": shuffle if map_type != "const" else None,
                     "level": level, "parts": [part]}

    for scene in SWEEP_CARDS:
        for shuffle in range(N_SHUFFLES):
            for seed in SWEEP_SEEDS:
                add("grid", scene, "grid", seed, shuffle=shuffle)
    for scene in SWEEP_CARDS:
        for level in CONST_LEVELS:
            add("const", scene, "const", 0, level=float(level))
    for scene in TILING_CARDS:
        for level in TILING_LEVELS:
            for tiled in (True, False):
                add("tiling", scene, "const", 0, tiled=tiled, level=float(level))
    return list(runs.values())


def sweep_rows(run: dict, kind: str, rows: list[dict]) -> list[dict]:
    """measure_probe rows with the run's columns added, in SWEEP_COLUMNS order."""
    out = []
    for row in rows:
        record = dict.fromkeys(SWEEP_COLUMNS)
        record.update({key: row[key] for key in SWEEP_COLUMNS if key in row})
        record.update(run_id=run["run_id"], scene=run["scene"], kind=kind,
                      map_type=run["map_type"], shuffle=run["shuffle"], level=run["level"],
                      seed=run["seed"], tiled=run["tiled"])
        out.append(record)
    return out


def _fmt(value):
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.4f}"
    return value


def write_csv(path, rows, columns=SWEEP_COLUMNS):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows({key: _fmt(row.get(key)) for key in columns} for row in rows)


def run_done(run_dir) -> bool:
    """A run is complete once its run.json exists: it is written last."""
    return (Path(run_dir) / "run.json").is_file()


def collect_samples(sweep_dir, out_csv) -> int:
    """Rebuild the sweep's samples.csv from the finished runs' own CSVs, in plan order.

    Rebuilding (rather than appending) means a run killed half-way never leaves partial or
    duplicate rows. Returns the number of rows written.
    """
    sweep_dir = Path(sweep_dir)
    rows = []
    for run in sweep_plan():
        run_dir = sweep_dir / run["run_id"]
        if not run_done(run_dir):
            continue
        with (run_dir / "samples.csv").open(newline="", encoding="utf-8") as handle:
            rows += list(csv.DictReader(handle))
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_csv.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SWEEP_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(out_csv)
    return len(rows)
