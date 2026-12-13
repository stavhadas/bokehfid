"""Phase 1 Step 6: compare the ruler's readings on Blender renders with the blur formula.

The choices below were fixed before any result was seen.
"""

import json
import math
from pathlib import Path

import numpy as np

from bokehfid.io import load_exr
from bokehfid.measure import measure_disc, measure_effective_blur_boxes
from bokehfid.optics import Camera, coc_diameter_px

# The window does not depend on the expected value. Discs reach at most 35 px from their centre
# and the nearest neighbour's disc starts more than 80 px away.
WINDOW_PX = 100
PATCH_PX = 64
# Texture patches stay this far inside each plane, away from its blurred edges.
SHRINK_PX = 40
MIN_CONFIDENCE = 0.5
# Below this the blur is a few pixels and pixelization dominates; reported separately.
SMALL_PX = 4.0

LOCKED_TEST_DIR = Path(__file__).resolve().parents[2] / "data" / "scenes" / "test"

COLUMNS = ("scene", "kind", "config", "object", "patch_x", "patch_y", "depth", "side", "coc",
           "expected", "measured", "confidence", "texture_energy", "used")


def patch_boxes(bbox, patch: int = PATCH_PX, shrink: int = SHRINK_PX) -> list[tuple]:
    """Non-overlapping (x0, y0, x1, y1) patches fully inside ``bbox`` shrunk by ``shrink``."""
    x0, y0, x1, y1 = bbox
    return [(x, y, x + patch, y + patch)
            for y in range(y0 + shrink, y1 - shrink - patch + 1, patch)
            for x in range(x0 + shrink, x1 - shrink - patch + 1, patch)]


def _camera(meta) -> Camera:
    camera = meta["camera"]
    return Camera(camera["f_mm"], camera["sensor_mm"], camera["width_px"], camera["height_px"])


def _row(meta, config, obj, depth, coc, expected, measured, **extra) -> dict:
    row = dict.fromkeys(COLUMNS)
    row.update(scene=meta["scene_id"], kind=meta["kind"], config=config["name"], object=obj,
               depth=depth, side="front" if depth < config["focus_m"] else "behind", coc=coc,
               expected=expected, measured=measured, **extra)
    return row


def _point_rows(scene_dir: Path, meta: dict) -> list[dict]:
    """One row per sphere and config. A disc that cannot be measured has measured = None."""
    camera, rows = _camera(meta), []
    for config in meta["configs"]:
        image = load_exr(scene_dir / f"gt_{config['name']}.exr")
        for sphere in meta["spheres"]:
            depth = sphere["depth_m"]
            coc = float(coc_diameter_px(depth, config["focus_m"], config["N"], camera))
            try:
                diameter = measure_disc(image, sphere["center_px"], WINDOW_PX)["diameter_px"]
            except ValueError as error:
                print(f"  {config['name']} sphere {sphere['id']}: {error}")
                diameter = 0.0
            # A sphere is there, so finding nothing is a failure too.
            measured = diameter if diameter > 0 else None
            rows.append(_row(meta, config, f"sphere_{sphere['id']}", depth, coc,
                             math.hypot(coc, sphere["diameter_px"]), measured,
                             used=measured is not None))
    return rows


def _texture_rows(scene_dir: Path, meta: dict) -> list[dict]:
    """One row per patch and config."""
    camera = _camera(meta)
    patches = [(plane, box) for plane in meta["planes"] for box in patch_boxes(plane["bbox_px"])]
    outputs = [load_exr(scene_dir / f"gt_{config['name']}.exr") for config in meta["configs"]]
    fits = measure_effective_blur_boxes(load_exr(scene_dir / "aif.exr"), outputs,
                                        [box for _, box in patches])
    rows = []
    for config, config_fits in zip(meta["configs"], fits):
        for (plane, box), fit in zip(patches, config_fits):
            depth = plane["depth_m"]
            coc = float(coc_diameter_px(depth, config["focus_m"], config["N"], camera))
            rows.append(_row(meta, config, f"plane_{plane['id']}", depth, coc, coc, fit["d_eff"],
                             patch_x=box[0], patch_y=box[1], confidence=fit["confidence"],
                             texture_energy=fit["texture_energy"],
                             used=fit["confidence"] >= MIN_CONFIDENCE))
    return rows


def validate_scene(scene_dir) -> list[dict]:
    """Rows (see COLUMNS) for every config listed in the scene's meta.json."""
    scene_dir = Path(scene_dir).resolve()
    if scene_dir == LOCKED_TEST_DIR or LOCKED_TEST_DIR in scene_dir.parents:
        raise ValueError(f"{scene_dir}: the test scenes are locked until Phase 5")
    meta = json.loads((scene_dir / "meta.json").read_text(encoding="utf-8"))
    builders = {"points": _point_rows, "texture": _texture_rows}
    return builders[meta["kind"]](scene_dir, meta)


def relative_error(row) -> float:
    """Signed (measured - expected) / expected."""
    return (row["measured"] - row["expected"]) / row["expected"]


def summarise(rows: list[dict]) -> list[dict]:
    """Median errors per kind, for expected blur of at least SMALL_PX and below it.

    Only used rows with a positive expected value count. ``failed`` counts discs that could not
    be measured, ``dropped`` texture patches under the confidence limit.
    """
    table = []
    for kind in sorted({row["kind"] for row in rows}):
        for label, small in ((f">= {SMALL_PX:g} px", False), (f"< {SMALL_PX:g} px", True)):
            group = [r for r in rows if r["kind"] == kind and (r["expected"] < SMALL_PX) == small]
            errors = [relative_error(r) for r in group if r["used"] and r["expected"] > 0]
            table.append({
                "kind": kind,
                "expected": label,
                "n": len(errors),
                "failed": sum(r["measured"] is None for r in group),
                "dropped": sum(r["measured"] is not None and not r["used"] for r in group),
                "median_abs_error": float(np.median(np.abs(errors))) if errors else None,
                "median_signed_error": float(np.median(errors)) if errors else None,
            })
    return table


def format_summary(table: list[dict]) -> str:
    def percent(value, sign=""):
        return "-" if value is None else f"{100 * value:{sign}.1f}%"

    lines = [f"{'kind':8s} {'expected':9s} {'n':>5s} {'failed':>6s} {'dropped':>7s} "
             f"{'median |error|':>15s} {'median error':>13s}"]
    for row in table:
        lines.append(f"{row['kind']:8s} {row['expected']:9s} {row['n']:5d} {row['failed']:6d} "
                     f"{row['dropped']:7d} {percent(row['median_abs_error']):>15s} "
                     f"{percent(row['median_signed_error'], '+'):>13s}")
    return "\n".join(lines)
