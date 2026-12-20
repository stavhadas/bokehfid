"""Closed loop: did BokehNet draw the blur we wanted? (Phase 3)

Measures the textured planes of a calibration scene on several images (Blender's ground truth,
BokehNet without correction, BokehNet with a correction) and compares them with r_star, the blur a
thin lens would give. No torch here, so it can be tested without the model.
"""

import numpy as np

from bokehfid.measure import DEFAULT_D_GRID, measure_effective_blur_boxes
from bokehfid.optics import signed_coc_px
from bokehfid.validation import patch_boxes

# The Phase 2 rule for a usable reading, so that readings compare with the response curve.
CONF_MIN = 0.7


def plane_patches(meta: dict) -> list[dict]:
    """Measuring patches of every plane: {"plane", "box"}. 64 px squares, 40 px from its edges,
    as in Phase 1."""
    return [{"plane": plane["id"], "box": box}
            for plane in meta["planes"] for box in patch_boxes(plane["bbox_px"])]


def measure_planes(sharp_lin, images_lin: dict, patches, d_grid=None) -> list[dict]:
    """One reading per patch and image: {"plane", "box", "image", "r", "confidence", "used"}.

    Args:
        sharp_lin: the sharp image the others are blurred versions of, in linear light.
        images_lin: name -> blurred image, linear light.
        patches: from :func:`plane_patches`.
        d_grid: trial diameters of the ruler (default: its own).

    ``used`` is False when the confidence is under CONF_MIN, or when the best fit lies at the end
    of the trial range: the patch is then blurred flat and its blur may be anything above.
    """
    grid = DEFAULT_D_GRID if d_grid is None else np.asarray(d_grid, dtype=np.float64)
    fits = measure_effective_blur_boxes(sharp_lin, list(images_lin.values()),
                                        [p["box"] for p in patches], grid)
    readings = []
    for name, image_fits in zip(images_lin, fits):
        for patch, fit in zip(patches, image_fits):
            at_end = int(np.argmin(fit["err_curve"])) == len(grid) - 1
            readings.append({**patch, "image": name, "r": fit["d_eff"],
                             "confidence": fit["confidence"],
                             "used": bool(fit["confidence"] >= CONF_MIN and not at_end)})
    return readings


def plane_table(meta: dict, config: dict, cam, r_star, defocus: dict, readings) -> list[dict]:
    """One row per plane: what we wanted, what we asked for and what each image shows.

    Args:
        config: {"focus_m", "N", ...}.
        r_star: the desired blur map the runs were built from.
        defocus: method name -> its defocus map.
        readings: from :func:`measure_planes`.

    Columns: plane, depth, side, r_star, D_<method>, and per image r_<name> (median over the used
    patches, None if there are none) and n_<name> (how many were used). ``r_star`` and ``D_`` are
    read from the maps, not recomputed, so a map that does not fit the scene shows up here.

    Raises:
        ValueError: r_star on a plane differs from the thin-lens value at the plane's depth.
    """
    rows = []
    for plane in meta["planes"]:
        x0, y0, x1, y1 = plane["bbox_px"]
        inside = (slice(y0 + 2, y1 - 2), slice(x0 + 2, x1 - 2))
        signed = float(signed_coc_px(plane["depth_m"], config["focus_m"], config["N"], cam))
        wanted = float(np.median(np.asarray(r_star)[inside]))
        if abs(wanted - abs(signed)) > 0.05 + 0.01 * abs(signed):
            raise ValueError(f"plane {plane['id']}: the r* map says {wanted:.2f} px, the thin lens "
                             f"at {plane['depth_m']:.2f} m says {abs(signed):.2f} px")
        row = {"plane": plane["id"], "depth": plane["depth_m"],
               "side": "front" if signed < 0 else "behind", "r_star": wanted}
        for name, D in defocus.items():
            row[f"D_{name}"] = float(np.median(np.asarray(D)[inside]))
        for name in dict.fromkeys(r["image"] for r in readings):
            used = [r["r"] for r in readings
                    if r["image"] == name and r["plane"] == plane["id"] and r["used"]]
            row[f"r_{name}"] = float(np.median(used)) if used else None
            row[f"n_{name}"] = len(used)
        rows.append(row)
    return rows


def pick_insets(rows) -> list[tuple[str, dict]]:
    """Up to three different planes worth a close look: [(label, row)].

    The plane with the least blur (near focus), then, among the others, the one with the most blur
    in front of focus and the farthest one behind it.
    """
    near = min(rows, key=lambda row: row["r_star"])
    others = [row for row in rows if row is not near]
    front = [row for row in others if row["side"] == "front"]
    behind = [row for row in others if row["side"] == "behind"]
    picked = []
    if front:
        picked.append(("front of focus", max(front, key=lambda row: row["r_star"])))
    picked.append(("near focus", near))
    if behind:
        picked.append(("far behind", max(behind, key=lambda row: row["depth"])))
    return picked


# --- all calibration scenes (Step 4) ---

LOOP_COLUMNS = ("scene", "kind", "config", "method", "object", "patch_x", "patch_y", "depth",
                "side", "r_star", "D", "r", "r_gt", "confidence")


def plane_medians(df):
    """One row per plane, lens setting and method, from closed_loop.csv's texture patches.

    Patches of one plane share a texture, a depth and an image, so they are not independent: the
    plane is the unit that counts. r and r_gt are medians over the usable patches (NaN if none).
    """
    texture = df[df.kind == "texture"]
    keys = ["scene", "config", "object", "side", "method"]
    return texture.groupby(keys, as_index=False).agg(
        depth=("depth", "first"), r_star=("r_star", "median"), D=("D", "median"),
        r=("r", "median"), r_gt=("r_gt", "median"), n=("r", "count"))


def error_table(planes, by=None, min_relative_px: float = 4.0):
    """Errors against r_star per method, over the planes every method could measure.

    Args:
        planes: from :func:`plane_medians`.
        by: optional column to split on, e.g. "side".
        min_relative_px: relative errors use only planes with at least this r_star. Nearly sharp
            planes would give huge percentages for errors of a pixel or two.

    Columns: n (planes), median_abs and mean_abs (px), bias (mean signed error, px),
    median_rel (median of |r - r*| / r*).
    """
    keys = ["scene", "config", "object"]
    wide = planes.pivot(index=keys, columns="method", values="r")
    complete = wide.dropna().index
    kept = planes.set_index(keys).loc[complete].reset_index()
    kept = kept.assign(error=kept.r - kept.r_star)

    def stats(group):
        size = group.error.abs()
        big = group.r_star >= min_relative_px
        return {"n": len(group), "median_abs": size.median(), "mean_abs": size.mean(),
                "bias": group.error.mean(), "median_rel": (size[big] / group.r_star[big]).median()}

    import pandas as pd

    names = ([by] if by else []) + ["method"]
    return pd.DataFrame([{**dict(zip(names, key)), **stats(group)}
                         for key, group in kept.groupby(names, sort=True)])
