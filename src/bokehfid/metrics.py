"""Phase 5 metrics: blur-size error against the thin-lens target, highlight discs, and image
similarity (LPIPS, SSIM, PSNR) against Blender's ground truth.

Blur size is read with the Phase 2-4 ruler on a grid of 64 px patches (stride 32), and a patch counts
under the Phase 4 rules (``correction_data.Thresholds``), so Phase 5 numbers compare with the
validation loop. Everything here runs on a CPU; only :func:`image_metrics` needs torch (LPIPS).
"""

import math

import numpy as np

from bokehfid import correction_data as cd
from bokehfid.measure import measure_disc, measure_effective_blur_grid
from bokehfid.optics import Camera, coc_diameter_px

# Bands of wanted blur used in Phase 3 and 4 (px, half open), the dead zone, and the smallest r*
# whose relative error is reported (the same 4 px as closed_loop.error_table).
BANDS = ((2.0, 13.0), (13.0, 30.0), (30.0, 56.0))
NEAR_FOCUS_PX = 15.0
MIN_RELATIVE_PX = 4.0
HIGHLIGHT_WINDOW_PX = 100  # as in validation.py: no neighbour's disc inside it


# --- blur size ---------------------------------------------------------------------------------

def patch_table(out_lin, aif_lin, r_star, depth, focus_m: float,
                thresholds: cd.Thresholds = cd.Thresholds(), d_grid=None) -> dict:
    """Every patch of the grid with what we wanted, what the ruler read, and whether it counts.

    Args:
        out_lin: BokehNet's (or Blender's) output, linear light, HxWx3.
        aif_lin: the sharp image it was made from, linear light.
        r_star: HxW desired blur *diameter* in px (thin lens).
        depth: HxW planar depth in metres, inf where there is no object.
        focus_m: focus distance. A pixel is "front" if it is nearer than this.
        thresholds: what makes a patch valid (default: Phase 4's).
        d_grid: trial blur diameters of the ruler (default: the Phase 4 grid up to 340 px).

    Returns arrays of one value per patch (flattened, row by row): r, r_star, confidence, valid,
    front (patch is mostly nearer than the focus), background (patch is mostly without object).
    The rules work on D = r*/2 (untiled Genfocus units, NAIVE_UNITS = "radius"), as in Phase 4.
    """
    grid = cd.TRIAL_BLURS if d_grid is None else np.asarray(d_grid, dtype=np.float64)
    r_star, depth = np.asarray(r_star, dtype=np.float64), np.asarray(depth, dtype=np.float64)
    if r_star.shape != depth.shape or r_star.shape != np.shape(aif_lin)[:2]:
        raise ValueError(f"r_star {r_star.shape}, depth {depth.shape} and the image "
                         f"{np.shape(aif_lin)[:2]} must have the same height and width")
    readings = measure_effective_blur_grid(aif_lin, out_lin, cd.PATCH, cd.STRIDE, grid)

    in_front = depth < focus_m
    D_wanted = r_star / 2
    D_signed = np.where(in_front, 1.0, -1.0) * D_wanted
    full = r_star.shape[0]
    D_mean, D_std = cd.to_grid(D_wanted), cd.grid_std(D_wanted)
    if full % cd.MAP_SIZE == 0:  # the Phase 4 way: the disc rule is checked on a 256 px map
        D_signed = cd.area_average(D_signed)
    around = cd.disc_range(D_signed, D_mean, thresholds.px_per_D, full)
    valid = cd.valid_mask(readings["d_eff"], readings["confidence"], readings["texture_energy"],
                          D_mean, D_std, around, thresholds, float(grid[-1]))
    return {"r": readings["d_eff"].ravel(), "r_star": cd.to_grid(r_star).ravel(),
            "confidence": readings["confidence"].ravel(), "valid": valid.ravel(),
            "front": (cd.to_grid(in_front) > 0.5).ravel(),
            "background": (cd.to_grid(np.isinf(depth)) > 0.5).ravel()}


def error_stats(r, r_star, min_relative_px: float = MIN_RELATIVE_PX) -> dict:
    """Errors of readings ``r`` against wanted blur ``r_star`` (arrays of the patches to count).

    n (patches), median_abs_px (median |r - r*|), mean_abs_px, bias_px (mean of r - r*, positive
    = too much blur), median_rel (median |r - r*| / r* over patches with r* >= min_relative_px).
    Everything is NaN, and n is 0, if there are no patches.
    """
    r, r_star = np.asarray(r, dtype=np.float64), np.asarray(r_star, dtype=np.float64)
    error = r - r_star
    big = r_star >= min_relative_px
    if len(error) == 0:
        return {"n": 0, "median_abs_px": math.nan, "mean_abs_px": math.nan, "bias_px": math.nan,
                "median_rel": math.nan}
    return {"n": int(len(error)), "median_abs_px": float(np.median(np.abs(error))),
            "mean_abs_px": float(np.mean(np.abs(error))), "bias_px": float(np.mean(error)),
            "median_rel": (float(np.median(np.abs(error[big]) / r_star[big])) if big.any()
                           else math.nan)}


def blur_size_error(out_lin, aif_lin, r_star, depth, focus_m: float,
                    thresholds: cd.Thresholds = cd.Thresholds(), d_grid=None) -> dict:
    """The primary metric of Phase 5 for one image: how far is the blur BokehNet drew from r*?

    A reading counts if its patch is valid (Phase 4 rules: readable by the ruler, one nearly constant
    D inside the patch, and one depth inside the blur's reach). Over those patches:

    - ``all``: :func:`error_stats` of everything; ``median_abs_px`` is the headline number.
    - ``front`` / ``behind``: split by the side of the focus plane (depth < focus_m is front).
    - ``near_focus`` (r* < 15 px, the dead zone) / ``far_from_focus`` (the rest).
    - ``bands``: the Phase 3-4 bands of wanted blur, keyed "2-13", "13-30", "30-56" (r* in [lo, hi)).
    - ``patches``: the :func:`patch_table` (all patches, for scatter plots and re-aggregation).

    Patches overlap (stride 32 on 64 px), so they are not independent: the median is a summary of
    the picture, not a test statistic. The unit that is averaged later is the image.
    """
    table = patch_table(out_lin, aif_lin, r_star, depth, focus_m, thresholds, d_grid)
    valid, r, rs = table["valid"], table["r"], table["r_star"]

    def stats(keep):
        keep = valid & keep
        return error_stats(r[keep], rs[keep])

    everything = np.ones_like(valid)
    return {"all": stats(everything), "front": stats(table["front"]),
            "behind": stats(~table["front"]),
            "near_focus": stats(rs < NEAR_FOCUS_PX), "far_from_focus": stats(rs >= NEAR_FOCUS_PX),
            "bands": {f"{lo:g}-{hi:g}": stats((rs >= lo) & (rs < hi)) for lo, hi in BANDS},
            "patches": table}


def flatten(result: dict, prefix: str = "") -> dict:
    """The numbers of :func:`blur_size_error` as one flat dict (one CSV row), without the patches."""
    flat = {}
    for key, value in result.items():
        if key == "patches":
            continue
        if isinstance(value, dict) and "n" in value:
            flat.update({f"{prefix}{key}_{name}": number for name, number in value.items()})
        elif isinstance(value, dict):
            flat.update(flatten(value, f"{prefix}{key}_"))
    return flat


# --- highlight discs ---------------------------------------------------------------------------

def lights_of(meta: dict) -> list[dict]:
    """The emissive lights of a scene's meta.json: ``spheres`` (calibration point scenes) or ``lights`` (test scenes)."""
    return meta.get("spheres") or meta.get("lights") or []


def highlight_disc_errors(out_lin, meta: dict, config: dict, window_px: int = HIGHLIGHT_WINDOW_PX
                          ) -> list[dict]:
    """One row per emissive light: did it become a disc of the size a thin lens gives?

    Args:
        out_lin: output image, linear light.
        meta: the scene's meta.json (``camera``, ``spheres`` or ``lights`` with ``id``, ``center_px``,
            ``depth_m`` and ``diameter_px``, the light's size in the sharp image).
        config: {"focus_m", "N"}.

    Each row: id, depth_m, expected (``sqrt(coc^2 + sharp^2)``), measured (None if no disc can be
    found: the light was erased, or the window is not clean), ratio (measured / expected), and
    ``should_blur`` (the thin lens makes it at least twice its sharp size). A light counts as
    ``blurred`` if it should blur and a disc of at least half the expected size was found.
    Highlights are reported apart from the blur-size metric: BokehNet does not draw point lights as
    discs (Checkpoint 2), so there is nothing to measure for many of them.
    """
    cam = meta["camera"]
    camera = Camera(cam["f_mm"], cam["sensor_mm"], cam["width_px"], cam["height_px"])
    rows = []
    for sphere in lights_of(meta):
        coc = float(coc_diameter_px(sphere["depth_m"], config["focus_m"], config["N"], camera))
        expected = math.hypot(coc, sphere["diameter_px"])
        try:
            diameter = measure_disc(out_lin, sphere["center_px"], window_px)["diameter_px"]
        except ValueError:
            diameter = 0.0
        measured = diameter if diameter > 0 else None
        should_blur = expected >= 2 * sphere["diameter_px"]
        rows.append({"id": sphere["id"], "depth_m": sphere["depth_m"], "expected": expected,
                     "measured": measured,
                     "ratio": None if measured is None else measured / expected,
                     "should_blur": should_blur,
                     "blurred": bool(should_blur and measured is not None
                                     and measured >= 0.5 * expected)})
    return rows


def share_blurred(rows: list[dict]) -> float:
    """Share of the lights that should blur which did (NaN if none should)."""
    should = [row for row in rows if row["should_blur"]]
    return sum(row["blurred"] for row in should) / len(should) if should else math.nan


# --- image similarity --------------------------------------------------------------------------

_LPIPS = {}


def _lpips_model(spatial: bool = False):
    if spatial not in _LPIPS:
        import lpips  # noqa: PLC0415 - needs torch and the lpips package (Phase 5 only)

        _LPIPS[spatial] = lpips.LPIPS(net="alex", spatial=spatial, verbose=False).eval()
    return _LPIPS[spatial]


def image_metrics(out_srgb, gt_srgb, mask=None) -> dict:
    """LPIPS (alex), SSIM and PSNR of an output against Blender's ground truth.

    Args:
        out_srgb, gt_srgb: HxWx3 float images in [0, 1], sRGB (what a viewer sees).
        mask: optional HxW bool, True where pixels count (e.g. finite depth). LPIPS and SSIM are
            computed as maps and averaged over the mask; PSNR uses the mean squared error over it.

    Returns {"lpips", "ssim", "psnr"} (PSNR in dB; inf for identical images).
    """
    import torch  # noqa: PLC0415
    from skimage.metrics import structural_similarity

    out, gt = (np.clip(np.asarray(a, dtype=np.float64), 0, 1) for a in (out_srgb, gt_srgb))
    if out.shape != gt.shape or out.ndim != 3:
        raise ValueError(f"need two HxWx3 images of one shape, got {out.shape} and {gt.shape}")
    keep = np.ones(out.shape[:2], dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    if keep.shape != out.shape[:2] or not keep.any():
        raise ValueError("the mask must match the image and keep at least one pixel")

    def tensor(image):
        return torch.from_numpy(image.transpose(2, 0, 1)[None]).float() * 2 - 1

    with torch.no_grad():
        distance = _lpips_model(spatial=mask is not None)(tensor(out), tensor(gt))
    # The default call gives one number per image. With a mask we need the map: average over it.
    lpips_value = float(distance[0, 0].numpy()[keep].mean() if mask is not None
                        else distance.item())

    ssim_map = structural_similarity(out, gt, data_range=1.0, channel_axis=2, full=True)[1]
    mse = float(((out - gt) ** 2)[keep].mean())
    return {"lpips": lpips_value, "ssim": float(ssim_map[keep].mean()),
            "psnr": math.inf if mse == 0 else float(10 * math.log10(1.0 / mse))}
