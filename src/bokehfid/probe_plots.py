"""Figures for a probe run (Phase 2 Step 3): what went in, what came out, and what the ruler saw.

Every function returns a matplotlib figure; the caller saves it. Images are the sRGB floats in
[0, 1] that BokehNet got and returned; ``*_lin`` arrays are their linear-light copies.
"""

import math

import matplotlib.pyplot as plt
import numpy as np

from bokehfid.browse import _depth_panel
from bokehfid.validation import WINDOW_PX

MEASURED = "#257de0"  # series 1
FAILED = "#f47230"  # series 2
REFERENCE = "#8a8a8a"
GRID = "#e4e4e4"
INNER = "#f2a600"  # outline of what was measured, on images
MAX_LEVEL = 100


def _image_panel(axis, img, title):
    axis.imshow(np.clip(img, 0, 1), interpolation="nearest")
    axis.set_title(title)
    axis.axis("off")


def _map_panel(figure, axis, probe_map):
    shown = axis.imshow(probe_map, cmap="viridis", vmin=0, vmax=MAX_LEVEL, interpolation="nearest")
    figure.colorbar(shown, ax=axis, fraction=0.046, label="requested D")
    axis.set_title("probe map (Genfocus units)")
    axis.axis("off")


def _quiet(axis):
    axis.grid(color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)


def draw_r_vs_d(axis, rows, kind):
    """Measured r against requested D, with the r = D and r = 2D lines.

    Failed discs are drawn as crosses on the top edge. On boards the sphere's own size in the AIF
    is a dash-dot line: even a perfect D = 0 output keeps it.
    """
    ok = [row for row in rows if row["r"] is not None]
    failed = [row for row in rows if row["r"] is None]
    d_max = max([row["D"] for row in rows] + [10.0]) * 1.08
    r_values = [row["r"] for row in ok]
    # Headroom above the r = 2D line for its label and for the failed crosses.
    top = max([2 * d_max] + r_values) * 1.15

    for slope, style, label in ((1, "--", "r = D (diameter)"), (2, ":", "r = 2D (radius)")):
        end = min(d_max, top / slope)
        axis.plot([0, end], [0, slope * end], style, color=REFERENCE, linewidth=1.2, zorder=1)
        axis.annotate(label, (end, slope * end), textcoords="offset points", xytext=(-8, 4),
                      ha="right", va="bottom", color="#666666", fontsize=9)
    if kind == "points":
        sizes = [row["r_aif"] for row in rows if row["r_aif"] is not None]
        if sizes:
            size = float(np.median(sizes))
            axis.axhline(size, linestyle="-.", color=REFERENCE, linewidth=1, zorder=1)
            axis.annotate(f"sphere size in the AIF ({size:.1f} px)", (d_max, size),
                          textcoords="offset points", xytext=(-4, 4), ha="right",
                          color="#666666", fontsize=9)

    axis.scatter([row["D"] for row in ok], r_values, s=36, color=MEASURED, edgecolors="white",
                 linewidths=1, zorder=3, label=f"measured ({len(ok)})")
    if failed:
        axis.scatter([row["D"] for row in failed], [top * 0.98] * len(failed), s=50, marker="x",
                     color=FAILED, linewidths=2, zorder=3, label=f"failed, did not fit ({len(failed)})")
        axis.legend(loc="upper left", frameon=False)
    axis.set(xlim=(0, d_max), ylim=(0, top), xlabel="requested D (Genfocus units)",
             ylabel="measured r, diameter (px)", title="measured blur against request")
    _quiet(axis)


def r_vs_d_figure(rows, kind, title=""):
    figure, axis = plt.subplots(figsize=(7, 5.5))
    draw_r_vs_d(axis, rows, kind)
    figure.suptitle(title)
    figure.tight_layout()
    return figure


def sheet_figure(aif, depth, probe_map, out, overlay, rows, kind, title=""):
    """Overview: input, depth, map / output, overlay, r against D."""
    figure, axes = plt.subplots(2, 3, figsize=(17, 11))
    _image_panel(axes[0, 0], aif, "input: all in focus (what BokehNet got)")
    if depth is None:
        axes[0, 1].text(0.5, 0.5, "depth not available", ha="center", va="center")
        axes[0, 1].axis("off")
    else:
        _depth_panel(figure, axes[0, 1], depth)
        axes[0, 1].set_title("depth (m), not used in probe mode")
    _map_panel(figure, axes[0, 2], probe_map)
    _image_panel(axes[1, 0], out, "BokehNet output")
    _image_panel(axes[1, 1], overlay, "overlay: requested D / measured r (px)")
    draw_r_vs_d(axes[1, 2], rows, kind)
    figure.suptitle(title, fontsize=14)
    figure.tight_layout()
    return figure


def depth_figure(depth, title=""):
    figure, axis = plt.subplots(figsize=(7, 6))
    _depth_panel(figure, axis, depth)
    figure.suptitle(title)
    figure.tight_layout()
    return figure


# --- point boards ------------------------------------------------------------------------------

def _window(img, center, size=WINDOW_PX):
    """The size x size window measure_disc uses, as a view (smaller at the image edges)."""
    x0, y0 = round(center[0] - size / 2), round(center[1] - size / 2)
    return img[max(y0, 0):max(y0 + size, 0), max(x0, 0):max(x0 + size, 0)]


def _normalized_signal(out_lin, center, detail):
    """The window's brightness above the background, as a fraction of the disc's plateau.

    Without a measured disc, scaled to the window's own range.
    """
    gray = _window(out_lin, center)
    gray = gray.mean(axis=2) if gray.ndim == 3 else gray
    if detail["plateau"] is not None and detail["plateau"] > detail["background"]:
        return (gray - detail["background"]) / (detail["plateau"] - detail["background"]), True
    low, high = float(gray.min()), float(gray.max())
    return (gray - low) / max(high - low, 1e-9), False


def point_regions_figure(out_lin, rows, details, title="", columns=8):
    """Every sphere's 100 px measuring window, brightness scaled to its own disc's plateau.

    The yellow contour is the 50% level: the ruler's disc. Its area gives r. A sharp uniform disc
    fills the contour evenly; a soft blob fades out across it.
    """
    order = sorted(range(len(rows)), key=lambda i: rows[i]["D"])
    n_rows = math.ceil(len(order) / columns)
    figure, axes = plt.subplots(n_rows, columns, figsize=(2.1 * columns, 2.5 * n_rows + 0.6),
                                squeeze=False, layout="constrained")
    for axis in axes.flat:
        axis.axis("off")
    for axis, i in zip(axes.flat, order):
        row, detail = rows[i], details[i]
        signal, measured = _normalized_signal(out_lin, (row["x"], row["y"]), detail)
        axis.imshow(np.clip(signal, 0, 1.2) ** (1 / 2.2), cmap="gray", vmin=0, vmax=1.2 ** (1 / 2.2))
        if measured:
            axis.contour(signal, levels=[0.5], colors=[INNER], linewidths=1.2)
        r_text = "failed" if row["r"] is None else f"r {row['r']:.1f}"
        axis.set_title(f"D {row['D']:g} → {r_text}", fontsize=10,
                       color=FAILED if row["r"] is None else "#191919")
    figure.suptitle(f"{title}\nmeasuring windows ({WINDOW_PX} px), sorted by D; yellow = 50% level "
                    "(the measured disc)")
    return figure


def radial_profile(signal, center_in_window, max_radius):
    """Mean of ``signal`` in 1 px rings around a point, radii 0 .. max_radius - 1."""
    rows, cols = np.indices(signal.shape)
    radius = np.hypot(cols + 0.5 - center_in_window[0], rows + 0.5 - center_in_window[1])
    ring = np.floor(radius).astype(int)
    keep = ring < max_radius
    sums = np.bincount(ring[keep], weights=signal[keep], minlength=max_radius)
    counts = np.bincount(ring[keep], minlength=max_radius)
    with np.errstate(invalid="ignore", divide="ignore"):
        return sums / counts


def point_profiles_figure(out_lin, rows, details, title=""):
    """Mean radial brightness profile per requested level, as a fraction of the plateau.

    A uniform disc of diameter r is a flat 1 that drops to 0 at radius r/2 (the dots). A
    Gaussian-like blob slopes down all the way.
    """
    half = WINDOW_PX // 2
    levels = sorted({row["D"] for row, d in zip(rows, details) if d["plateau"] is not None})
    figure, axis = plt.subplots(figsize=(8, 5.5))
    colors = plt.get_cmap("Blues")(np.linspace(0.35, 1.0, max(len(levels), 1)))
    for level, color in zip(levels, colors):
        profiles, radii = [], []
        for row, detail in zip(rows, details):
            if row["D"] != level or detail["plateau"] is None:
                continue
            x, y = row["x"], row["y"]
            x0, y0 = round(x - WINDOW_PX / 2), round(y - WINDOW_PX / 2)
            signal, _ = _normalized_signal(out_lin, (x, y), detail)
            profiles.append(radial_profile(signal, (x - max(x0, 0), y - max(y0, 0)), half))
            if row["r"] is not None:
                radii.append(row["r"] / 2)
        mean = np.nanmean(profiles, axis=0)
        axis.plot(np.arange(half) + 0.5, mean, color=color, linewidth=2)
        if radii:
            r_half = float(np.mean(radii))
            axis.plot([r_half], [np.interp(r_half, np.arange(half) + 0.5, mean)], "o",
                      color=color, markersize=7, markeredgecolor="white")
    axis.axhline(0.5, color=REFERENCE, linestyle="--", linewidth=1)
    axis.annotate("50% level", (half, 0.5), textcoords="offset points", xytext=(-4, 4),
                  ha="right", color="#666666", fontsize=9)
    if levels:
        mappable = plt.cm.ScalarMappable(cmap=plt.matplotlib.colors.ListedColormap(colors),
                                         norm=plt.Normalize(-0.5, len(levels) - 0.5))
        bar = figure.colorbar(mappable, ax=axis, ticks=range(len(levels)))
        bar.set_ticklabels([f"{level:g}" for level in levels])
        bar.set_label("requested D")
    axis.set(xlim=(0, half), ylim=(-0.1, 1.3), xlabel="distance from the sphere centre (px)",
             ylabel="brightness / disc plateau",
             title="radial profiles, mean per level (dots: measured r/2)")
    _quiet(axis)
    figure.suptitle(title)
    figure.tight_layout()
    return figure


# --- texture cards -----------------------------------------------------------------------------

def card_regions_figure(aif, out, rows, probe, title=""):
    """Each measured inner box: the sharp input (left) and the output (right), side by side."""
    regions = probe["regions"]
    n = math.ceil(math.sqrt(len(regions)))
    figure, axes = plt.subplots(n, n, figsize=(4.6 * n, 2.7 * n + 0.6), squeeze=False,
                                layout="constrained")
    for axis in axes.flat:
        axis.axis("off")
    for axis, region, row in zip(axes.flat, regions, rows):
        x0, y0, x1, y1 = region["box"]
        gap = np.ones((y1 - y0, 4, 3))
        axis.imshow(np.clip(np.concatenate([aif[y0:y1, x0:x1], gap, out[y0:y1, x0:x1]], axis=1),
                            0, 1))
        axis.set_title(f"{region['id']}: D {row['D']:g} → r {row['r']:.1f} "
                       f"(conf {row['confidence']:.2f})", fontsize=10)
    figure.suptitle(f"{title}\nmeasured boxes: input (left) | output (right)")
    return figure


def card_error_figure(rows, details, title=""):
    """The ruler's error curve per cell: how badly a disc blur of diameter d explains the output.

    The minimum (blue line) is the measured r. Dashed: d = D; dotted: d = 2D. A sharp, deep
    minimum means a confident reading; a flat curve means the patch says little. Errors are
    divided by the curve's median and cut at 3.
    """
    n = math.ceil(math.sqrt(len(rows)))
    figure, axes = plt.subplots(n, n, figsize=(4.2 * n, 3.0 * n), squeeze=False, sharex=True)
    for axis in axes.flat:
        axis.axis("off")
    for axis, row, detail in zip(axes.flat, rows, details):
        axis.axis("on")
        curve = np.asarray(detail["err_curve"])
        scaled = curve / max(float(np.median(curve)), 1e-12)
        axis.plot(detail["d_grid"], scaled, color=MEASURED, linewidth=2)
        axis.axvline(row["r"], color=MEASURED, linewidth=1)
        axis.axvline(row["D"], color=REFERENCE, linestyle="--", linewidth=1)
        axis.axvline(2 * row["D"], color=REFERENCE, linestyle=":", linewidth=1.2)
        axis.set_title(f"{row['region']}: D {row['D']:g}, r {row['r']:.1f}, "
                       f"conf {row['confidence']:.2f}", fontsize=10)
        # The error at d = 0 is often many times the median; above 3 the curve says nothing new.
        axis.set_ylim(0, 3)
        _quiet(axis)
    for axis in axes[-1]:
        axis.set_xlabel("disc diameter d (px)")
    for axis in axes[:, 0]:
        axis.set_ylabel("error / median error")
    figure.suptitle(f"{title}\nruler error curves (error / median, cut at 3); blue line = "
                    "measured r, dashed d = D, dotted d = 2D")
    figure.tight_layout()
    return figure
