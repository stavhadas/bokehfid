"""What one collected run looks like, and what Correction A gets wrong on it (Phase 4 Step 3).

No GPU. Run from the repo root, after collecting the run:
    python scripts/reports/phase4_one_scene_figure.py train_0000_0
    python scripts/reports/phase4_one_scene_figure.py train_0000_0 \\
        --curve reports/response/response_texture_c.json    # the old tiled curve: a preview only
Writes runs/phase4/one_scene/<run>.png. The last panel, r - g(D), is what Correction B has to learn:
the measured blur minus what the response curve g predicts for the D we asked for.
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from bokehfid.correction_data import load_sample, sample_masks  # noqa: E402
from bokehfid.io import load_image_float  # noqa: E402
from bokehfid.response import ResponseCurve  # noqa: E402

UNTILED_CURVE = ROOT / "runs/phase3/response/response_texture_untiled_c.json"
BLANK = "#d9d9d9"  # patches without a value
# Blue for less blur than predicted, red for more, light grey for as predicted.
DIVERGING = LinearSegmentedColormap.from_list("less_more", ["#1c5cab", "#86b6ef", "#f7f7f5",
                                                            "#f0a08e", "#b3261e"])


def draw(sample: dict, out_image, curve: ResponseCurve, title: str):
    """Returns (figure, residual grid with NaN where the patch is not valid)."""
    meta = sample["meta"]
    ok, valid = sample_masks(sample)
    residual = np.where(valid, sample["r_grid"] - curve.predict(sample["D_mean_grid"]), np.nan)
    # Grid panels: each cell is drawn around its patch's centre, in pixels of the full image.
    half, size = meta["stride"] / 2, meta["image_px"]
    start = meta["patch"] / 2 - half
    end = start + meta["stride"] * ok.shape[0]
    extent = (start, end, end, start)

    figure, axes = plt.subplots(2, 3, figsize=(13, 8.8), layout="constrained")
    for axis in axes.flat:
        axis.set(xticks=[], yticks=[])

    def photo(axis, image, name, **style):
        axis.imshow(np.clip(image, 0, 1), extent=(0, size, size, 0), **style)
        axis.set_title(name)

    def heat(axis, values, name, label, colors, low, high, where):
        axis.set_facecolor(BLANK)
        shown = axis.imshow(np.ma.masked_invalid(values), cmap=colors, vmin=low, vmax=high,
                            extent=where, interpolation="nearest")
        axis.set(xlim=(0, size), ylim=(size, 0))
        axis.set_title(name)
        figure.colorbar(shown, ax=axis, fraction=0.046, label=label)

    image = sample["aif_256"].transpose(1, 2, 0)
    photo(axes[0, 0], image, "sharp input")
    heat(axes[0, 1], sample["D_256"], "what we asked for: D", "Genfocus units", "Blues", 0,
         meta["max_D"], (0, size, size, 0))
    photo(axes[0, 2], out_image, "BokehNet's output")
    readings = np.where(ok, sample["r_grid"], np.nan)
    heat(axes[1, 0], readings, "measured blur r (grey: not readable)", "px", "Blues", 0,
         np.nanmax(readings) if ok.any() else 1, extent)
    photo(axes[1, 1], image, f"valid patches: {valid.sum()} of {valid.size}", alpha=0.35)
    rows, columns = np.nonzero(valid)
    axes[1, 1].scatter(meta["patch"] / 2 + meta["stride"] * columns,
                       meta["patch"] / 2 + meta["stride"] * rows, s=12, color="#1c5cab")
    limit = max(5.0, float(np.nanpercentile(np.abs(residual), 98))) if valid.any() else 5.0
    heat(axes[1, 2], residual, "r - g(D): what A gets wrong (grey: not valid)",
         "px (blue: less blur than predicted)", DIVERGING, -limit, limit, extent)
    figure.suptitle(title)
    return figure, residual


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", help="e.g. train_0000_0")
    parser.add_argument("--curve", type=Path, default=UNTILED_CURVE)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "collect_wide")
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "phase4" / "one_scene")
    args = parser.parse_args(argv)
    if not args.curve.is_file():
        sys.exit(f"missing {args.curve}: it comes from jobs/phase3_untiled.sh. For a preview with "
                 "the old tiled curve, add --curve reports/response/response_texture_c.json")
    curve = ResponseCurve.from_json(args.curve)
    sample = load_sample(args.data, args.run)
    meta = sample["meta"]
    title = (f"{args.run} ({meta['split']}): focus {meta['focus_m']:.1f} m, "
             f"largest D {meta['max_D']:.0f}")
    if curve.meta.get("tiled") is not False:
        title += "\nPREVIEW: g is the old tiled curve, so the last panel is only a rough idea"
    figure, residual = draw(sample, load_image_float(args.data / f"{args.run}.png"), curve, title)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{args.run}.png"
    figure.savefig(path, dpi=110)
    plt.close(figure)
    values = residual[np.isfinite(residual)]
    if values.size:
        print(f"r - g(D) over {values.size} valid patches: median {np.median(values):+.1f} px, "
              f"median size {np.median(np.abs(values)):.1f} px")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
