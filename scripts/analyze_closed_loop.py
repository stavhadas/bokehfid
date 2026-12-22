"""Phase 3 Step 4: the before/after table and figure, from runs/phase3/closed_loop.csv. No GPU.

Run from the repo root: python scripts/analyze_closed_loop.py
The unit is a plane under one lens setting (median of its patches). Methods are compared on the
planes that all of them could measure. Draws reports/figures/phase3_closed_loop.png.

With the Step 7 runs (A_tiled, A_anchor, A_tileaware) it also prints, for the tiled methods against
no correction (none_tiled): the error per band of r* (2-13, 13-30, 30-56 px), a verdict on the
success rule fixed on 2026-12-22, and what the anchors cost in image quality (SSIM and PSNR against
Blender's GT inside and around the windows). Draws reports/figures/phase3_tiled_closed_loop.png.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from bokehfid.closed_loop import error_table, plane_medians  # noqa: E402

TITLES = {"none_tiled": "Genfocus default (tiled), no correction", "none": "untiled, no correction",
          "A": "untiled, Correction A", "A_tiled": "tiled, Correction A (card curve)",
          "A_anchor": "tiled, A with anchors", "A_tileaware": "tiled, tile-aware A"}
TILED_A = ("A_tiled", "A_anchor", "A_tileaware")
TILED_METHODS = ("none_tiled", *TILED_A)
RULE_BANDS = ((2.0, 13.0), (13.0, 30.0), (30.0, 56.0))   # px of r*, as in the untiled rule
RULE_SLACK_PX = 0.3
ANCHOR_MARGIN_PX = 16
SIDES = {"front": ("#f07030", "o"), "behind": ("#2a7de1", "s")}
# In-focus floor, dead zone and reliable part of the Phase 2 curve (phase3.md, Step 1).
RANGES = [-0.01, 2.2, 13.2, 1000]
RANGE_NAMES = ["r* < 2.2 px", "2.2-13.2 px", "> 13.2 px"]


def figure(planes, methods, path):
    fig, axes = plt.subplots(1, len(methods), figsize=(5 * len(methods), 5.2), squeeze=False,
                             sharex=True, sharey=True, layout="constrained")
    top = max(planes.r_star.max(), planes.r.max()) * 1.05
    for ax, method in zip(axes[0], methods):
        ax.plot([0, top], [0, top], "--", color="0.5", label="as wanted (r = r*)")
        for side, (color, marker) in SIDES.items():
            part = planes[(planes.method == method) & (planes.side == side)]
            ax.plot(part.r_star, part.r, marker, color=color, mfc="none", label=f"{side} of focus"
                    if side == "front" else "behind focus")
        ax.set(xlim=(0, top), ylim=(0, top), aspect="equal", title=TITLES.get(method, method),
               xlabel="desired blur r* (px)")
        ax.grid(color="0.9")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel("measured blur r (px)")
    axes[0, 0].legend(frameon=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def tiled_band_table(planes, methods) -> pd.DataFrame:
    """Per band of r* and per method, over the planes every method measured.

    Columns: band, method, planes, typical (median |r - r*|), mean (mean |r - r*|), bias (mean
    signed error), all in px.
    """
    keys = ["scene", "config", "object"]
    part = planes[planes.method.isin(methods)]
    complete = part.pivot(index=keys, columns="method", values="r").dropna().index
    kept = part.set_index(keys).loc[complete].reset_index()
    kept = kept.assign(error=kept.r - kept.r_star)
    rows = []
    for low, high in RULE_BANDS:
        band = kept[(kept.r_star >= low) & (kept.r_star < high)]
        for method in methods:
            e = band[band.method == method].error
            rows.append({"band": f"{low:g}-{high:g}", "method": method, "planes": len(e),
                         "typical": e.abs().median() if len(e) else np.nan,
                         "mean": e.abs().mean() if len(e) else np.nan,
                         "bias": e.mean() if len(e) else np.nan})
    return pd.DataFrame(rows)


def rule_verdict(table, method, reference="none_tiled"):
    """The success rule of 2026-12-22 for one method against the reference: (passes, lines)."""
    def row(band, name):
        return table[(table.band == band) & (table.method == name)].iloc[0]

    lines, passes = [], True
    for band in ("13-30", "30-56"):
        now, before = row(band, method), row(band, reference)
        smaller, closer = now.typical < before.typical, abs(now.bias) < abs(before.bias)
        passes &= bool(smaller and closer)
        lines.append(f"  {band} px: error {before.typical:.2f} -> {now.typical:.2f} "
                     f"({'smaller' if smaller else 'NOT smaller'}); bias {before.bias:+.2f} -> "
                     f"{now.bias:+.2f} ({'closer to 0' if closer else 'NOT closer to 0'})")
    now, before = row("2-13", method), row("2-13", reference)
    fine = now.typical <= before.typical + RULE_SLACK_PX
    passes &= bool(fine)
    lines.append(f"  2-13 px: error {before.typical:.2f} -> {now.typical:.2f} "
                 f"({'within' if fine else 'MORE THAN'} {RULE_SLACK_PX} px worse allowed)")
    return passes, lines


def anchor_cost(loop_dir: Path, scenes_dir: Path) -> pd.DataFrame | None:
    """SSIM and PSNR against Blender's GT around the anchor windows: A_anchor next to none_tiled.

    The region is each run's windows grown by ANCHOR_MARGIN_PX, in sRGB. None if the outputs or the
    GT renders are not on this machine.
    """
    from scipy.ndimage import maximum_filter
    from skimage.metrics import structural_similarity

    from bokehfid.io import linear_to_srgb, load_exr, load_image_float

    rows = []
    for meta_path in sorted(loop_dir.glob("*_A_anchor_s0/run.json")):
        import json

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        gt_path = scenes_dir / meta["scene"] / f"gt_{meta['config']}.exr"
        none_png = loop_dir / f"{meta['scene']}_{meta['config']}_none_tiled_s0" / "output.png"
        if not (gt_path.is_file() and none_png.is_file()):
            return None
        mask = np.load(meta_path.parent / "maps.npz")["anchor_mask"]
        region = maximum_filter(mask, size=2 * ANCHOR_MARGIN_PX + 1)
        gt = np.clip(linear_to_srgb(np.clip(load_exr(gt_path), 0, 1)), 0, 1)
        for method, png in (("none_tiled", none_png), ("A_anchor", meta_path.parent / "output.png")):
            out = load_image_float(png)
            mse = float(((out - gt)[region] ** 2).mean())
            ssim = structural_similarity(gt, out, channel_axis=2, data_range=1.0, full=True)[1]
            rows.append({"method": method, "psnr": 10 * np.log10(1 / max(mse, 1e-12)),
                         "ssim": float(ssim[region].mean())})
    return pd.DataFrame(rows).groupby("method").agg(runs=("psnr", "size"), psnr=("psnr", "mean"),
                                                    ssim=("ssim", "mean")).reset_index() if rows else None


def tiled_report(planes, args):
    methods = [m for m in TILED_METHODS if m in set(planes.method)]
    done = [m for m in TILED_A if m in methods]
    if not done:
        return
    table = tiled_band_table(planes, methods)
    print("\nTiled, by band of r* (planes every method measured; px)")
    print(table.round(2).to_string(index=False))
    for method in done:
        passes, lines = rule_verdict(table, method)
        print(f"\n{TITLES[method]}: rule of 2026-12-22 -> {'PASSES' if passes else 'does not pass'}")
        print("\n".join(lines))
    counts = planes[planes.method.isin(methods)].groupby("method").size()
    if counts.nunique() > 1:
        print(f"\n(incomplete: planes per method {counts.to_dict()})")
    cost = anchor_cost(args.loop_dir, args.scenes) if "A_anchor" in done else None
    if cost is not None:
        print("\nImage cost of the anchors, around the windows (against Blender's GT)")
        print(cost.round(3).to_string(index=False))
    elif "A_anchor" in done:
        print("\n(anchor cost skipped: the outputs or GT renders are not here)")
    figure(planes, methods, args.tiled_figure)
    print(f"wrote {args.tiled_figure}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--csv", type=Path, default=REPO_ROOT / "runs/phase3/closed_loop.csv")
    parser.add_argument("--figure", type=Path,
                        default=REPO_ROOT / "reports/figures/phase3_closed_loop.png")
    parser.add_argument("--tiled-figure", type=Path,
                        default=REPO_ROOT / "reports/figures/phase3_tiled_closed_loop.png")
    parser.add_argument("--loop-dir", type=Path, default=REPO_ROOT / "runs/phase3/closed_loop")
    parser.add_argument("--scenes", type=Path, default=REPO_ROOT / "data/scenes/calib")
    args = parser.parse_args(argv)
    df = pd.read_csv(args.csv)
    all_planes = plane_medians(df)
    # The Step 4 tables compare methods on planes every one of them measured: keep the Step 7
    # methods out of that set, or a half-finished tiled run would shrink it.
    planes = all_planes[~all_planes.method.isin(TILED_A)].copy()
    planes["range"] = pd.cut(planes.r_star, RANGES, labels=RANGE_NAMES).astype(str)
    methods = [m for m in TITLES if m in set(planes.method)]

    gt = planes[planes.method == methods[0]]
    print(f"Blender against r*: median |error| {(gt.r_gt - gt.r_star).abs().median():.2f} px")
    print("Planes with no usable patch:",
          {m: int(planes[planes.method == m].r.isna().sum()) for m in methods},
          "of", len(gt))
    for by in (None, "side", "range"):
        print(f"\nErrors against r* (px){f', by {by}' if by else ''}")
        print(error_table(planes, by).round(2).to_string(index=False))
    points = df[df.kind == "points"]
    if len(points):
        print("\nPoint board: spheres measured, and median |r - Blender's disc| (px)")
        for method, part in points.groupby("method"):
            print(f"  {method:>5}: {part.r.notna().sum()}/{len(part)}, "
                  f"{(part.r - part.r_gt).abs().median():.1f}")
    figure(planes, methods, args.figure)
    print(f"\nwrote {args.figure}")
    tiled_report(all_planes, args)


if __name__ == "__main__":
    main()
