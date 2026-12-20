"""Phase 3 Step 4: the before/after table and figure, from runs/phase3/closed_loop.csv. No GPU.

Run from the repo root: python scripts/analyze_closed_loop.py
The unit is a plane under one lens setting (median of its patches). Methods are compared on the
planes that all of them could measure. Draws reports/figures/phase3_closed_loop.png.
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from bokehfid.closed_loop import error_table, plane_medians  # noqa: E402

TITLES = {"none_tiled": "Genfocus default (tiled), no correction", "none": "untiled, no correction",
          "A": "untiled, Correction A"}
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--csv", type=Path, default=REPO_ROOT / "runs/phase3/closed_loop.csv")
    parser.add_argument("--figure", type=Path,
                        default=REPO_ROOT / "reports/figures/phase3_closed_loop.png")
    args = parser.parse_args(argv)
    df = pd.read_csv(args.csv)
    planes = plane_medians(df)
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


if __name__ == "__main__":
    main()
