"""Can a correction fix tiled BokehNet? What decides the blur inside a tile. No GPU.

Run from the repo root: python scripts/reports/tiled_correction_analysis.py
Reads the tiled runs of runs/phase3/closed_loop.csv and runs/phase2/samples.csv, prints the tables
of reports/experiments/tiled_correction_analysis.md and writes reports/figures/tiled_rule.png.

For every measured patch it rebuilds the defocus map and takes the lowest D of each tile that
covers the patch (2nd percentile), averaged with the weights Genfocus uses to blend the tiles.
The scenes' exact outlines are not on the laptop, so planes are rectangles around their patches.
"""
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports/figures/tiled_rule.png"
TILE, STARTS, CELL = 512, (0, 448, 512), 8  # px: as in Genfocus's flux.py at 1024 px
K_F18 = 39.5  # px*m, our 50 mm lens at f/1.8
PLANE = ["scene", "config", "object"]
GROUPS = (("tile holds something sharp", -0.1, 0.3, "#1baf7a", "o"),
          ("in between", 0.3, 0.7, "#eda100", "^"),
          ("nothing sharp in the tile", 0.7, 1.1, "#e34948", "s"))


def weight(x, start):
    """Blending weight of a tile at pixel x (Genfocus: exp(-t^2), t from -2 to 2)."""
    if not 0 <= x - start < TILE:
        return 0.0
    return float(np.exp(-np.interp((x - start) / 16 - 0.5, range(32), np.linspace(-2, 2, 32))**2))


def tile_min(D, x, y):
    """Lowest D in the tiles over pixel (x, y). ``D`` has one value per CELL px."""
    weights, lowest = [], []
    for top in STARTS:
        for left in STARTS:
            w = weight(x, left) * weight(y, top)
            if w > 0:
                part = D[top // CELL:(top + TILE) // CELL, left // CELL:(left + TILE) // CELL]
                weights.append(w)
                lowest.append(np.percentile(part, 2))
    return float(np.average(lowest, weights=weights))


def loop_patches() -> pd.DataFrame:
    """Tiled, uncorrected patches of the closed loop on the calibration scenes."""
    data = pd.read_csv(ROOT / "runs/phase3/closed_loop.csv")
    data = data[(data.kind == "texture") & (data.method == "none_tiled")]
    parts = []
    for (_, config), run in data.groupby(["scene", "config"]):
        focus, stop = map(float, re.match(r"f([\d.]+)_N([\d.]+)", config).groups())
        D = np.full((1024 // CELL,) * 2, K_F18 * 1.8 / stop / focus / 2)  # background: infinity
        for _, plane in sorted(run.groupby("object"), key=lambda item: -item[1].depth.iloc[0]):
            rows = slice(int(max(plane.patch_y.min() - 40, 0) // CELL),
                         int((plane.patch_y.max() + 104) // CELL))
            columns = slice(int(max(plane.patch_x.min() - 40, 0) // CELL),
                            int((plane.patch_x.max() + 104) // CELL))
            D[rows, columns] = plane.D.iloc[0]
        parts.append(run.assign(lowest=[tile_min(D, x + 32, y + 32)
                                        for x, y in zip(run.patch_x, run.patch_y)]))
    data = pd.concat(parts)
    return data[data.r.notna() & (data.confidence >= 0.7)].reset_index(drop=True)


def probe_cells() -> pd.DataFrame:
    """Tiled grid and constant maps of Phase 2, up to D = 40."""
    data = pd.read_csv(ROOT / "runs/phase2/samples.csv")
    data = data[data.tiled.astype(bool) & data.map_type.isin(["grid", "const"])
                & data.scene.str.startswith("card")]
    centers = np.arange(1024 // CELL) * CELL + CELL / 2
    parts = []
    for _, run in data.groupby("run_id"):
        grid = run.pivot(index="y", columns="x", values="D")
        near = [np.abs(centers[:, None] - axis.values).argmin(1) for axis in (grid.index,
                                                                              grid.columns)]
        D = grid.values[near[0]][:, near[1]]
        parts.append(run.assign(lowest=[tile_min(D, x, y) for x, y in zip(run.x, run.y)]))
    data = pd.concat(parts)
    return data[(data.status == "ok") & (data.confidence >= 0.7) & (data.D <= 40)]


def held_out(loop, probe) -> dict:
    """r predicted for each scene from the other scenes and the probe runs."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.isotonic import IsotonicRegression

    result = {"from D alone (A)": np.zeros(len(loop)),
              "from D and the tile's lowest D": np.zeros(len(loop))}
    for scene in loop.scene.unique():
        test = (loop.scene == scene).values
        train = pd.concat([loop[~test], probe])
        weights = np.r_[np.ones((~test).sum()), np.full(len(probe), 4.0)]
        alone, aware = result.values()
        alone[test] = IsotonicRegression(out_of_bounds="clip").fit(
            train.D, train.r, sample_weight=weights).predict(loop.D[test])
        aware[test] = HistGradientBoostingRegressor(
            monotonic_cst=[1, 0], max_leaf_nodes=12, min_samples_leaf=25, max_iter=150,
            learning_rate=0.08, random_state=0).fit(
                train[["D", "lowest"]], train.r, sample_weight=weights).predict(
                    loop.loc[test, ["D", "lowest"]])
    return result


def main():
    loop, probe = loop_patches(), probe_cells()
    for name, data in (("closed loop", loop), ("probe maps", probe)):
        data = data[data.D >= 5]
        group = pd.cut(data.lowest / data.D, [-0.1, 0.1, 0.3, 0.5, 0.7, 0.9, 1.1])
        print(f"\n{name}: measured blur / 2D, by lowest D in the tile / own D (patches)")
        print((data.r / 2 / data.D).groupby(group, observed=False).agg(["median", "size"]).round(2))

    print("\nerror left per plane (px): median size, mean size, bias")
    errors = {"no correction": loop.r - loop.r_star}
    errors |= {name: loop.r - guess for name, guess in held_out(loop, probe).items()}
    means = {}
    for name, error in errors.items():
        planes = loop.assign(e=error).groupby(PLANE).e.median()
        means[name] = planes.abs().mean()
        print(f"  {name:32s} {planes.abs().median():5.2f} {means[name]:5.2f} {planes.mean():+5.2f}")

    planes = loop.groupby(PLANE).agg(r=("r", "median"), r_star=("r_star", "first"),
                                     D=("D", "first"), lowest=("lowest", "median"))
    share = planes.lowest / planes.D
    figure, (dots, bars) = plt.subplots(1, 2, figsize=(12, 5), layout="constrained",
                                        width_ratios=(1.25, 1))
    dots.plot([0, 60], [0, 60], "--", color="#8a8984", lw=1.5)
    dots.text(44, 47, "exactly right", rotation=40, color="#555555", ha="center")
    for name, low, high, color, marker in GROUPS:
        part = planes[(share > low) & (share <= high) & (planes.r_star > 5)]
        dots.scatter(part.r_star, part.r, s=48, color=color, marker=marker, edgecolor="white",
                     lw=0.8, label=f"{name} ({len(part)})")
        print(f"{name}: {len(part)} planes, median r / r* {(part.r / part.r_star).median():.2f}")
    dots.set(xlabel="wanted blur r* (px)", ylabel="measured blur r (px)", xlim=(0, 60),
             ylim=(0, 62), title="Tiled, no correction: planes that want more than 5 px")
    dots.legend(frameon=False, loc="upper left")
    names = ["no correction", "best case for A:\none curve", "best case for a\ntile-aware A"]
    values = list(means.values())
    bars.barh(names[::-1], values[::-1], color=["#2a78d6", "#8a8984", "#8a8984"], height=0.55)
    for i, value in enumerate(values[::-1]):
        bars.text(value + 0.08, i, f"{value:.1f} px", va="center")
    bars.set(xlabel="mean error per plane (px)", xlim=(0, 5.4),
             title="Error that would remain (predicted, not yet run)")
    for axis in (dots, bars):
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_axisbelow(True)
    dots.grid(color="#e6e5e1", lw=0.8)
    figure.savefig(OUT, dpi=130)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
