"""Numbers and figure behind the Phase 3 Step 1 answers (reports/checkpoints/phase3.md).

No GPU. Reads only the Phase 2 sweep readings and the calibration layout (never the test scenes).
Run from the repo root: python scripts/reports/phase3_step1_inversion.py

1. Which desired blurs r* do the 4 calibration texture scenes x 6 lens configs ask for?
2. Expected |r - r*| of each way to choose D, from the Phase 2 cells. The curve is fitted on
   three cards and scored on the fourth, so no choice is scored on the cells that shaped it.
3. Isotonic against line, scored the same way.

The inversion here is a sketch for comparing options. The real one is
bokehfid.response.invert_response (Step 2).
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "blender")]

from bokehfid.optics import coc_diameter_px  # noqa: E402
from bokehfid.response import average_seeds, filter_readings, fit_response  # noqa: E402
from layout import CAMERA, all_configs, texture_layout  # noqa: E402

METHODS = ["naive", "a", "b", "c", "c line"]
COLORS = {"naive": "0.5", "a": "#2a7de1", "b": "#f07030", "c": "#00b894"}
R_TEST = [3, 4, 5, 6, 8, 10, 12, 15, 20, 30, 40]
TEXTURE_NAMES = [f"t{i}" for i in range(8)]  # names do not affect the depths


def load_cells():
    c = average_seeds(filter_readings(pd.read_csv(ROOT / "reports/phase2_samples.csv")))
    return c[~((c.map_type != "grid") & c.D.isin([10, 30]))]  # the tiling check's extra runs


def knots(curve, r0):
    """(r, D) knots with strictly increasing r: equal-r runs merge into their middle D.

    Option c has no reading at D = 0 (no blurred cell there), so it gets the sharp reading r0.
    """
    x, y = np.array(curve.iso_x), np.array(curve.iso_y)
    if curve.option == "c":
        x, y = np.r_[0.0, x], np.r_[r0, y]
    r = np.unique(y)
    return r, np.array([(x[y == v].min() + x[y == v].max()) / 2 for v in r])


def choose_D(method, curves, r0, r_star):
    if method == "naive":
        return np.clip(np.asarray(r_star, float) / 2, 0, 100)
    if method == "c line":
        return np.clip((np.asarray(r_star, float) - curves["c"].b) / curves["c"].a, 0, 100)
    return np.interp(r_star, *knots(curves[method], r0))  # a holds D = 8 below its first knot


def fit_all(cells):
    r0 = np.average(cells.r_mean[cells.D == 0], weights=cells.n_seeds[cells.D == 0])
    return {o: fit_response(cells.D, cells.r_mean, cells.n_seeds, option=o) for o in "abc"}, r0


def expected_error(cells, D, r_star):
    """Mean |r - r*| at D, interpolated between the two nearest measured levels."""
    g = [(lv, np.average(abs(q.r_mean - r_star), weights=q.n_seeds)) for lv, q in cells.groupby("D")]
    return np.interp(D, *zip(*g))


def main():
    cells = load_cells()
    grid = cells[cells.map_type == "grid"]
    cards = sorted(cells.scene.unique())

    print("1. r* of the calibration planes (one row per config, planes of 4 scenes pooled)")
    all_r = []
    for cfg in all_configs():
        r = np.array([coc_diameter_px(p["depth_m"], cfg["focus_m"], cfg["N"], CAMERA)
                      for s in range(4) for p in texture_layout(s, TEXTURE_NAMES)])
        all_r.append(r)
        print(f"   {cfg['name']}: median {np.median(r):.1f}, max {r.max():.1f}, "
              f"infinity {coc_diameter_px(1e9, cfg['focus_m'], cfg['N'], CAMERA):.1f}")
    all_r = np.concatenate(all_r)
    for lo, hi in [(0, 2.2), (2.2, 4.5), (4.5, 13.2), (13.2, 65.8), (65.8, 999)]:
        print(f"   r* in [{lo}, {hi}): {np.mean((all_r >= lo) & (all_r < hi)):.0%} of {all_r.size}")

    print("2. expected |r - r*| on the held-out card, px (requested D, all-card fit)")
    full, r0 = fit_all(cells)
    folds = [(fit_all(cells[cells.scene != s]), grid[grid.scene == s]) for s in cards]

    def score(m, rs):
        return np.mean([expected_error(te, choose_D(m, cv, z, rs), rs) for (cv, z), te in folds])

    print("   r*    " + "".join(f"{m:>15}" for m in METHODS))
    for rs in R_TEST:
        print(f"   {rs:<6}" + "".join(
            f"{score(m, rs):8.1f} ({float(choose_D(m, full, r0, rs)):4.1f})" for m in METHODS))
    for name, rr in [("all planes", all_r), ("planes with r* in 2.2-13.2",
                                              all_r[(all_r > 2.2) & (all_r < 13.2)])]:
        print(f"   {name}: " + ", ".join(
            f"{m} {np.mean([score(m, r) for r in rr]):.2f}" for m in METHODS))

    for i, s in enumerate(cards):
        (cv, z), te = folds[i]
        print(f"   held-out {s}, all planes: " + ", ".join(
            f"{m} {np.mean([expected_error(te, choose_D(m, cv, z, r), r) for r in all_r]):.2f}"
            for m in METHODS))

    print("3. isotonic vs line, held-out card, mean |prediction - r|, px")
    for o in "bc":
        e = {"isotonic": [], "line": []}
        for s in cards:
            f = fit_all(cells[cells.scene != s])[0][o]
            te = grid[(grid.scene == s) & (grid.D >= 8)]
            e["isotonic"] += list(abs(f.predict(te.D) - te.r_mean))
            e["line"] += list(abs(f.predict_parametric(te.D) - te.r_mean))
        print(f"   {o}, grid cells D = 8-40: " + ", ".join(f"{k} {np.mean(v):.2f}" for k, v in e.items()))

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
    r = np.linspace(0, 20, 801)
    for m, label in [("naive", "no correction: r*/2"), ("a", "a, held at D = 8"),
                     ("b", "b: average of sharp and blurred"), ("c", "c: blurred cells only")]:
        ax[0].plot(r, choose_D(m, full, r0, r), color=COLORS[m], lw=2.2, label=label,
                   ls="--" if m == "naive" else "-")
    ax[0].set(xlabel="desired blur r* (px)", ylabel="requested D", xlim=(0, 20), ylim=(0, 12),
              title="What each option asks for (small blurs)")
    ax[0].legend(frameon=False)
    low = grid[grid.D <= 12]
    ax[1].plot(low.D, low.r_mean, "o", mfc="white", mec="0.3", label="one grid cell (seed mean)")
    for o in "bc":
        kr, kd = knots(full[o], r0)
        ax[1].plot(kd, kr, color=COLORS[o], lw=2.2, label=f"curve {o}")
    ax[1].set(xlabel="requested D", ylabel="measured blur r (px)", xlim=(-0.4, 12.4), ylim=(0, 26),
              title="The cells behind it: two groups below D = 8")
    ax[1].legend(frameon=False)
    for x in ax:
        x.spines[["top", "right"]].set_visible(False)
        x.grid(color="0.9")
        x.set_axisbelow(True)
    fig.tight_layout()
    out = ROOT / "reports/figures/phase3_step1_options.png"
    fig.savefig(out, dpi=130)
    print("wrote", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
