"""The response curve without tiles, next to the tiled one (Phase 3 Step 4). No GPU.

Run from the repo root: python scripts/reports/phase3_untiled_curve_figure.py
Writes reports/figures/phase3_untiled_curve.png. Dots are regions averaged over their seeds, after
the confidence rule. Lines are curve c (isotonic, blurred regions only), drawn only where there
are readings.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from bokehfid.response import ResponseCurve, average_seeds, filter_readings  # noqa: E402

BLUE, GREY, INK = "#2a78d6", "#8a8984", "#333333"
OUT = ROOT / "reports/figures/phase3_untiled_curve.png"


def main():
    cells = average_seeds(filter_readings(pd.read_csv(ROOT / "runs/phase3/samples_untiled.csv"),
                                          tiled=False))
    untiled = ResponseCurve.from_json(
        ROOT / "runs/phase3/response/response_texture_untiled_c.json")
    tiled = ResponseCurve.from_json(ROOT / "reports/response/response_texture_c.json")

    figure, (whole, small) = plt.subplots(1, 2, figsize=(12, 5.4), layout="constrained")
    for axis, d_max, r_max in ((whole, 104, 340), (small, 31, 85)):
        axis.plot([0, d_max], [0, 2 * d_max], ":", color=INK, lw=1.5, label="perfect: r = 2D")
        axis.plot(tiled.iso_x, tiled.iso_y, color=GREY, lw=2, label="tiled curve")
        axis.scatter(cells.D, cells.r_mean, s=26, facecolor="none", edgecolor=BLUE, lw=1,
                     alpha=0.7, label="untiled: one region")
        axis.plot(untiled.iso_x, untiled.iso_y, color=BLUE, lw=2.5, label="untiled curve")
        axis.set(xlim=(0, d_max), ylim=(0, r_max), xlabel="requested D (Genfocus units)")
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(color="#e6e5e1", lw=0.8)
        axis.set_axisbelow(True)
    whole.set(ylabel="measured blur r (px)", title="Whole range")
    small.set(title="D up to 30: what our lenses need")
    top = untiled.iso_x[-1]
    whole.axvspan(top, 104, color="#f1f0ec", zorder=0)
    whole.text((top + 104) / 2, 20, "no reliable\nreading\nat D = 100", ha="center", color=INK)
    whole.legend(frameon=False, loc="upper left")
    figure.savefig(OUT, dpi=130)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
