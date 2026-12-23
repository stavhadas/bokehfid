"""Phase 3 Step 2 figure: Correction A next to the Phase 2 curve it inverts. No GPU.

Run from the repo root: python scripts/reports/phase3_step2_inverse_figure.py
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from bokehfid.correction import correct_A, correct_none  # noqa: E402
from bokehfid.response import ResponseCurve, inverse_knots  # noqa: E402

GREEN, GRAY = "#00b894", "0.5"

curve = ResponseCurve.from_json(ROOT / "reports/response/response_texture_c.json")
knot_r, knot_D = inverse_knots(curve)
r = np.linspace(0, 80, 1601)
D_max = 50

fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 5))
left.plot(knot_D, knot_r, "o-", color=GREEN, lw=2.2, ms=5, label="measured curve c, r = g(D)")
left.plot([0, D_max], [0, 2 * D_max], "--", color=GRAY, label="what the units promise, r = 2D")
left.set(xlim=(0, D_max), ylim=(0, 80), xlabel="requested D", ylabel="measured blur r (px)",
         title="Measured: what BokehNet does")
right.plot(r, correct_A(r, curve), color=GREEN, lw=2.2, label="Correction A, D = g⁻¹(r*)")
right.plot(knot_r, knot_D, "o", color=GREEN, ms=5)
right.plot(r, correct_none(r), "--", color=GRAY, label="no correction, D = r*/2")
right.set(xlim=(0, 80), ylim=(0, D_max), xlabel="desired blur r* (px)", ylabel="requested D",
          title="Correction A: what we ask for (axes swapped)")
for ax in (left, right):
    ax.legend(frameon=False, loc="upper left")
    ax.grid(color="0.9")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
out = ROOT / "reports/figures/phase3_inverse.png"
fig.savefig(out, dpi=130)
print("wrote", out.relative_to(ROOT))
for value in (2, 5, 10, 15, 20, 30, 40, 56, 80):
    print(f"r* = {value:>2} px: none D = {correct_none(value):5.1f}, A D = {correct_A(value, curve):5.1f}")
