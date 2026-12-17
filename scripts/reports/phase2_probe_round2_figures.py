"""Summary figures for reports/experiments/phase2_probe_round2.md.

Run from the repository root, with the round-2 runs in runs/phase2/once/:
    python scripts/reports/phase2_probe_round2_figures.py
Writes texture_r_vs_D.png, points_growth_survival.png and grey_background_vs_D.png to
reports/figures/phase2_probe_round2/.
"""
import csv, math, collections, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "src")
from bokehfid.io import load_image_float, srgb_to_linear

O = Path("runs/phase2/once"); F = Path("reports/figures/phase2_probe_round2"); F.mkdir(parents=True, exist_ok=True)
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
REF, GRID = "#8a8a8a", "#e4e4e4"
def rows(n): return list(csv.DictReader(open(O / n / "samples.csv")))
def quiet(ax):
    ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True); ax.spines[["top", "right"]].set_visible(False)

# 1. texture
fig, ax = plt.subplots(figsize=(8, 6))
top = 230
for slope, st, lab in ((1, "--", "r = D (diameter)"), (2, ":", "r = 2D (radius)")):
    ax.plot([0, 105], [0, 105 * slope], st, color=REF, lw=1.2)
    at = 100 if slope == 1 else 85
    ax.annotate(lab, (at, slope * at), textcoords="offset points", xytext=(-8, 4), ha="right", color="#666666", fontsize=9)
g0 = rows("card_00_grid_sh0_s0"); g1 = rows("card_01_grid_sh0_s0")
ax.scatter([float(r["D"]) for r in g0], [float(r["r"]) for r in g0], s=40, color=C[0], ec="white", zorder=3, label="bark (card_00), 3×3 grid")
ok1 = [r for r in g1 if float(r["D"]) < 80]
ax.scatter([float(r["D"]) for r in ok1], [float(r["r"]) for r in ok1], s=40, color=C[1], ec="white", zorder=3, label="brick (card_01), 3×3 grid")
bad = [r for r in g1 if float(r["D"]) >= 80]
ax.scatter([float(r["D"]) for r in bad], [float(r["r"]) for r in bad], s=60, facecolors="none", edgecolors=C[1], lw=1.5, zorder=3,
           label="brick, cell blurred flat: not measurable")
for L in (40, 65):
    v = [float(r["r"]) for r in rows(f"card_00_const_L{L}_s0")]
    ax.errorbar([L], [np.mean(v)], yerr=[np.std(v)], fmt="s", ms=8, color=C[0], mec="white", capsize=4, zorder=4,
                label="bark, constant map (mean ± sd of 9 boxes)" if L == 40 else None)
ax.annotate("220 = the largest size\nthe ruler tries", (100, 220), textcoords="offset points", xytext=(-4, -12), ha="right", va="top", fontsize=9, color="#666666")
ax.set(xlim=(0, 105), ylim=(0, top), xlabel="requested D (Genfocus units)", ylabel="measured r, blur diameter (px)",
       title="Texture: measured blur against request (seed 0)")
ax.legend(loc="upper left", frameon=False, fontsize=9); quiet(ax); fig.tight_layout(); fig.savefig(F / "texture_r_vs_D.png", dpi=120); plt.close(fig)

# 2. points
boards = [("points_00_voronoi_sh0_s0", "2.5 px, black"), ("board_08px_black_voronoi_sh0_s0", "8 px, black"),
          ("board_08px_grey_voronoi_sh0_s0", "8 px, grey"), ("board_16px_black_voronoi_sh0_s0", "16 px, black"),
          ("board_16px_grey_voronoi_sh0_s0", "16 px, grey")]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5.6))
D = np.linspace(0, 40, 100)
a1.plot(D, np.hypot(2 * D, 16) - 16, ":", color=REF, lw=1.4)
a1.annotate("expected if r = 2D (16 px ball)", (39, math.hypot(78, 16) - 16), textcoords="offset points", xytext=(-6, 4), ha="right", fontsize=9, color="#666666")
offs = np.linspace(-0.6, 0.6, len(boards))
for (n, lab), col, o in zip(boards, C, offs):
    rs = rows(n)
    ok = [r for r in rs if r["r"]]
    a1.scatter([float(r["D"]) + o for r in ok], [float(r["r"]) - float(r["r_aif"]) for r in ok], s=34, color=col, ec="white", zorder=3, label=lab)
    by = collections.defaultdict(list)
    for r in rs: by[float(r["D"])].append(bool(r["r"]))
    lv = sorted(by); a2.plot(lv, [100 * np.mean(by[l]) for l in lv], "-o", color=col, lw=2, ms=6, mec="white", label=lab)
a1.axhline(0, color=REF, lw=0.8)
a1.set(xlim=(-1.5, 42), ylim=(-6, 82), xlabel="requested D", ylabel="r − sphere's own size (px)", title="How much the surviving lights grew")
a2.set(xlim=(-1.5, 42), ylim=(-5, 105), xlabel="requested D", ylabel="spheres found (%)", title="How many lights survived")
for a in (a1, a2): quiet(a)
a1.legend(frameon=False, fontsize=9, loc="upper left", title="sphere size, background", title_fontsize=9)
a2.annotate("2.5 px and 8 px on black overlap", (6, 0), textcoords="offset points", xytext=(6, 8), fontsize=9, color="#666666")
a2.legend(frameon=False, fontsize=9, loc="upper right", title="sphere size, background", title_fontsize=9)
fig.suptitle("Point lights under Voronoi maps (seed 0)"); fig.tight_layout(); fig.savefig(F / "points_growth_survival.png", dpi=120); plt.close(fig)

# 3. grey background
fig, ax = plt.subplots(figsize=(8, 5.2))
for (n, lab), col in ((("board_08px_grey_voronoi_sh0_s0", "8 px, grey"), C[2]), (("board_16px_grey_voronoi_sh0_s0", "16 px, grey"), C[4])):
    out = srgb_to_linear(load_image_float(O / n / "output.png")).mean(2)
    rs = rows(n); cen = np.array([[float(r["x"]), float(r["y"])] for r in rs]); Dv = np.array([float(r["D"]) for r in rs])
    ys, xs = np.mgrid[0:1024, 0:1024] + 0.5
    d2 = (xs[None] - cen[:, 0, None, None]) ** 2 + (ys[None] - cen[:, 1, None, None]) ** 2
    rid = d2.argmin(0); far = d2.min(0) > 30 ** 2
    bg = [np.median(out[(rid == k) & far]) for k in range(len(rs))]
    ax.scatter(Dv, bg, s=34, color=col, ec="white", zorder=3, label=lab)
ax.axhline(0.0497, color=REF, ls="--", lw=1.2); ax.annotate("background in the input (0.05)", (40, 0.0497), textcoords="offset points", xytext=(-4, 5), ha="right", fontsize=9, color="#666666")
ax.set(xlabel="requested D in that region", ylabel="background brightness in the output (linear)", title="The map shows up as brightness on a flat background")
ax.legend(frameon=False, loc="upper left"); quiet(ax); fig.tight_layout(); fig.savefig(F / "grey_background_vs_D.png", dpi=120); plt.close(fig)
print("ok")
