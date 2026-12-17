"""Figures for reports/experiments/phase2_sweep.md.

Run from the repository root, with the sweep in runs/phase2/ (samples.csv and sweep/):
    python scripts/reports/phase2_sweep_figures.py
Writes to reports/figures/phase2_sweep/:
    r_vs_D.png          measured r against D, every card, tiled runs
    low_D_cells.png     every cell with D <= 12: blurred or left sharp
    tiling.png          tiled against untiled, constant maps
    map_types.png       drawing: a grid map and a constant map, with the measured boxes
    grid_vs_const_options.png  drawing: four ways to combine grid and constant maps
    low_D_context.png   card_00 shuffle 0 and 1 side by side (the same cell, D = 4)
    const10_tiling.png  card_01, D = 10 everywhere, tiled and untiled (top-left corner)
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

R = Path("runs/phase2"); F = Path("reports/figures/phase2_sweep"); F.mkdir(parents=True, exist_ok=True)
C = {"card_00": "#257de0", "card_01": "#f47230", "card_02": "#00b894", "card_03": "#f2a600"}
NAME = {"card_00": "bark", "card_01": "brick", "card_02": "cobblestone", "card_03": "denim"}
REF, GRID = "#8a8a8a", "#e4e4e4"
CONF_MIN = 0.7  # only to draw low-confidence points hollow; the fit's threshold is a Step 5 decision


def quiet(ax):
    ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True); ax.spines[["top", "right"]].set_visible(False)


def refs(ax, xmax):
    for slope, st, lab in ((1, "--", "r = D"), (2, ":", "r = 2D")):
        ax.plot([0, xmax], [0, xmax * slope], st, color=REF, lw=1.2)
        at = xmax * (0.97 if slope == 1 else 0.75)
        ax.annotate(lab, (at, slope * at), textcoords="offset points", xytext=(-6, 4), ha="right", color="#666666", fontsize=9)


d = pd.read_csv(R / "samples.csv")
ok = d[d.status == "ok"].copy()
t = ok[ok.tiled]

# 1. r against D, the whole range: one point per (card, cell, shuffle) = mean over the 3 seeds for grid
fig, ax = plt.subplots(figsize=(9, 6.5))
refs(ax, 105)
offs = dict(zip(C, (-1.2, -0.4, 0.4, 1.2)))
for sc, col in C.items():
    g = t[(t.scene == sc) & (t.map_type == "grid")].groupby(["shuffle", "region", "D"]).agg(r=("r", "mean"), conf=("confidence", "median")).reset_index()
    hi, lo = g[g.conf >= CONF_MIN], g[g.conf < CONF_MIN]
    ax.scatter(hi.D + offs[sc], hi.r, s=30, color=col, ec="white", lw=0.6, zorder=3, label=f"{NAME[sc]} ({sc})")
    ax.scatter(lo.D + offs[sc], lo.r, s=30, facecolors="none", edgecolors=col, lw=1.2, zorder=3)
    c = t[(t.scene == sc) & (t.map_type == "const")]
    m = c.groupby("D").r.agg(["mean", "std"]).reset_index()
    ax.errorbar(m.D + offs[sc], m["mean"], yerr=m["std"], fmt="s", ms=7, color=col, mec="white", capsize=3, zorder=4)
ax.scatter([], [], s=30, facecolors="none", edgecolors="#555555", label=f"confidence < {CONF_MIN}")
ax.errorbar([], [], yerr=[], fmt="s", ms=7, color="#555555", mec="white", capsize=3, label="constant map: mean ± sd of 9 boxes")
ax.axvline(41, color=GRID, lw=6, zorder=0)
ax.annotate("grid maps (0–40)", (20, 205), ha="center", fontsize=9, color="#666666")
ax.annotate("constant maps (50–100)", (72, 205), ha="center", fontsize=9, color="#666666")
ax.set(xlim=(-2, 105), ylim=(0, 215), xlabel="requested D (Genfocus units)", ylabel="measured r, blur diameter (px)",
       title="Measured blur against request, all cards (tiled, seeds 0–2)")
ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.93), frameon=False, fontsize=9); quiet(ax)
fig.tight_layout(); fig.savefig(F / "r_vs_D.png", dpi=120); plt.close(fig)

# 2. low D: each cell's three seeds, coloured by card
fig, ax = plt.subplots(figsize=(9, 5.5))
refs(ax, 13)
low = t[(t.map_type == "grid") & (t.D <= 12)]
for sc, col in C.items():
    g = low[low.scene == sc].groupby(["shuffle", "region", "D"]).r.agg(["mean", "min", "max"]).reset_index()
    x = g.D + offs[sc] * 0.25
    ax.errorbar(x, g["mean"], yerr=[g["mean"] - g["min"], g["max"] - g["mean"]], fmt="o", ms=6, color=col, mec="white",
                capsize=2, lw=1, zorder=3, label=NAME[sc])
c10 = t[(t.map_type == "const") & (t.D == 10)]
for sc in ("card_00", "card_01"):
    v = c10[c10.scene == sc].r
    ax.errorbar([10 + offs[sc] * 0.25], [v.mean()], yerr=[v.std()], fmt="s", ms=7, color=C[sc], mec="white", capsize=3, zorder=4)
ax.annotate("constant D = 10\n(squares)", (10, 6), textcoords="offset points", xytext=(18, -18), fontsize=9, color="#666666",
            arrowprops=dict(arrowstyle="-", color=REF, lw=0.8))
ax.axhspan(0, 3, color="#f3f3f3", zorder=0)
ax.annotate("the sharp floor (D = 0 gives 1.6–3.4 px)", (0.3, 0.6), fontsize=9, color="#666666")
ax.set(xlim=(-0.8, 13), ylim=(0, 27), xlabel="requested D", ylabel="measured r (px)",
       title="Low D: a cell is either blurred to about 2D or left sharp\n(one point per cell: mean of 3 seeds, bar = min to max)")
ax.legend(loc="upper left", frameon=False, fontsize=9); quiet(ax)
fig.tight_layout(); fig.savefig(F / "low_D_cells.png", dpi=120); plt.close(fig)

# 3. tiling
tl = ok[(ok.map_type == "const") & (ok.D.isin([10, 30, 65])) & (ok.scene.isin(["card_00", "card_01"]))]
fig, ax = plt.subplots(figsize=(8, 5.5))
refs(ax, 70)
for sc in ("card_00", "card_01"):
    for tiled, mk, fill in ((True, "o", True), (False, "D", False)):
        m = tl[(tl.scene == sc) & (tl.tiled == tiled)].groupby("D").r.agg(["mean", "std"]).reset_index()
        ax.errorbar(m.D + (0.8 if sc == "card_01" else -0.8), m["mean"], yerr=m["std"], fmt=mk, ms=8, capsize=3,
                    color=C[sc], mfc=C[sc] if fill else "white", mec=C[sc], mew=1.5, zorder=3,
                    label=f"{NAME[sc]}, {'tiled (upstream default)' if tiled else 'untiled'}")
ax.set(xlim=(0, 72), ylim=(0, 185), xlabel="requested D (constant map)", ylabel="measured r (px), mean ± sd of 9 boxes",
       title="Tiled denoising gives less blur than untiled (seed 0)")
ax.legend(loc="upper left", frameon=False, fontsize=9); quiet(ax)
fig.tight_layout(); fig.savefig(F / "tiling.png", dpi=120); plt.close(fig)


# 4. two image pairs
def pair(a, b, out, crop=None, labels=("", "")):
    ims = [Image.open(R / "sweep" / x / "overlay.png").convert("RGB") for x in (a, b)]
    if crop:
        ims = [i.crop(crop) for i in ims]
    fig, axs = plt.subplots(1, 2, figsize=(12, 6.3))
    for ax, im, lab in zip(axs, ims, labels):
        ax.imshow(im); ax.set_title(lab, fontsize=11); ax.axis("off")
    fig.tight_layout(); fig.savefig(F / out, dpi=110); plt.close(fig)


pair("card_00_grid_sh0_s0", "card_00_grid_sh1_s0", "low_D_context.png",
     labels=("card_00, shuffle 0: top-left cell D = 4 -> r = 7.3", "card_00, shuffle 1: the same cell, D = 4 -> r = 1.9"))
pair("card_01_const_L10_s0", "card_01_const_L10_s0_untiled", "const10_tiling.png", crop=(0, 0, 512, 512),
     labels=("brick, D = 10 everywhere, tiled: r ≈ 2 (sharp)", "the same, untiled: r ≈ 12"))
print("wrote", sorted(p.name for p in F.iterdir()))


# 5. drawings for report section 5.1: the two map types, and the four ways to combine them
from matplotlib.patches import Rectangle, FancyArrowPatch

GRID_C, CONST_C, NEW_C = "#257de0", "#f47230", "#00b894"
cmap = plt.get_cmap("viridis")

fig, axs = plt.subplots(1, 2, figsize=(11, 5.4))
levels = [[4, 6, 0], [16, 30, 16], [25, 2, 8]]          # card_00, shuffle 1
for ax, title in zip(axs, ("Grid map (D = 0–40): 9 cells, each its own D",
                           "Constant map (D = 50–100): one D everywhere")):
    ax.set(xlim=(0, 1024), ylim=(1024, 0), aspect="equal", xticks=[], yticks=[]); ax.set_title(title, fontsize=11)
for i in range(3):
    for j in range(3):
        L = levels[i][j]; x0, y0 = j * 1024 / 3, i * 1024 / 3
        axs[0].add_patch(Rectangle((x0, y0), 1024 / 3, 1024 / 3, color=cmap(L / 100), ec="white", lw=2))
        axs[0].add_patch(Rectangle((x0 + 120, y0 + 120), 1024 / 3 - 240, 1024 / 3 - 240, fill=False, ec="#ffd400", lw=2))
        axs[0].text(x0 + 1024 / 6, y0 + 1024 / 6, f"D={L}", ha="center", va="center", color="white", fontsize=12, weight="bold")
axs[1].add_patch(Rectangle((0, 0), 1024, 1024, color=cmap(65 / 100)))
for i in range(3):
    for j in range(3):
        x0, y0 = j * 1024 / 3, i * 1024 / 3
        axs[1].add_patch(Rectangle((x0 + 40, y0 + 40), 1024 / 3 - 80, 1024 / 3 - 80, fill=False, ec="#ffd400", lw=2))
axs[1].text(512, 512, "D=65", ha="center", va="center", color="white", fontsize=16, weight="bold")
fig.text(0.5, 0.02, "yellow = the box the ruler measures (101 px in a grid cell, 261 px in a constant map). "
         "Colour = D.\nA real depth map changes from place to place, like the grid.", ha="center", fontsize=10, color="#444444")
fig.tight_layout(rect=(0, 0.09, 1, 1)); fig.savefig(F / "map_types.png", dpi=110); plt.close(fig)

# the data each option starts from: grid cells (seed-averaged) and constant-map card means, all cards
gc = t[t.map_type == "grid"].groupby(["scene", "shuffle", "region", "D"]).r.mean().reset_index()
gc = gc[gc.D >= 8]                                    # the dead zone is a separate question
cc = t[(t.map_type == "const") & (t.D >= 50)].groupby(["scene", "D"]).r.mean().reset_index()
c30 = t[(t.map_type == "const") & (t.D == 30)].groupby("scene").r.mean()
gmed, cmed = gc.groupby("D").r.median(), cc.groupby("D").r.median()
SCALE = 0.92

fig, axs = plt.subplots(2, 2, figsize=(13, 10), sharex=True, sharey=True)
panels = [("1. Pool them as they are", "pool"), ("2. Scale the constant points down (× 0.92)", "scale"),
          ("3. Two curves, the gap reported", "two"), ("4. Measure the overlap (8 more runs)", "overlap")]
for ax, (title, kind) in zip(axs.flat, panels):
    refs(ax, 105)
    ax.scatter(gc.D, gc.r, s=26, color=GRID_C, ec="white", lw=0.5, zorder=3, label="grid cell (mean of 3 seeds)")
    cy = cc.r * (SCALE if kind == "scale" else 1)
    if kind == "scale":
        ax.scatter(cc.D, cc.r, s=40, marker="s", facecolors="none", edgecolors=CONST_C, lw=1, alpha=0.5, zorder=2,
                   label="constant map, before scaling")
        for D in cmed.index:
            ax.add_patch(FancyArrowPatch((D + 2.5, cmed[D]), (D + 2.5, cmed[D] * SCALE), arrowstyle="-|>",
                                         mutation_scale=10, color=CONST_C, lw=1.2))
    ax.scatter(cc.D, cy, s=40, marker="s", color=CONST_C, ec="white", lw=0.5, zorder=3,
               label="constant map (mean of 9 boxes, per card)" + (" × 0.92" if kind == "scale" else ""))
    if kind == "pool":
        x = list(gmed.index) + list(cmed.index); y = list(gmed.values) + list(cmed.values)
        ax.plot(x, y, color="#333333", lw=2, zorder=4, label="one curve through both")
        ax.annotate("step: the map type changes here,\nnot only D", xy=(45, (gmed[40] + cmed[50]) / 2), xytext=(50, 30),
                    fontsize=9, arrowprops=dict(arrowstyle="-", color="#333333", lw=0.8))
        ax.axvspan(40, 50, color="#fde2d0", zorder=0)
    elif kind == "scale":
        x = list(gmed.index) + list(cmed.index); y = list(gmed.values) + list(cmed.values * SCALE)
        ax.plot(x, y, color="#333333", lw=2, zorder=4, label="one curve, smoother")
        ax.annotate("0.92 = grid / constant at D = 30,\nmeasured on bark and brick only", xy=(30, 54), xytext=(34, 12),
                    fontsize=9, arrowprops=dict(arrowstyle="-", color="#333333", lw=0.8))
    elif kind == "two":
        ax.plot(gmed.index, gmed.values, color=GRID_C, lw=2, zorder=4, label="grid curve (0–40)")
        ax.plot(cmed.index, cmed.values, color=CONST_C, lw=2, zorder=4, label="constant curve (50–100)")
        ax.plot([40, 50], [gmed[40], cmed[50]], ":", color="#333333", lw=1.5, zorder=4)
        ax.annotate("gap: no data from the\nsame map type here", xy=(45, (gmed[40] + cmed[50]) / 2), xytext=(50, 30),
                    fontsize=9, arrowprops=dict(arrowstyle="-", color="#333333", lw=0.8))
    else:
        ax.scatter([30] * len(c30), c30.values, s=40, marker="s", color=CONST_C, ec="white", lw=0.5, zorder=3)
        new = [20, 40]
        for k, D in enumerate(new):
            lo, hi = gmed[D], gmed[D] / SCALE * 1.06
            ax.plot([D, D], [lo, hi], color=NEW_C, lw=6, alpha=0.35, solid_capstyle="round", zorder=5,
                    label="new: constant D = 20, 40 on 4 cards,\nexpected somewhere in this range" if k == 0 else None)
            ax.text(D + 1.8, hi + 2, "?", color=NEW_C, fontsize=14, weight="bold")
        ax.plot(gmed.index, gmed.values, color=GRID_C, lw=2, zorder=4, label="grid curve")
        ax.annotate("compare grid and constant at\nD = 20, 30, 40 on every card:\nis the gap a fixed 8%,\nor does it grow with D?",
                    xy=(40, 75), xytext=(48, 15), fontsize=9, arrowprops=dict(arrowstyle="-", color="#333333", lw=0.8))
    ax.set_title(title, fontsize=12, loc="left"); ax.legend(loc="upper left", frameon=False, fontsize=8.5); quiet(ax)
    ax.set(xlim=(0, 105), ylim=(0, 215))
for ax in axs[1]:
    ax.set_xlabel("requested D")
for ax in axs[:, 0]:
    ax.set_ylabel("measured r (px)")
fig.suptitle("Combining grid maps (D ≤ 40) and constant maps (D ≥ 50): four options\n"
             "lines join the median per D: a drawing to show each option, not the fit", fontsize=12)
fig.tight_layout(); fig.savefig(F / "grid_vs_const_options.png", dpi=110); plt.close(fig)
print("wrote map_types.png and grid_vs_const_options.png")
