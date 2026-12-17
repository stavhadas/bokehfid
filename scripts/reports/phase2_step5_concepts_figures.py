"""Figures for reports/guides/phase2_step5_fitting_concepts.md.

Every figure uses TOY data, made up here, not the sweep: the thresholds are decided before
anyone sees a curve fitted to the real readings (Phase 2, Step 5).

Run from the repository root:
    python scripts/reports/phase2_step5_concepts_figures.py
Writes to reports/figures/phase2_step5_concepts/.
"""
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

F = Path("reports/figures/phase2_step5_concepts"); F.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, GREEN, YELLOW, RED = "#257de0", "#f47230", "#00b894", "#f2a600", "#d63031"
REF, GRID, INK = "#8a8a8a", "#e4e4e4", "#333333"
rng = np.random.default_rng(7)


def quiet(ax):
    ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True); ax.spines[["top", "right"]].set_visible(False)


def toy_tag(fig):
    fig.text(0.995, 0.005, "toy data, not the sweep", ha="right", va="bottom", fontsize=8, color="#999999")


def save(fig, name):
    toy_tag(fig); fig.tight_layout(); fig.savefig(F / name, dpi=115); plt.close(fig)


def toy_g(D):
    """A made-up response: close to linear, bending down at high D."""
    D = np.asarray(D, float)
    return 2 + 1.75 * D - 0.0055 * np.maximum(D - 40, 0) ** 2


# 1. average over seeds first -------------------------------------------------------------
fig, axs = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
cells_D = np.array([8, 12, 16, 20, 25, 30, 40, 8, 16, 25, 40])
seed_r = toy_g(cells_D)[:, None] * rng.normal(1, 0.04, (len(cells_D), 3))
for k in range(3):
    axs[0].scatter(cells_D + (k - 1) * 0.5, seed_r[:, k], s=22, color=[BLUE, ORANGE, GREEN][k], label=f"seed {k}", zorder=3)
axs[0].set_title("Raw: 3 readings per cell (one per seed)", loc="left", fontsize=11)
axs[0].legend(frameon=False, fontsize=9, loc="upper left")
m, s = seed_r.mean(1), seed_r.std(1, ddof=1)
axs[1].errorbar(cells_D, m, yerr=s, fmt="o", color=INK, capsize=3, ms=5, zorder=3, label="mean of 3 seeds, bar = sd")
axs[1].set_title("What the fit sees: one point per cell", loc="left", fontsize=11)
axs[1].legend(frameon=False, fontsize=9, loc="upper left")
axs[1].annotate("two cells at the same D:\nkept as two points,\nnot averaged together", xy=(16.3, m[8]), xytext=(22, 15),
                fontsize=9, arrowprops=dict(arrowstyle="-", color=INK, lw=0.8))
for ax in axs:
    ax.set(xlabel="requested D", xlim=(4, 44), ylim=(0, 85)); quiet(ax)
axs[0].set_ylabel("measured r (px)")
save(fig, "01_seed_average.png")

# 2. filtering by confidence: the trade-off -----------------------------------------------
n = 160
D2 = rng.choice([8, 12, 16, 20, 25, 30, 40, 50, 65, 80, 100], n)
conf = np.clip(rng.beta(6, 2, n) - 0.004 * D2 + 0.2, 0.05, 1.0)
good = toy_g(D2) * rng.normal(1, 0.05, n)
bad_r = toy_g(D2) * rng.normal(1, 0.45, n)                     # a low-confidence reading can be far off
r2 = np.where(conf > 0.55, good, np.where(rng.random(n) < 0.6, bad_r, good))
fig, axs = plt.subplots(1, 3, figsize=(15, 4.6))
sc = axs[0].scatter(D2, r2, c=conf, cmap="viridis", s=22, vmin=0, vmax=1, zorder=3)
fig.colorbar(sc, ax=axs[0], label="confidence")
axs[0].set(xlabel="requested D", ylabel="measured r (px)", title="Readings coloured by confidence")
axs[1].scatter(D2, conf, s=18, color=BLUE, zorder=3)
for thr, st in ((0.4, ":"), (0.6, "--"), (0.8, "-")):
    axs[1].axhline(thr, color=RED, ls=st, lw=1.2); axs[1].text(101, thr, f" {thr}", va="center", fontsize=9, color=RED)
axs[1].set(xlabel="requested D", ylabel="confidence", title="Where would each threshold cut?", xlim=(0, 110), ylim=(0, 1.02))
thr = np.linspace(0, 1, 101)
kept_all = [(conf >= t).mean() for t in thr]
kept_hi = [((conf >= t) & (D2 >= 65)).sum() / (D2 >= 65).sum() for t in thr]
axs[2].plot(thr, kept_all, color=BLUE, lw=2, label="all levels")
axs[2].plot(thr, kept_hi, color=ORANGE, lw=2, label="only D ≥ 65")
axs[2].set(xlabel="confidence threshold", ylabel="fraction of readings kept", title="The price: fewer readings, unevenly")
axs[2].legend(frameon=False, fontsize=9)
axs[2].annotate("high D loses readings first:\nthe top of the curve\nrests on fewer points", xy=(0.6, kept_hi[60]), xytext=(0.05, 0.12),
                fontsize=9, arrowprops=dict(arrowstyle="-", color=INK, lw=0.8))
for ax in axs:
    quiet(ax)
save(fig, "02_filtering.png")

# 3. isotonic regression: the pool adjacent violators algorithm ----------------------------
y = np.array([2.0, 5.0, 4.0, 9.0, 7.0, 6.0, 12.0, 14.0]); x = np.arange(1, 9)


def pava_snapshots(y):
    blocks, snaps = [], []                                 # each block: [sum, count, first index, last index]
    for i, v in enumerate(y):
        blocks.append([v, 1, i, i])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
            b = blocks.pop(); a = blocks.pop()
            blocks.append([a[0] + b[0], a[1] + b[1], a[2], b[3]])
            fit = np.full(len(y), np.nan)
            for s_, c_, i0, i1 in blocks:
                fit[i0:i1 + 1] = s_ / c_
            snaps.append((fit, (a[2], b[3])))
    return snaps


snaps = pava_snapshots(y)
fig, axs = plt.subplots(1, 4, figsize=(17, 4.4), sharey=True)
axs[0].scatter(x, y, s=50, color=BLUE, zorder=3)
for i in range(len(y) - 1):
    if y[i] > y[i + 1]:
        axs[0].plot(x[i:i + 2], y[i:i + 2], color=RED, lw=2.5, zorder=2)
axs[0].set_title("0. The data. Red = a step down\n(a 'violator' of monotone)", loc="left", fontsize=10.5)
titles = ["1. Pool the first violating pair:\nreplace both by their mean",
          "2. 9, 7 pooled to 8, then 6 still\nviolates: pool all three → 7.33"]
for ax, (fit, (i0, i1)), t in zip(axs[1:3], [snaps[0], snaps[2]], titles):
    ax.scatter(x, y, s=50, color=BLUE, alpha=0.35, zorder=3)
    ax.step(x, fit, where="mid", color=INK, lw=2, zorder=4)
    ax.axvspan(x[i0] - 0.45, x[i1] + 0.45, color="#fde2d0", zorder=0)
    ax.set_title(t, loc="left", fontsize=10.5)
iso = IsotonicRegression(increasing=True).fit(x, y)
xx = np.linspace(0, 9, 300)
axs[3].scatter(x, y, s=50, color=BLUE, alpha=0.35, zorder=3)
axs[3].plot(x, iso.predict(x), "o", color=INK, ms=6, zorder=5, label="fitted values (sklearn = PAVA)")
axs[3].plot(xx, IsotonicRegression(increasing=True, out_of_bounds="clip").fit(x, y).predict(xx), color=GREEN, lw=2,
            zorder=4, label="predict(): linear between,\nflat outside the data")
axs[3].set_title("3. No violators left: done.\nNon-decreasing, nothing else assumed", loc="left", fontsize=10.5)
axs[3].legend(frameon=False, fontsize=8.5, loc="upper left")
for ax in axs:
    ax.set(xlabel="D (toy)", xlim=(0, 9), ylim=(0, 16)); quiet(ax)
axs[0].set_ylabel("r (toy)")
save(fig, "03_pava_steps.png")

# 4. isotonic vs a straight line vs the hinge on a curved response --------------------------
Dg = np.repeat([8, 12, 16, 20, 25, 30, 40, 50, 65, 80, 100], 6).astype(float)
rg = toy_g(Dg) * rng.normal(1, 0.05, len(Dg))
fig, ax = plt.subplots(figsize=(9.5, 6))
ax.scatter(Dg, rg, s=18, color=BLUE, alpha=0.6, zorder=3, label="readings (toy)")
xx = np.linspace(0, 115, 400)
iso4 = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(Dg, rg)
ax.plot(xx, iso4.predict(xx), color=INK, lw=2.2, zorder=4, label="isotonic (predict: linear between steps)")
a1, b1 = np.polyfit(Dg, rg, 1)
ax.plot(xx, a1 * xx + b1, "--", color=ORANGE, lw=1.8, label=f"straight line, r = {a1:.2f}·D + {b1:.1f}")
ax.plot(xx, toy_g(xx), ":", color=GREEN, lw=2, label="the true toy curve (unknown in real life)")
ax.axvspan(100, 115, color="#f3f3f3", zorder=0)
ax.annotate("outside the data: isotonic\nstays flat (out_of_bounds='clip')", xy=(108, iso4.predict([108])[0]), xytext=(70, 20),
            fontsize=9, arrowprops=dict(arrowstyle="-", color=INK, lw=0.8))
ax.annotate("the line misses the bend\nat both ends: a systematic error", xy=(100, a1 * 100 + b1), xytext=(52, 175),
            fontsize=9, arrowprops=dict(arrowstyle="-", color=INK, lw=0.8))
ax.set(xlabel="requested D", ylabel="measured r (px)", xlim=(0, 115), ylim=(0, 200),
       title="Isotonic follows any monotone shape; a line assumes one")
ax.legend(frameon=False, fontsize=9, loc="upper left"); quiet(ax)
save(fig, "04_isotonic_vs_line.png")

# 5. the parametric model and the grid search over s --------------------------------------


def fit_hinge(D, r, k_grid):
    """For each kink position Dk: r = b + a*min(D, Dk) is linear in (a, b), so plain least
    squares is exact. Returns rows (SSE, a, b, s) with s = a*Dk + b."""
    out = []
    for Dk in k_grid:
        X = np.column_stack([np.minimum(D, Dk), np.ones_like(D)])
        (a_, b_), *_ = np.linalg.lstsq(X, r, rcond=None)
        out.append((np.sum((r - X @ [a_, b_]) ** 2), a_, b_, a_ * Dk + b_))
    return np.array(out)


Dh = np.repeat([5, 10, 15, 20, 30, 40, 50, 60, 70, 80, 90, 100], 4).astype(float)
rh = np.minimum(1.8 * Dh + 4, 120) + rng.normal(0, 4, len(Dh))
k_grid = np.linspace(10, 130, 481)
res = fit_hinge(Dh, rh, k_grid)
k = int(np.argmin(res[:, 0])); a_best, b_best, s_best = res[k, 1], res[k, 2], res[k, 3]
fig, axs = plt.subplots(1, 2, figsize=(14, 5.4))
ax = axs[0]
ax.scatter(Dh, rh, s=18, color=BLUE, alpha=0.6, zorder=3, label="readings (toy)")
xx = np.linspace(0, 105, 300)
ax.plot(xx, np.minimum(a_best * xx + b_best, s_best), color=INK, lw=2.2, zorder=4,
        label=f"r = min(a·D + b, s):  a = {a_best:.2f}, b = {b_best:.1f}, s = {s_best:.0f}")
ax.axhline(s_best, color=RED, ls=":", lw=1.2); ax.text(2, s_best + 3, "s: saturation (the ceiling)", color=RED, fontsize=9)
ax.annotate("b: offset at D = 0", xy=(0, b_best), xytext=(12, 2), fontsize=9, arrowprops=dict(arrowstyle="-", color=INK, lw=0.8))
ax.annotate("a: gain = slope\n(px of blur per unit of D)", xy=(30, a_best * 30 + b_best), xytext=(35, 25), fontsize=9,
            arrowprops=dict(arrowstyle="-", color=INK, lw=0.8))
kink = (s_best - b_best) / a_best
ax.axvline(kink, color=GRID, lw=5, zorder=0); ax.text(kink + 1, 10, f"kink at D = (s − b)/a ≈ {kink:.0f}", fontsize=9)
ax.set(xlabel="requested D", ylabel="measured r (px)", xlim=(0, 105), ylim=(0, 160), title="The three-number model")
ax.legend(frameon=False, fontsize=9, loc="upper left"); quiet(ax)
ax = axs[1]
ax.plot(k_grid, res[:, 0], color=BLUE, lw=2)
ax.plot([k_grid[k]], [res[k, 0]], "o", color=RED, ms=8, zorder=4)
ax.annotate(f"best kink D = {k_grid[k]:.0f}  (s = {s_best:.0f})", xy=(k_grid[k], res[k, 0]),
            xytext=(k_grid[k] - 30, res[k, 0] + 0.35 * res[:, 0].max()), fontsize=9, arrowprops=dict(arrowstyle="-", color=INK, lw=0.8))
ax.axvspan(100, 130, color="#f3f3f3", zorder=0)
ax.annotate("kink beyond every reading: moving it\nchanges nothing, the gradient is 0.\ncurve_fit started here never moves;\ntrying every kink does not care",
            xy=(115, res[np.searchsorted(k_grid, 115), 0]), xytext=(68, 0.55 * res[:, 0].max()), fontsize=9,
            arrowprops=dict(arrowstyle="-", color=INK, lw=0.8))
ax.set(xlabel="candidate kink position D_k", ylabel="sum of squared errors",
       title="Grid search: for each kink, a and b are a plain least-squares fit")
quiet(ax)
save(fig, "05_parametric_hinge.png")

# 6. R² and residuals: what three numbers miss --------------------------------------------
fig, axs = plt.subplots(2, 2, figsize=(13, 8), sharex=True, gridspec_kw=dict(height_ratios=[2, 1]))
cases = [("Data that really is a hinge", Dh, rh),
         ("Data that bends smoothly (like toy_g)", Dg, rg)]
for j, (title, D_, r_) in enumerate(cases):
    rr = fit_hinge(D_, r_, k_grid); kk = int(np.argmin(rr[:, 0]))
    a_, b_, s_ = rr[kk, 1], rr[kk, 2], rr[kk, 3]
    pred = np.minimum(a_ * D_ + b_, s_)
    r2v = 1 - np.sum((r_ - pred) ** 2) / np.sum((r_ - r_.mean()) ** 2)
    axs[0, j].scatter(D_, r_, s=16, color=BLUE, alpha=0.6, zorder=3)
    axs[0, j].plot(xx, np.minimum(a_ * xx + b_, s_), color=INK, lw=2, zorder=4)
    axs[0, j].set_title(f"{title}\nhinge fit: R² = {r2v:.3f}", loc="left", fontsize=11)
    axs[0, j].set(ylabel="r (px)", ylim=(0, 200))
    resid = r_ - pred
    axs[1, j].axhline(0, color=REF, lw=1)
    axs[1, j].scatter(D_, resid, s=14, color=ORANGE, zorder=3)
    ub = sorted(set(D_)); axs[1, j].plot(ub, [resid[D_ == u].mean() for u in ub], color=INK, lw=1.5)
    axs[1, j].set(xlabel="requested D", ylabel="residual r − fit (px)", ylim=(-25, 25))
    for ax in axs[:, j]:
        quiet(ax)
axs[1, 1].annotate("a pattern in the residuals (not random scatter)\nmeans the model shape is wrong there,\neven if R² is high",
                   xy=(65, 6), xytext=(5, 12), fontsize=9, arrowprops=dict(arrowstyle="-", color=INK, lw=0.8))
save(fig, "06_r2_residuals.png")

# 7. the dead zone: options a, b, c --------------------------------------------------------
Dz = np.repeat([0, 2, 4, 6, 8, 12, 16, 20], 8).astype(float)
p_blur = np.clip((Dz - 1) / 8, 0, 1) ** 1.2
blurred = rng.random(len(Dz)) < p_blur
rz = np.where(blurred, 1.8 * Dz * rng.normal(1, 0.06, len(Dz)), 2 + rng.normal(0, 0.3, len(Dz)))
rz = np.where(Dz == 0, 2 + rng.normal(0, 0.3, len(Dz)), rz); blurred &= Dz > 0
xx = np.linspace(0, 21, 300)
fig, axs = plt.subplots(1, 3, figsize=(17, 5))
cb = [GREEN if b else ORANGE for b in blurred]
for ax in axs:
    ax.scatter(Dz, rz, s=20, c=cb, zorder=3, alpha=0.8)
    ax.plot(xx, 1.8 * xx, ":", color=REF, lw=1)
    ax.set(xlabel="requested D", xlim=(-0.5, 21), ylim=(0, 42)); quiet(ax)
axs[0].set_ylabel("measured r (px)")
ma = Dz >= 8
iso_a = IsotonicRegression(out_of_bounds="clip").fit(Dz[ma], rz[ma]); xa = np.linspace(8, 21, 100)
axs[0].plot(xa, iso_a.predict(xa), color=INK, lw=2.2); axs[0].axvspan(-0.5, 8, color="#f3f3f3", zorder=0)
axs[0].text(0.3, 38, "no claim here", fontsize=9, color="#666666")
axs[0].set_title("(a) Fit only D ≥ 8\nhonest, but says nothing about small blurs", loc="left", fontsize=11)
iso_b = IsotonicRegression(out_of_bounds="clip").fit(Dz, rz)
axs[1].plot(xx, iso_b.predict(xx), color=INK, lw=2.2)
axs[1].annotate("the fit runs between the two groups:\na value that almost no cell actually gets",
                xy=(4, iso_b.predict([4])[0]), xytext=(5, 30), fontsize=9, arrowprops=dict(arrowstyle="-", color=INK, lw=0.8))
axs[1].set_title("(b) Fit every D\nthe curve is an average over a mixture", loc="left", fontsize=11)
lr = LogisticRegression().fit(Dz[:, None], blurred)
P = lr.predict_proba(xx[:, None])[:, 1]
size = np.polyfit(Dz[blurred], rz[blurred], 1)
ax2 = axs[2].twinx()
ax2.plot(xx, P, color=RED, lw=2, label="P(blurred | D), logistic")
ax2.set(ylim=(0, 1.05), ylabel="P(blurred)"); ax2.spines[["top"]].set_visible(False)
axs[2].plot(xx, np.polyval(size, xx), color=GREEN, lw=2, label="size when blurred")
axs[2].plot(xx, P * np.polyval(size, xx) + (1 - P) * 2, "--", color=INK, lw=1.5, label="expected r = P·size + (1−P)·floor")
h1, l1 = axs[2].get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
axs[2].legend(h1 + h2, l1 + l2, frameon=False, fontsize=8.5, loc="upper left")
axs[2].set_title("(c) Two parts: will it blur? and how much?\ndescribes the mixture instead of averaging it", loc="left", fontsize=11)
fig.text(0.01, 0.01, "green = cell blurred, orange = cell left sharp (toy)", fontsize=9, color="#666666")
save(fig, "07_dead_zone_options.png")

# 8. preview of Phase 3: reading the curve backwards --------------------------------------
fig, ax = plt.subplots(figsize=(9.5, 6))
xs = np.array([0, 8, 12, 16, 20, 30, 40, 50, 65, 80, 100], float)
ys = np.array([2, 14, 22, 28, 28, 52, 68, 92, 112, 126, 150], float)   # a flat step at 16-20 on purpose
ax.plot(xs, ys, color=INK, lw=2.2, marker="o", ms=5, label="g: requested D → rendered r (isotonic, toy)")
r_star = 70
D_hit = np.interp(r_star, ys, xs)
ax.annotate("", xy=(D_hit, r_star), xytext=(0, r_star), arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.6))
ax.annotate("", xy=(D_hit, 0), xytext=(D_hit, r_star), arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.6))
ax.text(1, r_star + 3, f"1. want r* = {r_star} px", color=BLUE, fontsize=10)
ax.text(D_hit + 1.5, 4, f"2. ask for D ≈ {D_hit:.0f}", color=BLUE, fontsize=10)
ax.axhspan(27.5, 28.5, xmin=0, xmax=1, color="#fde2d0", zorder=0)
ax.annotate("flat step: r = 28 is reached by every D\nfrom 16 to 20, so g⁻¹(28) is not one number", xy=(18, 28),
            xytext=(50, 18), fontsize=9, arrowprops=dict(arrowstyle="-", color=INK, lw=0.8))
ax.axhline(150, color=RED, ls=":", lw=1.2)
ax.text(2, 154, "above the top of the curve: no D gives r* > 150 (Phase 3 decides what to do)", color=RED, fontsize=9)
ax.set(xlabel="D", ylabel="r (px)", xlim=(0, 105), ylim=(0, 170), title="Phase 3 preview: Correction A reads g backwards")
ax.legend(frameon=False, fontsize=9, loc="lower right"); quiet(ax)
save(fig, "08_inversion_preview.png")

print("wrote", sorted(p.name for p in F.iterdir()))
