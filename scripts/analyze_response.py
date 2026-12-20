"""Phase 2 Step 5: fit the texture response curve r = g(D) from the probe sweep.

Run from the repository root:
    python scripts/analyze_response.py [--conf-min 0.7] [--energy-min 0]

Reads runs/phase2/samples.csv and
- prints the tiling check (untiled against tiled, same scene, map and level);
- fits kind="texture" (all 4 cards, grid and constant maps pooled, tiled runs only, without the
  tiling check's constant D = 10 and 30 runs) for the
  dead-zone options a/b/c, with the chosen thresholds, and saves
  runs/phase2/response_texture_{a,b,c}.json (copies in reports/response/);
- compares threshold pairs: reports/response/threshold_comparison.csv;
- draws reports/figures/phase2_response.png.

--untiled fits the untiled sweep of Phase 3 instead: reads runs/phase3/samples_untiled.csv and writes
only to runs/phase3/response/, as response_texture_untiled_{a,b,c}.json (no tiling check).
"""
import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bokehfid.response import (  # noqa: E402
    BLUR_FLOOR_PX, DEAD_ZONE_D, OPTIONS, average_seeds, filter_readings, fit_response,
)

KIND = "texture"
CONF_GRID = (0.0, 0.5, 0.7, 0.8)
ENERGY_GRID = (0.0, 0.0003, 0.0005)
# Constant maps at these levels exist only for the tiling check, which is not used in the fit
# (Phase 2 Step 4 table). Its tiled D = 65 runs are the constant-map runs, so they stay.
TILING_ONLY_LEVELS = (10, 30)
D_PROBE = (4, 10, 30, 65)
COL = {"a": "#257de0", "b": "#f47230", "c": "#00b894"}
LABEL = {"a": f"a: D ≥ {DEAD_ZONE_D:g} only", "b": "b: all D as they are", "c": "c: blurred cells only (+ P(blurred))"}
REF, GRID, INK = "#8a8a8a", "#e4e4e4", "#333333"


def tiling_check(df):
    ok = df[df.status == "ok"]
    m = ok.groupby(["scene", "map_type", "level", "tiled"]).r.mean().unstack("tiled")
    m = m.dropna(subset=[False]) if False in m.columns else m.iloc[0:0]
    if m.empty:
        print("tiling check: no untiled runs"); return
    m = m.rename(columns={True: "r_tiled", False: "r_untiled"})
    m["untiled/tiled"] = m.r_untiled / m.r_tiled
    print("\nTiling check (mean r over seeds and boxes, px)")
    print(m.round(2).to_string())


def fit_all(cells, conf_min, energy_min, tiled=True):
    D, r, w = cells.D.to_numpy(), cells.r_mean.to_numpy(), cells.n_seeds.to_numpy()
    out = {}
    for opt in OPTIONS:
        c = fit_response(D, r, w, kind=KIND, option=opt)
        c.meta.update(conf_min=conf_min, energy_min=energy_min, tiled=tiled,
                      dead_zone_D=DEAD_ZONE_D, blur_floor_px=BLUR_FLOOR_PX)
        out[opt] = c
    return out


def table_row(c, cells, conf_min, energy_min):
    row = dict(kind=c.kind, option=c.option, conf_min=conf_min, energy_min=energy_min,
               n_cells=c.meta["n_cells"], a=c.a, b=c.b, s=c.s, R2=c.r2,
               seed_std_median=float(np.nanmedian(cells.r_std)))
    for d in D_PROBE:
        # option a says nothing below DEAD_ZONE_D
        row[f"r_iso@{d}"] = float("nan") if (c.option == "a" and d < DEAD_ZONE_D) else float(c.predict(d))
    return row


def quiet(ax):
    ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True); ax.spines[["top", "right"]].set_visible(False)


def figure(cells, curves, path, conf_min, energy_min, tiled=True):
    fig, (ax, axp, axs) = plt.subplots(3, 1, figsize=(9, 10.5), sharex=True,
                                       gridspec_kw={"height_ratios": [3.2, 1, 1.3]})
    xmax = 102
    for slope, st, lab in ((1, "--", "r = D"), (2, ":", "r = 2D")):
        ax.plot([0, xmax], [0, slope * xmax], st, color=REF, lw=1.2)
        at = 95 if slope == 1 else 88
        ax.annotate(lab, (at, slope * at), textcoords="offset points", xytext=(-6, 4), ha="right",
                    color="#666666", fontsize=9)
    for mt, face, lab in (("grid", "white", "grid-map cell (seed mean ± sd)"),
                          ("const", "#555555", "constant-map box (one seed per map, no sd)")):
        sub = cells[cells.map_type == mt]
        if sub.empty:
            continue
        ax.errorbar(sub.D, sub.r_mean, yerr=sub.r_std.fillna(0), fmt="o", ms=5, mfc=face, mec="#555555",
                    ecolor="#b0b0b0", elinewidth=1, capsize=0, lw=0, label=lab, zorder=3)
    Dx = np.linspace(0, 100, 401)
    style = {"c": dict(lw=3.2, ls="-"), "b": dict(lw=2, ls="-"), "a": dict(lw=1.6, ls=(0, (4, 2)))}
    for opt in ("c", "b", "a"):   # a is drawn last and dashed: above D = 8 it lies on c
        c = curves[opt]
        xs = Dx[Dx >= (DEAD_ZONE_D if opt == "a" else 0)]
        ax.plot(xs, c.predict(xs), color=COL[opt], label=f"isotonic fit, {LABEL[opt]}", zorder=4, **style[opt])
    ax.set_ylabel("measured blur r (px)")
    ax.set_ylim(0, 230 if tiled else max(230, cells.r_mean.max() * 1.08))
    ax.set_title(f"Texture response curve (4 cards, {'tiled' if tiled else 'UNTILED'}; confidence ≥ {conf_min:g}, "
                 f"texture energy ≥ {energy_min:g})", fontsize=11, color=INK, loc="left")
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    quiet(ax)

    c = curves["c"]
    blurred = (cells.r_mean > BLUR_FLOOR_PX).groupby(cells.D).mean()
    axp.plot(blurred.index, blurred.values, "o", ms=6, mfc="white", mec="#555555",
             label=f"share of cells with r > {BLUR_FLOOR_PX:g} px")
    axp.plot(Dx, c.p_blurred(Dx), color=COL["c"], lw=2, label="option c: logistic P(blurred | D)")
    axp.set_ylabel("P(blurred)"); axp.set_ylim(-0.05, 1.08)
    axp.legend(loc="lower right", frameon=False, fontsize=9)
    quiet(axp)

    sub = cells[cells.map_type == "grid"]
    axs.plot(sub.D, sub.r_std, "o", ms=5, mfc="white", mec="#555555", lw=0,
             label="grid-map cell, 3 seeds (constant maps ran one seed)")
    med = sub.groupby("D").r_std.median()
    axs.plot(med.index, med.values, color=INK, lw=1.5, label="median per D")
    axs.set_ylabel("seed std of r (px)"); axs.set_xlabel("requested D (Genfocus units)")
    axs.set_ylim(0, np.nanmax(sub.r_std) * 1.45); axs.set_xlim(-2, xmax); axs.legend(loc="upper left", frameon=False, fontsize=9)
    quiet(axs)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150); plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", type=Path, help="default: the sweep's samples")
    p.add_argument("--out", type=Path, )
    p.add_argument("--reports", type=Path, )
    p.add_argument("--figure", type=Path, )
    p.add_argument("--conf-min", type=float, default=0.7)
    p.add_argument("--energy-min", type=float, default=0.0)
    p.add_argument("--untiled", action="store_true", help="fit the untiled sweep (Phase 3)")
    args = p.parse_args()
    out3 = Path("runs/phase3/response")
    defaults = (dict(csv=Path("runs/phase3/samples_untiled.csv"), out=out3, reports=out3,
                     figure=out3 / "phase3_response_untiled.png") if args.untiled else
                dict(csv=Path("runs/phase2/samples.csv"), out=Path("runs/phase2"),
                     reports=Path("reports/response"),
                     figure=Path("reports/figures/phase2_response.png")))
    for key, value in defaults.items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    tiled, tag = not args.untiled, "_untiled" if args.untiled else ""

    df = pd.read_csv(args.csv)
    df = df[df.kind == "card"]
    if tiled:
        tiling_check(df)
    df = df[~((df.map_type == "const") & df.level.isin(TILING_ONLY_LEVELS))]

    rows = []
    for cm in CONF_GRID:
        for em in ENERGY_GRID:
            cells = average_seeds(filter_readings(df, cm, em, tiled))
            for c in fit_all(cells, cm, em, tiled).values():
                rows.append(table_row(c, cells, cm, em))
    comp = pd.DataFrame(rows)
    args.reports.mkdir(parents=True, exist_ok=True)
    comp.to_csv(args.reports / f"threshold_comparison{tag}.csv", index=False, float_format="%.4g")
    pd.set_option("display.width", 200)
    print("\nThreshold comparison (one row per threshold pair and dead-zone option)")
    print(comp.round(3).assign(energy_min=comp.energy_min).to_string(index=False))

    cells = average_seeds(filter_readings(df, args.conf_min, args.energy_min, tiled))
    curves = fit_all(cells, args.conf_min, args.energy_min, tiled)
    for opt, c in curves.items():
        f = args.out / f"response_{KIND}{tag}_{opt}.json"
        c.to_json(f)
        if args.reports.resolve() != args.out.resolve():
            shutil.copy(f, args.reports / f.name)
    main_rows = pd.DataFrame([table_row(c, cells, args.conf_min, args.energy_min) for c in curves.values()])
    print(f"\nChosen thresholds: confidence >= {args.conf_min:g}, texture energy >= {args.energy_min:g}; "
          f"{len(cells)} cells (seed means)")
    print(main_rows[["kind", "option", "a", "b", "s", "R2", "seed_std_median"]].round(3).to_string(index=False))

    figure(cells, curves, args.figure, args.conf_min, args.energy_min, tiled)
    print(f"\nwrote {args.out}/response_{KIND}{tag}_{{a,b,c}}.json, {args.reports}/, {args.figure}")


if __name__ == "__main__":
    main()
