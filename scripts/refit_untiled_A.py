"""Phase 3 Step 6: fit the untiled Correction A curve on the training scenes. No GPU.

Run from the repo root:
    python scripts/refit_untiled_A.py --weights patch
    python scripts/refit_untiled_A.py --weights run --no-val --out <file.json> --figure <file.png>  # trial
Reads the collected runs of data/collect_wide, cameras 0-1 only (Phases 3-5 stay at D <= ~33; camera 2,
collect-c, belongs to Phase 6 and is skipped if it is still there), fits on the train split only,
with the students' choices (src/bokehfid/refit.py), and writes
    reports/response/response_texture_untiled_train_c.json   the curve
    reports/figures/phase3_refit_curve.png                   card curve, new curve, training points
It prints two estimates, per band of wanted blur:
    1. 5-fold by scene on the train split: how well a curve fitted on some scenes predicts others;
    2. the prediction for the validation runs: the error of each curve on the runs the closed loop
       will use (from their uncorrected outputs). Write it in phase3.md before the GPU run.
The valid patches of each run are cached in runs/phase3/refit/patches/ (about 2 min the first time).
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bokehfid import refit  # noqa: E402
from bokehfid.response import ResponseCurve  # noqa: E402

CARD = ROOT / "reports/response/response_texture_untiled_c.json"
BLUE, GREY, INK, ORANGE = "#2a78d6", "#8a8984", "#333333", "#d9730d"


def show(table: pd.DataFrame, title: str):
    print(f"\n{title}")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.2f}"))


def errors(df: pd.DataFrame, columns: dict) -> pd.DataFrame:
    """df with r_star = 2D and one signed error column per curve prediction."""
    out = df.assign(r_star=2 * df.D, none=df.r - 2 * df.D)
    for name, predicted in columns.items():
        out[name] = out.r - predicted
    return out


def figure(train: pd.DataFrame, card: ResponseCurve, curve: ResponseCurve, path: Path):
    fig, axis = plt.subplots(figsize=(7.6, 5.6), layout="constrained")
    blurred = train[train.r > 3.5]
    points = blurred.groupby(["run", np.floor(blurred.D / 2)])[["D", "r"]].median()
    axis.scatter(points.D, points.r, s=10, color=BLUE, alpha=0.3, lw=0,
                 label="training scenes, train split (one run, 2-unit band of D)")
    top = curve.meta["D_top"]
    D = np.linspace(0, max(curve.iso_x[-1], card.iso_x[-1]), 400)
    axis.plot(D, 2 * D, ":", color=INK, lw=1.5, label="perfect (r = 2D)")
    axis.plot(D, refit.predicted_r(card, D), color=GREY, lw=2, label="card curve")
    inside = D <= top
    axis.plot(D[inside], refit.predicted_r(curve, D[inside]), color=ORANGE, lw=2.2,
              label="scene curve, fitted on the training scenes")
    axis.plot(D[~inside], refit.predicted_r(curve, D[~inside]), "--", color=ORANGE, lw=2.2,
              label="scene curve above the data (card shape, scaled)")
    axis.axvline(top, color=INK, lw=0.8, alpha=0.5)
    axis.annotate(f"end of the data, D = {top:g}", (top, 0.04), xycoords=("data", "axes fraction"),
                  xytext=(4, 0), textcoords="offset points", fontsize=9, color=INK)
    axis.set(xlim=(0, D[-1]), ylim=(0, None), xlabel="requested D (Genfocus units)",
             ylabel="measured blur r (px)", title="Untiled response: cards vs training scenes")
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(color="#e6e6e3", lw=0.7)
    axis.set_axisbelow(True)
    axis.legend(frameon=False, loc="upper left", fontsize=9)
    fig.savefig(path, dpi=140)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--folder", type=Path, default=ROOT / "data/collect_wide")
    parser.add_argument("--cache", type=Path, default=ROOT / "runs/phase3/refit/patches")
    parser.add_argument("--out", type=Path,
                        default=ROOT / "reports/response/response_texture_untiled_train_c.json")
    parser.add_argument("--figure", type=Path, default=ROOT / "reports/figures/phase3_refit_curve.png")
    parser.add_argument("--weights", choices=refit.WEIGHTS, required=True,
                        help="run: each run one vote per bin of D; patch: every patch the same; "
                             "patch_median: every patch the same, through each bin's median (1a, chosen)")
    parser.add_argument("--no-val", action="store_true",
                        help="skip the prediction for the validation runs (while choices are open)")
    args = parser.parse_args(argv)

    card = ResponseCurve.from_json(CARD)
    df = refit.training_patches(args.folder, cache=args.cache)
    large = df[df.camera >= 2]
    if len(large):
        print(f"skipping {large.run.nunique()} camera 2 runs (Phase 6 data; move them to data/collect_large)")
    df = df[df.camera < 2]
    cameras = sorted(df.camera.unique().tolist())
    print(f"{df.run.nunique()} runs, cameras {cameras}: "
          + ", ".join(f"{s} {g.run.nunique()} runs / {len(g)} patches" for s, g in df.groupby("split")))
    train, val = df[df.split == "train"], df[df.split == "val"]

    curve = refit.fit_training_curve(train, card, args.weights, source=f"{args.folder.name} train, cameras "
                                     + ",".join(map(str, cameras)))
    curve.to_json(args.out)
    meta = curve.meta
    print(f"\nwrote {args.out}: {len(curve.iso_x)} knots, data up to D = {meta['D_top']:g}, card "
          f"curve x {meta['card_scale']:.3f} above; slope {curve.a:.2f} px per D")
    for D in (5, 10, 20, 30, 50, 80):
        print(f"  D = {D:>2}: card {refit.predicted_r(card, D):6.1f} px, new "
              f"{refit.predicted_r(curve, D):6.1f} px, perfect {2 * D} px")

    folds = errors(train, {"card": refit.predicted_r(card, train.D),
                           "new": refit.cross_validated(train, card, weights=args.weights)})
    show(refit.band_table(folds, ["none", "card", "new"]),
         "1. 5-fold by scene, train split (error of the curve's prediction, px)")
    if args.no_val:
        figure(train, card, curve, args.figure)
        print(f"\nwrote {args.figure}")
        return
    prediction = errors(val, {"card": refit.predicted_r(card, val.D),
                              "new": refit.predicted_r(curve, val.D)})
    show(refit.band_table(prediction, ["none", "card", "new"]),
         "2. prediction for the validation runs (error of the curve on their uncorrected outputs, px)")

    figure(train, card, curve, args.figure)
    print(f"\nwrote {args.figure}")


if __name__ == "__main__":
    main()
