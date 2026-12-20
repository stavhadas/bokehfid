"""Is untiled BokehNet correct on the training scenes? (Phase 4 data, collect-a and collect-b.) No GPU.

Run from the repo root: python scripts/reports/untiled_training_scenes.py
Needs data/collect/ and runs/phase3/closed_loop.csv. Prints the tables and writes
reports/figures/untiled_training_scenes.png. Only patches that pass the valid-patch rule count. A big
wall gives hundreds of patches, so each run is first reduced to one number per band of wanted blur.
The refitted curve is judged on scenes it was not fitted on (5 folds, split by scene).
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from bokehfid import correction_data as cd  # noqa: E402

BLUE, GREY, INK = "#2a78d6", "#8a8984", "#333333"
BANDS = ((2, 13), (13, 30), (30, 56))
EDGES = np.r_[np.arange(0, 10), np.arange(10, 36, 2)]  # D bins of the refitted curve
MIN_PATCHES = 5
OUT = ROOT / "reports/figures/untiled_training_scenes.png"


def load_patches() -> pd.DataFrame:
    frames = []
    for path in sorted((ROOT / "data/collect").glob("*.json")):
        sample = cd.load_sample(path.parent, path.stem)
        assert not sample["meta"]["tiled"]
        _, valid = cd.sample_masks(sample)
        frames.append(pd.DataFrame({"scene": sample["meta"]["scene"], "run": path.stem,
                                    "D": sample["D_mean_grid"][valid],
                                    "r": sample["r_grid"][valid]}))
    return pd.concat(frames, ignore_index=True)


def refit_prediction(df: pd.DataFrame) -> np.ndarray:
    fold = df.scene.str[-4:].astype(int) % 5
    out = np.zeros(len(df))
    for k in range(5):
        train = df[fold != k]
        groups = train.groupby(pd.cut(train.D, EDGES, right=False), observed=True)
        out[fold == k] = np.interp(df.D[fold == k], groups.D.mean(), groups.r.median())
    return out


def per_run(df, column, how="median"):
    groups = df.groupby("run")[column]
    return groups.agg(how)[groups.size() >= MIN_PATCHES]


def main():
    df = load_patches()
    df["r_star"] = 2 * df.D
    curve = json.loads((ROOT / "reports/response/response_texture_untiled_c.json").read_text())
    df["none"] = df.r - df.r_star
    df["phase3_curve"] = df.r - np.interp(df.D, [0, *curve["iso_x"]],
                                          [curve["r_sharp"], *curve["iso_y"]])
    df["refit_curve"] = df.r - refit_prediction(df)
    df["ratio"] = df.r / df.r_star
    print(f"{df.run.nunique()} runs, {df.scene.nunique()} scenes, {len(df)} valid patches")

    loop = pd.read_csv(ROOT / "runs/phase3/closed_loop.csv")
    print("closed-loop methods:", sorted(loop.method.unique()))
    loop = loop[(loop.method == "none") & (loop.kind == "texture") & (loop.confidence >= 0.7)]
    planes = loop.groupby(["scene", "config", "object"])[["r_star", "r"]].median()

    for low, high in BANDS:
        band = df[(df.r_star >= low) & (df.r_star < high)]
        calib = planes[(planes.r_star >= low) & (planes.r_star < high)]
        ratio = per_run(band, "ratio")
        print(f"\nwanted {low}-{high} px: {len(ratio)} runs, {len(band)} patches")
        print(f"  measured / wanted: run median {ratio.median():.2f}, middle half "
              f"{ratio.quantile(.25):.2f}-{ratio.quantile(.75):.2f}; runs above 1: "
              f"{(ratio > 1).mean():.0%}; calibration planes (n={len(calib)}) "
              f"{(calib.r / calib.r_star).median():.2f}")
        for name in ("none", "phase3_curve", "refit_curve"):
            error = band.assign(e=band[name].abs())
            print(f"  {name:13} typical |error| of a run {per_run(error, 'e').median():.2f} px, "
                  f"mean {per_run(error, 'e', 'mean').mean():.2f}; bias "
                  f"{per_run(band, name).median():+.2f}")

    figure, axis = plt.subplots(figsize=(7.6, 5.6), layout="constrained")
    blurred = df[df.r_star >= 2]
    points = blurred.groupby(["run", pd.cut(blurred.r_star, np.arange(2, 67, 4))], observed=True)
    points = points[["r_star", "r"]].median()[points.size() >= MIN_PATCHES]
    axis.scatter(points.r_star, points.r, s=12, color=BLUE, alpha=0.35, lw=0,
                 label="training scenes (one run, 4 px band)")
    axis.scatter(planes.r_star, planes.r, s=26, facecolor="white", edgecolor=INK, lw=1.2,
                 label="calibration scenes (one plane)")
    axis.plot([0, 66], [0, 66], ":", color=INK, lw=1.5, label="perfect")
    axis.plot([2 * x for x in curve["iso_x"]], curve["iso_y"], color=GREY, lw=2,
              label="untiled curve from flat cards")
    axis.set(xlim=(0, 66), ylim=(0, 115), xlabel="wanted blur (px)", ylabel="measured blur (px)",
             title="Untiled BokehNet blurs too much on the training scenes")
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(color="#e6e6e3", lw=0.7)
    axis.set_axisbelow(True)
    axis.legend(frameon=False, loc="upper left")
    figure.savefig(OUT, dpi=140)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
