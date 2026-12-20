"""Tiled constant maps: how the blur rises when nothing in any tile is sharp (gap runs). No GPU.

Run from the repo root: python scripts/reports/tiled_gap_figure.py
Reads runs/phase3/tiled_gap/*/samples.csv (D = 12-22) and the D = 10 and 30 runs of the Phase 2 sweep.
Prints every level and writes reports/figures/tiled_gap.png.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CARDS = {"card_00": ("bark", "#2a78d6", -0.18), "card_01": ("brick", "#d9622b", 0.18)}
INK = "#333333"
OUT = ROOT / "reports/figures/tiled_gap.png"


def load() -> pd.DataFrame:
    old = pd.read_csv(ROOT / "runs/phase2/samples.csv")
    old = old[(old.map_type == "const") & old.D.isin([10, 30]) & old.scene.isin(list(CARDS))]
    frames = [old]
    for path in sorted((ROOT / "runs/phase3/tiled_gap").glob("*/samples.csv")):
        frames.append(pd.read_csv(path).assign(scene=path.parent.name[:7], tiled=True))
    df = pd.concat(frames, ignore_index=True)
    df["ok"] = df.r.notna() & (df.confidence >= 0.7)
    return df


def main():
    df = load()
    print("readings", len(df), "dropped by the confidence rule", (~df.ok).sum())
    df = df[df.ok]
    table = df.groupby(["tiled", "scene", "D"]).r.agg(["size", "min", "median", "max"])
    table["share"] = table["median"] / (2 * table.index.get_level_values("D"))
    table["spread"] = (table["max"] - table["min"]) / table["median"]
    print(table.round(2).to_string())
    tiled = df[df.tiled]
    print("\nmedian r per region (rows: top to bottom), tiled, share of the run's median")
    rel = tiled.assign(rel=tiled.r / tiled.groupby(["scene", "D"]).r.transform("median"))
    print(rel[rel.D.between(12, 22)].pivot_table(index="y", columns="x", values="rel").round(2))

    figure, axis = plt.subplots(figsize=(7.4, 5.2), layout="constrained")
    axis.plot([8, 32], [16, 64], ":", color=INK, lw=1.5, label="perfect: r = 2D")
    for card, (name, color, shift) in CARDS.items():
        rows = tiled[tiled.scene == card]
        axis.scatter(rows.D + shift, rows.r, s=24, color=color, alpha=0.5, lw=0)
        middle = rows.groupby("D").r.median()
        axis.plot(middle.index, middle, color=color, lw=2, label=f"{name}, tiled (line: median)")
    axis.set(xlim=(8, 32), ylim=(0, 66), xlabel="D, the same everywhere (Genfocus units)",
             ylabel="measured blur (px)", xticks=[10, 12, 15, 18, 22, 30],
             title="Tiled, nothing sharp in any tile: unreliable below about 20 px")
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(color="#e6e6e3", lw=0.7)
    axis.set_axisbelow(True)
    axis.legend(frameon=False, loc="upper left")
    figure.savefig(OUT, dpi=140)


if __name__ == "__main__":
    main()
