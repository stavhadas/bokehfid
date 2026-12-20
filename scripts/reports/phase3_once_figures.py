"""Figures of reports/experiments/phase3_closed_loop_once.md, from the saved closed-loop runs.

No GPU and no EXR files: reads the runs/phase3/once folders and the scene's PNGs. Run from the repo
root: python scripts/reports/phase3_once_figures.py
Draws the untiled figures too, once that run's folder is there.
"""
import ast
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from bokehfid.io import load_image_float  # noqa: E402

SCENE = ROOT / "data/scenes/calib/texture_00"
CONFIG = "f1.5_N1.8"
OUT = ROOT / "reports/figures/phase3_once"
TILE_STARTS, TILE = (0, 448, 512), 512
CROP = 180


def load(suffix):
    run = ROOT / f"runs/phase3/once/texture_00_{CONFIG}_s0{suffix}"
    if not (run / "run.json").is_file():
        return None
    readings = pd.read_csv(run / "readings.csv")
    readings["box"] = readings.box.apply(ast.literal_eval)
    with np.load(run / "maps.npz") as maps:
        maps = {key: maps[key] for key in maps}
    return {"table": pd.read_csv(run / "table.csv"), "readings": readings, "maps": maps,
            "images": {"GT": load_image_float(SCENE / f"gt_{CONFIG}.png"),
                       "none": load_image_float(run / "out_none.png"),
                       "A": load_image_float(run / "out_A.png")}}


def closeups(run, path, title):
    sharp = load_image_float(SCENE / "aif.png")
    table = run["table"]
    fig, axes = plt.subplots(len(table), 4, figsize=(11, 2.75 * len(table)), layout="constrained")
    for line, row in zip(axes, table.itertuples()):
        boxes = np.array([b for b, p in zip(run["readings"].box, run["readings"].plane)
                          if p == row.plane])
        x = int((boxes[:, 0].min() + boxes[:, 2].max() - CROP) // 2)
        y = int((boxes[:, 1].min() + boxes[:, 3].max() - CROP) // 2)
        cells = [(sharp, "sharp input"), (run["images"]["GT"], f"Blender: {row.r_GT:.1f} px")]
        cells += [(run["images"][m], f"{name}: {getattr(row, f'r_{m}'):.1f} px"
                   f" (D = {getattr(row, f'D_{m}'):.1f})") for m, name in
                  (("none", "no correction"), ("A", "Correction A"))]
        for ax, (image, label) in zip(line, cells):
            ax.imshow(image[y:y + CROP, x:x + CROP])
            ax.set_title(label, fontsize=10)
            ax.set(xticks=[], yticks=[])
        line[0].set_ylabel(f"plane {row.plane}, {row.depth:.2f} m\nr* = {row.r_star:.1f} px",
                           fontsize=10)
    fig.suptitle(title)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def patch_map(run, path, title, tiles):
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.2), layout="constrained")
    shown = axes[0].imshow(run["maps"]["D_A"], cmap="viridis", vmin=0, vmax=21)
    fig.colorbar(shown, ax=axes[0], fraction=0.045)
    axes[0].set_title("what we asked for: D per pixel (Correction A)")
    axes[1].imshow(np.full((1024, 1024), np.nan))
    part = run["readings"][run["readings"].image == "A"]
    wanted = run["table"].set_index("plane").r_star
    cmap = plt.get_cmap("RdYlBu")  # share 0 to 2: red, pale at 1 (as wanted), blue
    for r in part.itertuples():
        x0, y0, x1, y1 = r.box
        share = r.r / wanted[r.plane]
        axes[1].add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, ec="white", lw=0.8,
                                        fc=cmap(min(share / 2, 1.0)) if r.used else "0.85"))
        axes[1].text((x0 + x1) / 2, (y0 + y1) / 2, f"{r.r:.0f}" if r.used else "–",
                     ha="center", va="center", fontsize=8)
    for row in run["table"].itertuples():
        boxes = np.array(list(part[part.plane == row.plane].box))
        axes[1].text(boxes[:, 0].min(), boxes[:, 1].min() - 8,
                     f"plane {row.plane}: want {row.r_star:.0f}", fontsize=9)
    axes[1].set_title("what we got: blur per patch, px\n(pale = as wanted, red = too little, blue = too much)")
    for ax in axes:
        ax.set(xlim=(0, 1024), ylim=(1024, 0), xticks=[], yticks=[], aspect="equal")
        if tiles:
            for start in TILE_STARTS:
                for edge in {start, start + TILE} - {0, 1024}:
                    ax.axvline(edge, color="#d63384", ls="--", lw=1.1)
                    ax.axhline(edge, color="#d63384", ls="--", lw=1.1)
    fig.suptitle(title)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for suffix, label in (("", "tiled"), ("_untiled", "untiled")):
        run = load(suffix)
        if run is None:
            print(f"{label}: no run yet")
            continue
        closeups(run, OUT / f"closeups_{label}.png",
                 f"texture_00, focus 1.5 m, f/1.8, {label}: measured blur per plane")
        extra = "; dashed lines: tile edges" if label == "tiled" else ""
        patch_map(run, OUT / f"patches_{label}.png", f"Correction A, {label}{extra}",
                  tiles=label == "tiled")
        print(f"{label}: figures written to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
