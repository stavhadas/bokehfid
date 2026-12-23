"""Numbers of the paper's final-test section that reports/phase5_table.md does not hold. No GPU, no scenes opened.

    python scripts/reports/phase5_extra_checks.py      # writes reports/phase5_extra_checks.md
Reads runs/phase5/results.csv and the runs' patches.npz. All three checks were made after the results were
seen: they describe the final test, they are not part of its protocol.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "scripts/reports"), str(ROOT / "src")]

from paper_figures import TEST, lowest_in_tile, test_runs  # noqa: E402
from summarize_phase5 import LABELS, bootstrap_change, per_scene  # noqa: E402

MODES = {"untiled": ("none", "A_card", "A_scene", "B"),
         "tiled": ("none", "A_card", "A_anchor", "A_tileaware", "B")}


def by_scene(runs, mode, method, column):
    return per_scene(runs[(runs["mode"] == mode) & (runs.method == method)], column).mean(axis=1)


def change(values, base):
    low, high = bootstrap_change(values.to_numpy(), base.reindex(values.index).to_numpy(), np.random.default_rng(0))
    return f"{100 * (values.mean() / base.mean() - 1):+.0f}% [{low:+.0f}, {high:+.0f}]"


def split_table(runs):
    lines = ["## Objects against background", "", "Median |r - r*| in px over one kind of patch, averaged as in the "
             "main table; change against no correction, scenes with a smaller error.", "",
             "| mode | method | objects | change | better in | background | change | better in |", "|" + " --- |" * 8]
    for mode, methods in MODES.items():
        for method in methods:
            cells = [mode, LABELS[method]]
            for column in ("objects", "background"):
                values, base = by_scene(runs, mode, method, column), by_scene(runs, mode, "none", column)
                cells += [f"{values.mean():.2f}"] + (["-", "-"] if method == "none" else [
                    change(values, base), f"{(values < base).sum()} of {values.notna().sum()}"])
            lines.append("| " + " | ".join(cells) + " |")
    b = by_scene(runs, "tiled", "B", "all_median_abs_px")
    for other in ("A_tileaware", "A_anchor"):
        base = by_scene(runs, "tiled", other, "all_median_abs_px")
        lines += ["", f"Tiled B against the {LABELS[other]}, all patches: {change(b, base)}, better in "
                      f"{(b < base).sum()} of 8 scenes."]
    return lines


def scene_table(runs):
    lines = ["## Blur error per scene (px)", ""]
    for mode, methods in MODES.items():
        table = pd.DataFrame({LABELS[m]: by_scene(runs, mode, m, "all_median_abs_px") for m in methods})
        lines += [f"| {mode} | " + " | ".join(table.columns) + " |", "|" + " --- |" * (len(methods) + 1)]
        lines += [f"| {name} | " + " | ".join(f"{v:.2f}" for v in row) + " |" for name, row in
                  zip(table.index, table.to_numpy())] + [""]
    return lines


def tile_rule(runs):
    lines = ["## The tile rule on the test scenes", "", "Uncorrected runs, valid patches that want 8 px or more. q = lowest "
             "wanted blur in the patch's tiles / its own (from the 31 x 31 patch grid).", "",
             "| mode | q | patches | median r / r* |", "| --- | --- | --- | --- |"]
    for mode in ("tiled", "untiled"):
        q, ratio = [], []
        for run_id in runs[(runs["mode"] == mode) & (runs.method == "none")].run_id:
            with np.load(TEST / run_id / "patches.npz") as p:
                keep = p["valid"] & (p["r_star"] >= 8)
                q.append((lowest_in_tile(p["r_star"].reshape(31, 31)).ravel() / np.maximum(p["r_star"], 1e-3))[keep])
                ratio.append((p["r"] / np.maximum(p["r_star"], 1e-3))[keep])
        q, ratio = np.concatenate(q), np.concatenate(ratio)
        for name, keep in (("below 0.3 (something sharp)", q < 0.3), ("0.3-0.7", (q >= 0.3) & (q < 0.7)),
                           ("above 0.7 (nothing sharp)", q >= 0.7)):
            lines.append(f"| {mode} | {name} | {keep.sum()} | {np.median(ratio[keep]):.2f} |")
    return lines


def seed_check(runs):
    lines = ["## Does an image's offset come from the seed?", "", "Untiled. The offset of a run is its median r / r* "
             "(valid patches that want 8 px or more, runs with at least 20 of them). Each scene and lens was run with "
             "two seeds.", "", "| method | scene-lens pairs | correlation between seeds | std between pairs | std between seeds |",
             "|" + " --- |" * 5]
    for method in ("none", "A_scene"):
        offsets = {}
        for run in runs[(runs["mode"] == "untiled") & (runs.method == method)].itertuples():
            with np.load(TEST / run.run_id / "patches.npz") as p:
                keep = p["valid"] & (p["r_star"] >= 8)
                if keep.sum() >= 20:
                    offsets[(run.scene, run.config, run.seed)] = np.median(p["r"][keep] / p["r_star"][keep])
        table = pd.Series(offsets).unstack().dropna().to_numpy()
        lines.append(f"| {LABELS[method]} | {len(table)} | {np.corrcoef(table.T)[0, 1]:.2f} | "
                     f"{table.mean(axis=1).std(ddof=1):.3f} | {(np.diff(table, axis=1) / np.sqrt(2)).std(ddof=1):.3f} |")
    return lines


if __name__ == "__main__":
    runs = test_runs()
    parts = [["# Phase 5, extra checks (generated by scripts/reports/phase5_extra_checks.py)", "",
              "Made after the results were seen: descriptions of the final test, not part of its protocol."],
             split_table(runs), scene_table(runs), tile_rule(runs), seed_check(runs)]
    out = ROOT / "reports/phase5_extra_checks.md"
    out.write_text("\n\n".join("\n".join(part).rstrip() for part in parts) + "\n", encoding="utf-8")
    print(out.read_text(encoding="utf-8"))
