"""Phase 3 Step 6: score the validation closed loop and apply the students' success rule. No GPU.

Run from the repo root, after copying runs/phase3/val_loop/ from the cluster:
    python scripts/analyze_val_loop.py
Reads the uncorrected runs from data/collect_wide and the corrected ones from
runs/phase3/val_loop/. A patch counts only if it is valid in all three outputs; the depth rules use
the wanted map, the same for every method. Error = r - r* with r* = 2 |D wanted|. Each run is
reduced to its median per band of r*, then the runs are summarized (refit.band_table).

The rule, fixed 2026-12-22 before any result: A_train succeeds if, against A_card, its typical
error is smaller at 13-30 and 30-56 px, its bias is closer to zero (in those two bands), and it is
no more than 0.3 px worse at 2-13 px. Patches above 56 px (cameras 0-1 reach about 66 px) are shown, not judged.
Writes reports/figures/phase3_val_loop.png.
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

from bokehfid import correction_data as cd  # noqa: E402
from bokehfid import refit  # noqa: E402

METHODS = ("none", "A_card", "A_train")
TITLES = {"none": "no correction", "A_card": "today's A (cards)", "A_train": "refitted A (scenes)"}
JUDGED, WORSE_OK = ("13-30", "30-56"), ("2-13", 0.3)
BLUE, INK = "#2a78d6", "#333333"


def run_patches(collected: Path, loop: Path, source: str) -> pd.DataFrame | None:
    """One row per patch valid in all three outputs of a run, or None if a method is missing."""
    if not all((loop / f"{source}_{m}.json").is_file() for m in METHODS[1:]):
        return None
    samples = {"none": cd.load_sample(collected, source)}
    samples.update({m: cd.load_sample(loop, f"{source}_{m}") for m in METHODS[1:]})
    base = samples["none"]
    for name, sample in samples.items():
        if not np.allclose(sample["D_mean_grid"], base["D_mean_grid"], atol=1e-3):
            raise ValueError(f"{source} {name}: the wanted map differs from the collected run")
    meta = base["meta"]
    geometry = {"D_mean": base["D_mean_grid"], "D_std": base["D_std_grid"],
                "D_range": cd.disc_range(base["D_signed_256"], base["D_mean_grid"],
                                         full=meta["image_px"], patch=meta["patch"],
                                         stride=meta["stride"])}
    readings = {m: (s["r_grid"], s["conf_grid"], s["tex_grid"]) for m, s in samples.items()}
    valid = refit.valid_for_all(geometry, readings, r_limit=meta["r_limit"])
    r_star = 2 * base["D_mean_grid"][valid]
    return pd.DataFrame({"run": source, "camera": meta["camera"], "r_star": r_star,
                         **{f"r_{m}": samples[m]["r_grid"][valid] for m in METHODS},
                         **{m: samples[m]["r_grid"][valid] - r_star for m in METHODS}})


def verdict(table: pd.DataFrame) -> tuple[bool, list[str]]:
    def get(band, method, column):
        return float(table[(table.band == band) & (table.method == method)][column].iloc[0])

    lines, ok = [], True
    for band in JUDGED:
        new, old = get(band, "A_train", "typical"), get(band, "A_card", "typical")
        bias_new, bias_old = get(band, "A_train", "bias"), get(band, "A_card", "bias")
        better = new < old
        closer = abs(bias_new) < abs(bias_old)
        ok &= better and closer
        lines.append(f"{band} px: error {old:.2f} -> {new:.2f} ({'smaller' if better else 'NOT smaller'}); "
                     f"bias {bias_old:+.2f} -> {bias_new:+.2f} ({'closer to 0' if closer else 'NOT closer'})")
    band, room = WORSE_OK
    new, old = get(band, "A_train", "typical"), get(band, "A_card", "typical")
    fine = new <= old + room
    ok &= fine
    lines.append(f"{band} px: error {old:.2f} -> {new:.2f} ({'within' if fine else 'MORE than'} "
                 f"{room} px worse allowed)")
    return ok, lines


def figure(df: pd.DataFrame, path: Path):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.4), sharex=True, sharey=True, layout="constrained")
    top = float(np.ceil(df.r_star.max() / 10) * 10)
    for axis, method in zip(axes, METHODS):
        points = df.groupby(["run", np.floor(df.r_star / 4)])[["r_star", f"r_{method}"]].median()
        axis.scatter(points.r_star, points[f"r_{method}"], s=12, color=BLUE, alpha=0.45, lw=0)
        axis.plot([0, top], [0, top], ":", color=INK, lw=1.5)
        axis.set(title=TITLES[method], xlim=(0, top), ylim=(0, top * 1.4),
                 xlabel="wanted blur r* (px)")
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(color="#e6e6e3", lw=0.7)
        axis.set_axisbelow(True)
    axes[0].set_ylabel("measured blur r (px)")
    fig.suptitle("Validation scenes, untiled: one dot = one run, 4 px band of r*; dotted = perfect")
    fig.savefig(path, dpi=140)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--collected", type=Path, default=ROOT / "data/collect_wide")
    parser.add_argument("--loop", type=Path, default=ROOT / "runs/phase3/val_loop")
    parser.add_argument("--figure", type=Path, default=ROOT / "reports/figures/phase3_val_loop.png")
    args = parser.parse_args(argv)

    def wanted(stem):  # validation runs of cameras 0-1; camera 2 is Phase 6 data
        meta = cd.load_sample(args.collected, stem)["meta"]
        return meta["split"] == "val" and meta["camera"] < 2

    sources = sorted(p.stem for p in args.collected.glob("train_*.json") if wanted(p.stem))
    frames, missing = [], []
    for source in sources:
        table = run_patches(args.collected, args.loop, source)
        (missing.append(source) if table is None else frames.append(table))
    print(f"{len(sources)} validation runs; {len(frames)} with all methods"
          + (f"; missing: {', '.join(missing)}" if missing else ""))
    if not frames:
        sys.exit("nothing to score yet")
    df = pd.concat(frames, ignore_index=True)
    print(f"{len(df)} patches valid in all three outputs")

    table = refit.band_table(df, list(METHODS))
    print("\n" + table.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    ok, lines = verdict(table)
    print("\nsuccess rule (fixed 2026-12-22):")
    for line in lines:
        print("  " + line)
    print(f"  => {'SUCCESS' if ok else 'NOT a success'}" + (" (incomplete: runs missing)" if missing else ""))
    figure(df, args.figure)
    print(f"\nwrote {args.figure}")


if __name__ == "__main__":
    main()
