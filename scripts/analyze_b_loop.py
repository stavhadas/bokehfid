"""Phase 4 Step 7: score the validation closed loop with Correction B, against the refitted A. No GPU.

Run from the repo root, after copying runs/phase4/val_loop/ from the cluster:
    python scripts/analyze_b_loop.py
Reads the uncorrected runs from data/collect_wide, A (card curve and refitted) from
runs/phase3/val_loop and B from runs/phase4/val_loop. A patch counts only if it is valid in all four
outputs; the depth rules use the wanted map, the same for every method. Error = r - r* with
r* = 2 |D wanted|. Each run is reduced to its median per band of r*, then the runs are summarized
(refit.band_table). A's numbers are computed again on the same patches as B's.

The rule, fixed 2026-12-22 before any result: B succeeds if, against the refitted A, its typical
error is smaller at 13-30 and at 30-56 px, its |bias| in those two bands is no worse than A's by
more than 0.3 px, and its typical error at 2-13 px is no more than 0.3 px worse. Patches above
56 px are shown, not judged. Also printed, but not part of the rule: in how many runs B beats A per
band, and how far B moved the map away from A inside and outside the valid patches (B was only
trained on the valid patches, so the loop cannot judge the rest of the map).
Writes reports/figures/phase4_closed_loop.png.

--b-method B_fwd scores B's second form (the forward model) instead, from runs/phase4/val_loop_fwd,
with the same patches rule and the same success rule (fixed for it 2026-12-22, before any result).
Its figure is reports/figures/phase4_closed_loop_fwd.png. In the tables it is still called "B".

--tiled scores the tiled forward model (B_fwd) the same way, on the tiled validation runs: the collected
tiled runs (data/collect_tiled) are "none", the tile-aware A (A_tile, runs/phase4/val_loop_tiled) takes the
place of the refitted A, and B comes from runs/phase4/val_loop_tiled_fwd. Three methods, so a patch counts if
it is valid in all three outputs. The rule is the same, against the tile-aware A (proposed 2026-12-22,
before any tiled result; the tiled A passed none of its own rule, so the bar here is the tile-aware A, not
"no correction"). Figure: reports/figures/phase4_closed_loop_tiled.png.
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

METHODS = ("none", "A_card", "A_train", "B")
TILED_METHODS = ("none", "A_train", "B")  # A_train is the tile-aware A (files ..._A_tile)
TITLES = {"none": "no correction", "A_card": "card-curve A", "A_train": "scene-curve A",
          "B": "Correction B"}
B_TITLES = {"B": "Correction B", "B_fwd": "Correction B (forward model)"}
DEFAULTS = {"B": ("runs/phase4/val_loop", "reports/figures/phase4_closed_loop.png"),
            "B_fwd": ("runs/phase4/val_loop_fwd", "reports/figures/phase4_closed_loop_fwd.png"),
            "tiled": ("runs/phase4/val_loop_tiled_fwd", "reports/figures/phase4_closed_loop_tiled.png")}
JUDGED, WORSE_OK, BIAS_OK, LOW_BAND = ("13-30", "30-56"), 0.3, 0.3, "2-13"
BLUE, INK = "#2a78d6", "#333333"


def run_patches(collected: Path, loop_a: Path, loop_b: Path, source: str, b_method: str = "B",
                tiled: bool = False):
    """(one row per patch valid in all outputs of a run, how far B moved the map), or None.

    None if an output is missing. The second value is (sum, count) of |D_B - D_A| at 256 px inside
    the middles of the valid patches, and (sum, count, count of |.| > 1) everywhere else.
    """
    methods = TILED_METHODS if tiled else METHODS
    folders = {"A_card": loop_a, "A_train": loop_a, "B": loop_b}
    files = {"A_card": "A_card", "A_train": "A_tile" if tiled else "A_train", "B": b_method}
    folders = {m: folders[m] for m in methods if m != "none"}  # B's runs end in its method
    if not all((folders[m] / f"{source}_{files[m]}.json").is_file() for m in folders):
        return None
    samples = {"none": cd.load_sample(collected, source)}
    samples.update({m: cd.load_sample(folders[m], f"{source}_{files[m]}") for m in folders})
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
    frame = pd.DataFrame({"run": source, "camera": meta["camera"], "r_star": r_star,
                          **{f"r_{m}": samples[m]["r_grid"][valid] for m in methods},
                          **{m: samples[m]["r_grid"][valid] - r_star for m in methods}})
    b = samples["B"]
    moved = np.abs(b["D_256"] - b["D_A_256"])
    inside = cd.patch_mask(valid, meta["image_px"], meta["patch"], meta["stride"])
    leak = ((moved[inside].sum(), inside.sum()),
            (moved[~inside].sum(), (~inside).sum(), (moved[~inside] > 1).sum()))
    return frame, leak


def per_run_wins(df: pd.DataFrame) -> dict:
    """band -> (runs where B's median |error| is below A_train's, runs counted)."""
    wins = {}
    for low, high in refit.BANDS:
        band = df[(df.r_star >= low) & (df.r_star < high)]
        sizes = band.groupby("run").size()
        band = band[band.run.isin(sizes.index[sizes.to_numpy() >= refit.MIN_PATCHES])]
        medians = band.assign(a=band.A_train.abs(), b=band.B.abs()).groupby("run")[["a", "b"]].median()
        name = f"{low:g}-{high:g}" if np.isfinite(high) else f"{low:g}+"
        wins[name] = (int((medians.b < medians.a).sum()), len(medians))
    return wins


def verdict(table: pd.DataFrame) -> tuple[bool, list[str]]:
    def get(band, method, column):
        return float(table[(table.band == band) & (table.method == method)][column].iloc[0])

    lines, ok = [], True
    for band in JUDGED:
        new, old = get(band, "B", "typical"), get(band, "A_train", "typical")
        bias_new, bias_old = get(band, "B", "bias"), get(band, "A_train", "bias")
        better = new < old
        steady = abs(bias_new) <= abs(bias_old) + BIAS_OK
        ok &= better and steady
        lines.append(f"{band} px: error {old:.2f} -> {new:.2f} ({'smaller' if better else 'NOT smaller'}); "
                     f"bias {bias_old:+.2f} -> {bias_new:+.2f} "
                     f"({'not worse by more than ' if steady else 'WORSE by more than '}{BIAS_OK} px)")
    new, old = get(LOW_BAND, "B", "typical"), get(LOW_BAND, "A_train", "typical")
    fine = new <= old + WORSE_OK
    ok &= fine
    lines.append(f"{LOW_BAND} px: error {old:.2f} -> {new:.2f} ({'within' if fine else 'MORE than'} "
                 f"{WORSE_OK} px worse allowed)")
    return ok, lines


def figure(df: pd.DataFrame, path: Path, b_title: str = TITLES["B"], methods=METHODS,
           mode: str = "untiled", a_title: str = TITLES["A_train"]):
    fig, axes = plt.subplots(1, len(methods), figsize=(4 * len(methods), 4.4), sharex=True,
                             sharey=True, layout="constrained")
    top = float(np.ceil(df.r_star.max() / 10) * 10)
    for axis, method in zip(axes, methods):
        points = df.groupby(["run", np.floor(df.r_star / 4)])[["r_star", f"r_{method}"]].median()
        axis.scatter(points.r_star, points[f"r_{method}"], s=12, color=BLUE, alpha=0.45, lw=0)
        axis.plot([0, top], [0, top], ":", color=INK, lw=1.5)
        axis.set(title=b_title if method == "B" else a_title if method == "A_train" else TITLES[method],
                 xlim=(0, top), ylim=(0, top * 1.4),
                 xlabel="wanted blur r* (px)")
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(color="#e6e6e3", lw=0.7)
        axis.set_axisbelow(True)
    axes[0].set_ylabel("measured blur r (px)")
    fig.suptitle(f"Validation scenes, {mode}: one dot = one run, 4 px band of r*; dotted = perfect")
    fig.savefig(path, dpi=140)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--collected", type=Path, default=ROOT / "data/collect_wide")
    parser.add_argument("--loop-a", type=Path, default=ROOT / "runs/phase3/val_loop")
    parser.add_argument("--collected-tiled", type=Path, default=ROOT / "data/collect_tiled")
    parser.add_argument("--loop-a-tiled", type=Path, default=ROOT / "runs/phase4/val_loop_tiled",
                        help="the tile-aware A's runs, with --tiled")
    parser.add_argument("--b-method", choices=sorted(B_TITLES), default="B",
                        help="B: the first B; B_fwd: its second form (forward model)")
    parser.add_argument("--tiled", action="store_true",
                        help="the tiled forward model against the tile-aware A (implies B_fwd)")
    parser.add_argument("--loop-b", type=Path, help="default: runs/phase4/val_loop, or _fwd")
    parser.add_argument("--figure", type=Path, help="default: by --b-method, in reports/figures")
    args = parser.parse_args(argv)
    tiled = args.tiled
    if tiled:
        args.b_method = "B_fwd"
    default_key = "tiled" if tiled else args.b_method
    args.loop_b = args.loop_b or ROOT / DEFAULTS[default_key][0]
    args.figure = args.figure or ROOT / DEFAULTS[default_key][1]
    methods = TILED_METHODS if tiled else METHODS
    a_name = "the tile-aware A" if tiled else "the refitted A"
    if tiled:
        args.collected = args.collected_tiled
        args.loop_a = args.loop_a_tiled
    print(f"scoring {B_TITLES[args.b_method]}{' (tiled)' if tiled else ''} from {args.loop_b}")

    def wanted(stem):  # validation runs of cameras 0-1; camera 2 is Phase 6 data
        meta = cd.load_sample(args.collected, stem)["meta"]
        return meta["split"] == "val" and meta["camera"] < 2

    sources = sorted(p.stem for p in args.collected.glob("train_*.json") if wanted(p.stem))
    frames, leaks, missing = [], [], []
    for source in sources:
        result = run_patches(args.collected, args.loop_a, args.loop_b, source, args.b_method, tiled)
        if result is None:
            missing.append(source)
        else:
            frames.append(result[0])
            leaks.append(result[1])
    print(f"{len(sources)} validation runs; {len(frames)} with all methods"
          + (f"; missing: {', '.join(missing)}" if missing else ""))
    if not frames:
        sys.exit("nothing to score yet")
    df = pd.concat(frames, ignore_index=True)
    print(f"{len(df)} patches valid in all {len(methods)} outputs")

    table = refit.band_table(df, list(methods))
    print("\n" + table.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    ok, lines = verdict(table)
    print(f"\nsuccess rule for B against {a_name} (fixed 2026-12-22):")
    for line in lines:
        print("  " + line)
    print(f"  => {'SUCCESS' if ok else 'NOT a success'}" + (" (incomplete: runs missing)" if missing else ""))

    print("\nruns where B's median |error| is below A's (not part of the rule):")
    for band, (won, total) in per_run_wins(df).items():
        print(f"  {band} px: {won} of {total}")

    inside = np.array([[leak[0][0], leak[0][1]] for leak in leaks]).sum(axis=0)
    outside = np.array([leak[1] for leak in leaks]).sum(axis=0)
    print(f"\nhow far B moved the map away from A (|D_B - D_A|, at 256 px, whole runs): inside the "
          f"valid patches {inside[0] / inside[1]:.2f}; everywhere else {outside[0] / outside[1]:.2f}, "
          f"and by more than 1 on {outside[2] / outside[1]:.0%} of it. The loop scores only the valid "
          f"patches; look at the output images for the rest.")
    figure(df, args.figure, B_TITLES[args.b_method], methods, "tiled" if tiled else "untiled",
           "tile-aware A" if tiled else TITLES["A_train"])
    print(f"\nwrote {args.figure}")


if __name__ == "__main__":
    main()
