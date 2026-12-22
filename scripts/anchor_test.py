"""Phase 3 Step 7: how big must the anchor be? One D everywhere, a sharp window in every tile.

Needs a GPU (BokehNet, tiled). From the repo root, normally through jobs/phase3_tiled.sh:
    python scripts/anchor_test.py --dry-run
    python scripts/anchor_test.py --size 0 --size 16     # the reference and the smallest window; look
    python scripts/anchor_test.py                        # sizes 0 (no anchor), 16, 32, 64, 128

The map is D = 12 everywhere on the brick card (card_01), where the gap runs showed that a tile with
nothing sharp blurs unreliably. Each size puts a sharp window (D = 0) at the centre of each of the
nine tiles. Size 0 is the same run without windows: the reference, measured the same way (64 px
patches, stride 32, as in Phase 4) so the numbers compare.

The size is chosen by a rule fixed before the run (reports/checkpoints/phase3.md, Step 7), on the
patches that do not touch a window and have confidence >= 0.7: the smallest size where at least 90%
of them are blurred (r > 3.5 px) and their median r is within 15% of the tiled card curve at D = 12.
If no size passes, 128 px is used and the result is reported as it is.

Writes runs/phase3/anchor_test/size_<px>/{output.png, map.npz, patches.csv, run.json} (run.json last:
it marks the run done), then summary.json and sheet.png.
"""
import argparse
import csv
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from bokehfid import correction_data as cd  # noqa: E402
from bokehfid import tiles  # noqa: E402
from bokehfid.io import save_png, save_run_meta  # noqa: E402
from bokehfid.maps import load_scene  # noqa: E402
from bokehfid.response import BLUR_FLOOR_PX, ResponseCurve  # noqa: E402

SCENE = REPO_ROOT / "data" / "scenes" / "calib" / "card_01"
CURVE = REPO_ROOT / "reports" / "response" / "response_texture_c.json"
LEVEL = 12.0
SIZES = (0, 16, 32, 64, 128)
FALLBACK_SIZE = 128
CONF_MIN = 0.7
BLURRED_SHARE_MIN = 0.90
WITHIN = 0.15
SEED = 0
SHAPE = (1024, 1024)


def windows(size: int) -> list[tuple[int, int]]:
    """The sharp windows of one size: at the centre of each tile (a flat map, so r* has no minimum)."""
    return [] if size == 0 else tiles.place_anchors(np.ones(SHAPE), size)


def build_map(size: int) -> tuple[np.ndarray, np.ndarray]:
    """(D, mask of the windows) for one size."""
    return tiles.apply_anchors(np.full(SHAPE, LEVEL, np.float32), windows(size), max(size, 8))


def patch_table(readings: dict, mask: np.ndarray, patch: int, stride: int) -> list[dict]:
    """One row per patch of the measurement grid: where it is, what it read, whether it touches a window."""
    rows = []
    r, conf = readings["r_grid"], readings["conf_grid"]
    for i in range(r.shape[0]):
        for j in range(r.shape[1]):
            y, x = i * stride, j * stride
            rows.append({"y": y, "x": x, "r": float(r[i, j]), "confidence": float(conf[i, j]),
                         "touches": bool(mask[y:y + patch, x:x + patch].any())})
    return rows


def judge(rows: list[dict], expected: float) -> dict:
    """The numbers the rule uses, on patches away from the windows with confidence >= CONF_MIN."""
    use = [row for row in rows if not row["touches"] and row["confidence"] >= CONF_MIN
           and np.isfinite(row["r"])]
    r = np.array([row["r"] for row in use])
    if len(r) == 0:
        return {"n": 0, "blurred_share": None, "median_r": None, "ratio": None, "passes": False}
    share, median = float((r > BLUR_FLOOR_PX).mean()), float(np.median(r))
    return {"n": len(r), "blurred_share": share, "median_r": median, "ratio": median / expected,
            "passes": bool(share >= BLURRED_SHARE_MIN and abs(median / expected - 1) <= WITHIN)}


def choose_size(summary: dict) -> tuple[int, str]:
    """The smallest size that passes the rule (size 0 is the reference), else the largest."""
    passing = sorted(int(size) for size, stats in summary.items() if int(size) > 0
                     and stats["passes"])
    if passing:
        return passing[0], f"{passing[0]} px is the smallest size that passes the rule"
    return FALLBACK_SIZE, "no size passes the rule; the largest is used and the result reported as is"


def make_renderer(steps: int):
    """f(aif, D) -> output. Loads the model; torch is imported only here."""
    from bokehfid.genfocus_wrapper import load_pipeline
    from bokehfid.probe import execute

    pipe = load_pipeline()
    return lambda aif, D: execute(pipe, aif, D, SEED, steps=steps, tiled=True)


def draw_sheet(path: Path, runs: list[dict], expected: float):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    fig, axes = plt.subplots(len(runs), 3, figsize=(13, 4.2 * len(runs)), squeeze=False,
                             layout="constrained")
    for row, run in zip(axes, runs):
        size = run["size"]
        row[0].imshow(run["D"], vmin=0, vmax=20, cmap="viridis")
        row[0].set_title(f"asked: D = {LEVEL:g}" + (f", windows of {size} px" if size else
                                                   ", no windows"))
        row[1].imshow(run["output"])
        row[1].set_title("BokehNet output (tiled)")
        grid = np.full((31, 31), np.nan)
        for patch in run["rows"]:
            if patch["confidence"] >= CONF_MIN:
                grid[patch["y"] // 32, patch["x"] // 32] = patch["r"]
        shown = row[2].imshow(grid, vmin=0, vmax=2 * expected, cmap="magma")
        verdict = run["stats"]
        row[2].set_title("measured r per patch" if not verdict["n"] else
                         f"{verdict['blurred_share']:.0%} blurred, median {verdict['median_r']:.1f}"
                         f" px (curve: {expected:.1f})")
        fig.colorbar(shown, ax=row[2], shrink=0.7, label="r (px)")
        for y, x in windows(size):
            for axis, scale in ((row[0], 1), (row[1], 1), (row[2], 1 / 32)):
                axis.add_patch(Rectangle((x * scale, y * scale), size * scale, size * scale,
                                         fill=False, ec="red", lw=1.2))
        for axis in row:
            axis.set_xticks([])
            axis.set_yticks([])
    fig.savefig(path, dpi=90)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true", help="list the runs, run nothing")
    parser.add_argument("--size", type=int, action="append", choices=SIZES,
                        help="only this size (repeatable); default: all")
    parser.add_argument("--steps", type=int, default=28)
    parser.add_argument("--scene", type=Path, default=SCENE)
    parser.add_argument("--curve", type=Path, default=CURVE)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "runs" / "phase3" / "anchor_test")
    args = parser.parse_args(argv)
    sizes = tuple(args.size or SIZES)

    def done(size):
        return (args.out / f"size_{size}" / "run.json").is_file()

    todo = [size for size in sizes if not done(size)]
    print(f"plan: {len(sizes)} runs, {len(sizes) - len(todo)} done, {len(todo)} to run now",
          flush=True)
    if args.dry_run:
        for size in sizes:
            print(f"  {'done' if done(size) else 'todo'}  size {size}")
        return
    curve = ResponseCurve.from_json(args.curve)
    expected = float(curve.predict(LEVEL))
    scene = load_scene(args.scene, with_depth=False)

    failed = []
    if todo:
        render = make_renderer(args.steps)
        for size in todo:
            try:
                D, mask = build_map(size)
                output, info = render(scene["aif"], D)
                readings, settings = cd.measure_grid(scene["aif_lin"], output)
                rows = patch_table(readings, mask, settings["patch"], settings["stride"])
                stats = judge(rows, expected)
                folder = args.out / f"size_{size}"
                folder.mkdir(parents=True, exist_ok=True)
                save_png(folder / "output.png", output)
                np.savez_compressed(folder / "map.npz", D=D, mask=mask)
                with (folder / "patches.csv").open("w", newline="", encoding="utf-8") as handle:
                    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
                save_run_meta(folder / "run.json", {
                    "size": size, "level": LEVEL, "scene": str(args.scene), "seed": SEED,
                    "steps": args.steps, "tiled": True, "windows": windows(size),
                    "expected_r": expected, "stats": stats, **settings, **info})
                print(f"size {size:3d}: {stats['n']} patches, "
                      + (f"{stats['blurred_share']:.0%} blurred, median r {stats['median_r']:.1f} px "
                         f"(curve {expected:.1f})" if stats["n"] else "none usable")
                      + f"  [{'passes' if stats['passes'] else 'fails'}]", flush=True)
            except Exception:  # one bad run should not stop the others
                traceback.print_exc()
                failed.append(size)

    runs = []
    for size in SIZES:
        if not done(size):
            continue
        folder = args.out / f"size_{size}"
        meta = json.loads((folder / "run.json").read_text(encoding="utf-8"))
        with (folder / "patches.csv").open(newline="", encoding="utf-8") as handle:
            rows = [{k: (v == "True" if k == "touches" else int(v) if k in ("y", "x") else float(v))
                     for k, v in row.items()} for row in csv.DictReader(handle)]
        runs.append({"size": size, "stats": meta["stats"], "rows": rows,
                     "D": np.load(folder / "map.npz")["D"],
                     "output": np.asarray(Image.open(folder / "output.png"))})
    if runs:
        summary = {str(run["size"]): run["stats"] for run in runs}
        size, why = choose_size(summary)
        (args.out / "summary.json").write_text(json.dumps(
            {"expected_r": expected, "stats": summary, "chosen": size if len(runs) > 1 else None,
             "why": why}, indent=2), encoding="utf-8")
        draw_sheet(args.out / "sheet.png", runs, expected)
        print(f"\n{why}" if len(runs) > 1 else "\n(one size so far: nothing to choose yet)")
        print(f"wrote {args.out / 'sheet.png'}")
    if failed:
        sys.exit(f"FAILED sizes: {failed}")


if __name__ == "__main__":
    t0 = time.perf_counter()
    main()
    print(f"{(time.perf_counter() - t0) / 60:.0f} min")
