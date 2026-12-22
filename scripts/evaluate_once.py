"""Phase 5 Step 3: one scene, one lens setting, every method of a mode, in one figure. Look before any batch.

Needs a GPU. Run from the repo root, normally through jobs/eval_phase5.sh once:
    UNLOCK_TEST=True python scripts/evaluate_once.py --scene <id> --config f1.5_N1.8 --seed 0 --mode untiled
    python scripts/evaluate_once.py --scene-root data/scenes/calib --scene texture_00 ...   # rehearsal
Runs the methods of the mode that can run (a mode's B is left out until its checkpoint exists), measures
them as evaluate.py does, and saves reports/figures/phase5_once.png:
    rows: the image | an inset on a light | an inset on a light | an inset on texture | |r - r*| per patch
    columns: AIF | Blender GT | one per method, each titled with its blur error and LPIPS
Look at it for a while before reading any number: which output looks most like the GT?
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from bokehfid import evaluation as ev  # noqa: E402
from bokehfid.io import linear_to_srgb, srgb_to_linear  # noqa: E402
from bokehfid.maps import load_scene  # noqa: E402

INSET = 160


def crop(image, cx, cy, size=INSET):
    h, w = image.shape[:2]
    x0, y0 = int(np.clip(cx - size // 2, 0, w - size)), int(np.clip(cy - size // 2, 0, h - size))
    return image[y0:y0 + size, x0:x0 + size]


def error_map(table, wanted=None):
    """|r - r*| of the valid patches on the patch grid (NaN where a patch does not count)."""
    n = int(np.sqrt(len(table["r"])))
    return np.where(table["valid"], np.abs(table["r"] - table["r_star"]), np.nan).reshape(n, n)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scene", required=True, help="scene folder name")
    parser.add_argument("--config", default="f1.5_N1.8", choices=ev.CONFIGS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mode", choices=list(ev.METHODS), required=True)
    parser.add_argument("--steps", type=int, default=28)
    parser.add_argument("--scene-root", type=Path, default=REPO_ROOT / "data" / "scenes" / "test")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "reports" / "figures" / "phase5_once.png")
    args = parser.parse_args(argv)

    unlock = ev.ensure_unlocked(args.scene_root)
    scene = load_scene(args.scene_root / args.scene, unlock_test=unlock)
    config = ev.config_of(scene, args.config)
    r_star = ev.target(scene, config)
    methods = [m for m in ev.METHODS[args.mode]
               if m != "B" or (args.mode == "untiled" and ev.B_CHECKPOINTS["untiled"].is_file())]
    runs = [{"mode": args.mode, "method": m, "tiled": args.mode == "tiled"} for m in methods]
    res = ev.load_resources(runs)

    from evaluate import make_renderer  # scripts/evaluate.py; the model loads here, after the curves

    render = make_renderer(args.steps)
    images, rows, results = {}, {}, {}
    gt_row, gt_result = ev.evaluate_gt(scene, config)
    images["GT"] = np.clip(linear_to_srgb(scene["gt"](config["name"])), 0, 1)
    rows["GT"], results["GT"] = gt_row, gt_result
    for method in methods:
        D, _ = ev.build_map(args.mode, method, r_star, scene["aif"], res)
        out, info = render(scene["aif"], D, args.seed, args.mode == "tiled")
        images[method] = out
        rows[method], results[method] = ev.evaluate_output(out, scene, config)
        print(f"{method:12s} blur error {rows[method]['all_median_abs_px']:.2f} px "
              f"({rows[method]['all_n']} patches), LPIPS {rows[method]['lpips_masked']:.3f}, "
              f"{info['seconds']:.0f} s", flush=True)

    # Insets: up to two lights (the most blurred ones that should blur), and one textured region.
    lights = sorted((s for s in scene["meta"].get("spheres", [])),
                    key=lambda s: -ev.metrics.coc_diameter_px(s["depth_m"], config["focus_m"], config["N"],
                                                              scene["cam"]))[:2]
    table = results["GT"]["patches"]
    valid = np.flatnonzero(table["valid"])
    n = int(np.sqrt(len(table["r"])))
    spot = valid[np.argmin(np.abs(table["r_star"][valid] - 20))] if len(valid) else 0
    texture_xy = ((spot % n) * 32 + 32, (spot // n) * 32 + 32)
    insets = [(f"light {s['id']}", s["center_px"]) for s in lights] + [("texture", texture_xy)]

    panels = {"AIF": scene["aif"], **images}
    fig, axes = plt.subplots(2 + len(insets), len(panels), figsize=(2.9 * len(panels), 2.9 * (2 + len(insets))),
                             squeeze=False)
    for j, (name, image) in enumerate(panels.items()):
        title = name
        if name in rows:
            title += f"\n{rows[name]['all_median_abs_px']:.2f} px"
            if "lpips_masked" in rows[name]:
                title += f", LPIPS {rows[name]['lpips_masked']:.3f}"
        axes[0][j].imshow(image)
        axes[0][j].set_title(title, fontsize=8)
        for i, (label, (cx, cy)) in enumerate(insets, 1):
            axes[i][j].imshow(crop(image, cx, cy))
            if j == 0:
                axes[i][j].set_ylabel(label, fontsize=8)
        last = axes[-1][j]
        if name == "AIF":
            n_grid = int(np.sqrt(len(table["r"])))
            last.imshow(table["r_star"].reshape(n_grid, n_grid), cmap="viridis")
            last.set_title("wanted r* per patch", fontsize=8)
        else:
            shown = last.imshow(error_map(results[name]["patches"]), vmin=0, vmax=10, cmap="magma_r")
            last.set_title("|r - r*| per valid patch (0-10 px)", fontsize=8)
    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f"{args.scene}  {args.config}  seed {args.seed}  {args.mode}", fontsize=10)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=130)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
