"""Phase 3 Step 3: the whole system once: depth -> r* -> correction -> BokehNet -> measure.

Needs a GPU and an EXR-capable OpenCV. From the repo root:
    python scripts/closed_loop_once.py --scene data/scenes/calib/texture_00 --config f1.5_N1.8 \
        --seed 0
Runs BokehNet twice with the same seed: without correction (D = r*/2) and with Correction A. Every
plane's interior is measured on both outputs and on Blender's render.

Writes reports/figures/phase3_once.png and, in runs/phase3/once/<scene>_<config>_s<seed>/:
    out_none.png, out_A.png   BokehNet's outputs
    maps.npz                  r_star, D_none, D_A
    table.csv                 one row per plane (the printed table)
    readings.csv              one row per patch and image
    run.json                  all inputs and the git commit
--untiled denoises the image in one piece instead of 512 px tiles. A diagnostic only: curve c was
measured on tiled runs, so this does not score Correction A. Its folder and figure get "_untiled".
--reuse measures and draws again from the saved outputs and maps, without running the model.
"""
import argparse
import csv
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from bokehfid.closed_loop import (  # noqa: E402
    CONF_MIN, measure_planes, pick_insets, plane_patches, plane_table,
)
from bokehfid.correction import correct_A, correct_none  # noqa: E402
from bokehfid.io import (  # noqa: E402
    linear_to_srgb, load_exr, load_image_float, save_png, save_run_meta, srgb_to_linear,
)
from bokehfid.maps import load_scene, physical_r_star  # noqa: E402
from bokehfid.response import ResponseCurve  # noqa: E402

CURVE = REPO_ROOT / "reports" / "response" / "response_texture_c.json"
METHODS = ("none", "A")
TITLES = {"GT": "Blender (ground truth)", "none": "BokehNet, no correction",
          "A": "BokehNet, Correction A"}
COLORS = ("#f07030", "#2a7de1", "#00b894")
CROP_PX = 180


def render(aif, defocus: dict, seed: int, steps: int, tiled: bool) -> dict:
    """Method -> (BokehNet's output, info). Loads the model once; torch is imported only here."""
    from bokehfid.genfocus_wrapper import load_pipeline, run_bokeh

    pipe = load_pipeline()
    return {name: run_bokeh(pipe, aif, D, seed=seed, steps=steps, tiled=tiled,
                            return_info=True)
            for name, D in defocus.items()}


def fmt(value, digits=1) -> str:
    return "–" if value is None else f"{value:.{digits}f}"


def print_table(rows, n_patches: int):
    print(f"\nBlur diameters in px, median over the patches with confidence >= {CONF_MIN} "
          f"({n_patches} patches per plane; used: GT/none/A)")
    print(f"{'plane':>5} {'depth':>7} {'side':>7} {'r*':>6} {'r_GT':>6} {'r_none':>7} {'r_A':>6}"
          f" | {'D_none':>6} {'D_A':>6} {'used':>9}")
    for row in rows:
        used = "/".join(str(row[f"n_{name}"]) for name in TITLES)
        print(f"{row['plane']:>5} {row['depth']:>6.2f}m {row['side']:>7} {row['r_star']:>6.1f} "
              f"{fmt(row['r_GT']):>6} {fmt(row['r_none']):>7} {fmt(row['r_A']):>6}"
              f" | {row['D_none']:>6.1f} {row['D_A']:>6.1f} {used:>9}")


def write_csv(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def crop_box(bbox, shape):
    """A square of CROP_PX at the middle of a plane, kept inside the image."""
    (x0, y0, x1, y1), (height, width) = bbox, shape
    left = min(max((x0 + x1 - CROP_PX) // 2, 0), width - CROP_PX)
    top = min(max((y0 + y1 - CROP_PX) // 2, 0), height - CROP_PX)
    return left, top, left + CROP_PX, top + CROP_PX


def draw(images_srgb: dict, rows, meta, title: str):
    """Top row: the three images. Below: one row of close-ups per picked plane."""
    insets = pick_insets(rows)
    bboxes = {plane["id"]: plane["bbox_px"] for plane in meta["planes"]}
    figure, axes = plt.subplots(
        1 + len(insets), 3, figsize=(12, 4.3 + 3.5 * len(insets)), squeeze=False,
        gridspec_kw={"height_ratios": [1.2] + [1] * len(insets)}, layout="constrained")
    for column, name in enumerate(TITLES):
        image = images_srgb[name]
        top = axes[0, column]
        top.imshow(image)
        top.set_title(TITLES[name], fontsize=12)
        top.axis("off")
        for line, ((label, row), color) in enumerate(zip(insets, COLORS), start=1):
            x0, y0, x1, y1 = crop_box(bboxes[row["plane"]], image.shape[:2])
            top.add_patch(plt.Rectangle((x0, y0), CROP_PX, CROP_PX, fill=False, ec=color, lw=2.5))
            axis = axes[line, column]
            axis.imshow(image[y0:y1, x0:x1], interpolation="nearest")
            axis.set(xticks=[], yticks=[])
            for spine in axis.spines.values():
                spine.set(color=color, linewidth=3)
            axis.set_title(f"r* {row['r_star']:.1f} / measured {fmt(row[f'r_{name}'])} px",
                           fontsize=11)
            if column == 0:
                axis.set_ylabel(f"{label}\nplane {row['plane']}, {row['depth']:.2f} m",
                                fontsize=11)
    figure.suptitle(title, fontsize=13)
    return figure


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scene", type=Path, required=True, help="a texture calibration scene")
    parser.add_argument("--config", required=True, help="a lens setting, e.g. f1.5_N1.8")
    parser.add_argument("--seed", type=int, default=0, help="BokehNet's noise seed")
    parser.add_argument("--steps", type=int, default=28)
    parser.add_argument("--untiled", action="store_true",
                        help="diagnostic: denoise in one piece, without tiles")
    parser.add_argument("--reuse", action="store_true", help="use the saved outputs, no model")
    parser.add_argument("--out-root", type=Path, default=REPO_ROOT / "runs" / "phase3" / "once")
    parser.add_argument("--figure", type=Path,
                        help="default: reports/figures/phase3_once[_untiled].png")
    args = parser.parse_args(argv)
    suffix = "_untiled" if args.untiled else ""
    if args.figure is None:
        args.figure = REPO_ROOT / "reports" / "figures" / f"phase3_once{suffix}.png"

    # Everything that can fail is loaded and checked before the slow model load.
    scene = load_scene(args.scene)
    meta = scene["meta"]
    if meta["kind"] != "texture":
        parser.error(f"{args.scene} is a {meta['kind']!r} scene, not a texture scene")
    configs = {config["name"]: config for config in meta["configs"]}
    if args.config not in configs:
        parser.error(f"unknown config {args.config!r}; this scene has: {', '.join(configs)}")
    config = configs[args.config]
    gt_lin, sharp_exr = scene["gt"](args.config), load_exr(scene["dir"] / "aif.exr")
    name = f"{scene['dir'].name}_{args.config}_s{args.seed}{suffix}"
    out_dir = args.out_root / name
    patches = plane_patches(meta)

    if args.reuse:
        with np.load(out_dir / "maps.npz") as saved:
            r_star, defocus = saved["r_star"], {m: saved[f"D_{m}"] for m in METHODS}
    else:
        r_star = physical_r_star(scene["depth_planar"], config["focus_m"], config["N"],
                                 scene["cam"])
        defocus = {"none": correct_none(r_star),
                   "A": correct_A(r_star, ResponseCurve.from_json(CURVE))}
    plane_table(meta, config, scene["cam"], r_star, defocus, [])  # do the maps fit the scene?

    if args.reuse:
        outputs = {m: load_image_float(out_dir / f"out_{m}.png") for m in METHODS}
    else:
        out_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_dir / "maps.npz", r_star=r_star,
                            **{f"D_{m}": D for m, D in defocus.items()})
        results = render(scene["aif"], defocus, args.seed, args.steps,
                         tiled=not args.untiled)
        outputs = {m: out for m, (out, _) in results.items()}
        for method, out in outputs.items():
            save_png(out_dir / f"out_{method}.png", out)
        save_run_meta(out_dir / "run.json", {
            "scene": scene["dir"].name, "config": config, "seed": args.seed, "steps": args.steps,
            "tiled": not args.untiled, "methods": METHODS, "curve": CURVE.relative_to(REPO_ROOT),
            "conf_min": CONF_MIN, "info": {m: info for m, (_, info) in results.items()}})

    # Each image is compared with the sharp image it was made from: Blender's render with the
    # sharp EXR (as in Phase 1), BokehNet's outputs with the PNG it was given (as in Phase 2).
    print("measuring ...", flush=True)
    readings = measure_planes(sharp_exr, {"GT": gt_lin}, patches)
    readings += measure_planes(scene["aif_lin"],
                               {m: srgb_to_linear(outputs[m]) for m in METHODS}, patches)
    rows = plane_table(meta, config, scene["cam"], r_star, defocus, readings)
    write_csv(out_dir / "table.csv", rows)
    write_csv(out_dir / "readings.csv", readings)

    images = {"GT": np.clip(linear_to_srgb(np.clip(gt_lin, 0, 1)), 0, 1), **outputs}
    figure = draw(images, rows, meta, f"{scene['dir'].name}: focus {config['focus_m']:g} m, "
                                      f"f/{config['N']:g}, seed {args.seed}"
                                      + (", UNTILED" if args.untiled else ""))
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.figure, dpi=130)
    plt.close(figure)
    print_table(rows, len(patches) // len(meta["planes"]))
    print(f"\nwrote {args.figure} and {out_dir}")
    return rows


if __name__ == "__main__":
    main()
