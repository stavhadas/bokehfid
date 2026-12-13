"""Phase 0 Step 8: does BokehNet obey defocus maps whose result we can predict?

Needs a GPU. Run from anywhere:
    python scripts/sanity_phase0.py [--image sharp_1024x1024.png]
The default image is the golden test's input.png, so run that test first.
"""

import argparse
import math
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from bokehfid.genfocus_wrapper import GENFOCUS_DIR, PROMPT, load_pipeline, run_bokeh
from bokehfid.io import load_image_float, save_png, save_run_meta

SIZE = 1024
STEPS = 28
DIFF_GAIN = 10.0
# One colour scale for every map (the largest value requested below), so colours compare.
MAP_VMAX = 30.0

# Pass/fail thresholds, chosen before the first run (reasons in reports/checkpoints/phase0.md).
# Differences are on the 0..255 scale.
MIN_ZERO_PSNR_DB = 30.0
MAX_SAME_SEED_DIFF = 2.0
MAX_SEED_MEAN_DIFF = 5.0
MAX_TILING_MEAN_DIFF = 5.0

REPO_ROOT = GENFOCUS_DIR.parents[1]


def constant_map(value):
    return np.full((SIZE, SIZE), value, dtype=np.float32)


def half_map(left, right):
    out = constant_map(left)
    out[:, SIZE // 2 :] = right
    return out


# (name, map description, map, seed, tiled, compare with: (name, title) or None)
TESTS = [
    ("zero", "all 0", constant_map(0), 0, True, ("input", "input")),
    ("const10", "all 10", constant_map(10), 0, True, None),
    ("const30_seed0", "all 30", constant_map(30), 0, True, None),
    ("const30_seed0_repeat", "all 30", constant_map(30), 0, True, ("const30_seed0", "seed 0")),
    ("const30_seed1", "all 30", constant_map(30), 1, True, ("const30_seed0", "seed 0")),
    ("const30_seed2", "all 30", constant_map(30), 2, True, ("const30_seed0", "seed 0")),
    ("half_0_30", "left 0, right 30", half_map(0, 30), 0, True, None),
    ("const30_untiled", "all 30", constant_map(30), 0, False, ("const30_seed0", "tiled")),
]


def abs_diff_255(a, b):
    """Absolute difference of two [0, 1] images, on the 0..255 scale."""
    return np.abs(a.astype(np.float64) - b.astype(np.float64)) * 255.0


def psnr_db(a, b):
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return float("inf") if mse == 0 else 10.0 * math.log10(1.0 / mse)


def compute_numbers(images):
    """The measured quantities, from a dict of name -> float HxWx3 image in [0, 1]."""
    seeds = ["const30_seed0", "const30_seed1", "const30_seed2"]
    return {
        "zero_psnr_db": psnr_db(images["input"], images["zero"]),
        "same_seed_max_diff": float(
            abs_diff_255(images["const30_seed0"], images["const30_seed0_repeat"]).max()
        ),
        "seed_mean_diff": {
            f"{i}-{j}": float(abs_diff_255(images[seeds[i]], images[seeds[j]]).mean())
            for i, j in ((0, 1), (0, 2), (1, 2))
        },
        "tiling_mean_diff": float(
            abs_diff_255(images["const30_seed0"], images["const30_untiled"]).mean()
        ),
    }


def evaluate_sanity(numbers):
    """Pass/fail for the four numeric tests. Constant and half-and-half are judged by eye."""
    return {
        "zero_map": numbers["zero_psnr_db"] >= MIN_ZERO_PSNR_DB,
        "same_seed": numbers["same_seed_max_diff"] <= MAX_SAME_SEED_DIFF,
        # A difference of exactly 0 would mean the seed is ignored.
        "different_seeds": all(
            0.0 < d <= MAX_SEED_MEAN_DIFF for d in numbers["seed_mean_diff"].values()
        ),
        "tiling": numbers["tiling_mean_diff"] <= MAX_TILING_MEAN_DIFF,
    }


def draw_map(ax, defocus_map):
    im = ax.imshow(defocus_map, cmap="viridis", vmin=0, vmax=MAP_VMAX, interpolation="nearest")
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.02, label="defocus map D (Genfocus units)")


def save_map_figure(path, defocus_map, title):
    fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
    draw_map(ax, defocus_map)
    ax.set_title(title)
    ax.axis("off")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_contact_sheet(path, images):
    """One row per test: its map, its output, and the amplified difference where it applies."""
    rows = len(TESTS) + 1
    # 5 inches at 128 dpi keeps each panel near 512 px, so tile seams stay visible.
    fig, axes = plt.subplots(rows, 3, figsize=(16, 5 * rows), layout="constrained")
    for ax in axes.flat:
        ax.axis("off")

    axes[0, 1].imshow(images["input"])
    axes[0, 1].set_title("input (all in focus)")
    for row, (name, description, defocus_map, seed, tiled, compare) in enumerate(TESTS, start=1):
        draw_map(axes[row, 0], defocus_map)
        axes[row, 0].set_title(f"map: {description}")
        axes[row, 1].imshow(images[name])
        axes[row, 1].set_title(f"{name} (seed {seed}, {'tiled' if tiled else 'untiled'})")
        if compare:
            other, label = compare
            diff = np.abs(images[name] - images[other]) * DIFF_GAIN
            axes[row, 2].imshow(np.clip(diff, 0.0, 1.0))
            axes[row, 2].set_title(f"|{name} - {label}| x{DIFF_GAIN:.0f}")

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=128)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    default_image = REPO_ROOT / "runs" / "phase0" / "golden" / "input.png"
    parser.add_argument("--image", default=str(default_image))
    args = parser.parse_args()

    aif = load_image_float(args.image)
    if aif.shape != (SIZE, SIZE, 3):
        sys.exit(f"ERROR: {args.image} is {aif.shape[1]}x{aif.shape[0]}, need {SIZE}x{SIZE}.")

    out_dir = REPO_ROOT / "runs" / "phase0" / "sanity"
    figure_path = REPO_ROOT / "reports" / "figures" / "phase0_sanity.png"
    out_dir.mkdir(parents=True, exist_ok=True)

    pipe = load_pipeline()
    images = {"input": aif}
    runs = {}
    for name, description, defocus_map, seed, tiled, _ in TESTS:
        print(f"--- {name} ---", flush=True)
        out, info = run_bokeh(
            pipe, aif, defocus_map, seed=seed, steps=STEPS, tiled=tiled, return_info=True
        )
        save_png(out_dir / f"{name}.png", out)
        save_map_figure(out_dir / f"{name}_map.png", defocus_map, f"{name}: {description}")
        save_run_meta(
            out_dir / f"{name}.json",
            {
                "image": args.image,
                "map": description,
                "prompt": PROMPT,
                "seed": seed,
                "steps": STEPS,
                "tiled": tiled,
                **info,
            },
        )
        images[name] = out
        runs[name] = info
        print(
            f"{name}: {info['seconds']:.1f} s, "
            f"peak {info['peak_memory_bytes'] / 1024**3:.1f} GiB",
            flush=True,
        )

    numbers = compute_numbers(images)
    passed = evaluate_sanity(numbers)
    # JSON has no infinity: an identical copy is recorded as the string "inf".
    psnr = numbers["zero_psnr_db"]
    save_run_meta(
        out_dir / "numbers.json",
        {
            **numbers,
            "zero_psnr_db": "inf" if math.isinf(psnr) else psnr,
            "thresholds": {
                "min_zero_psnr_db": MIN_ZERO_PSNR_DB,
                "max_same_seed_diff": MAX_SAME_SEED_DIFF,
                "max_seed_mean_diff": MAX_SEED_MEAN_DIFF,
                "max_tiling_mean_diff": MAX_TILING_MEAN_DIFF,
            },
            "passed": passed,
            "runs": runs,
            "image": args.image,
        },
    )
    save_contact_sheet(figure_path, images)

    seeds = ", ".join(f"{k}: {v:.2f}" for k, v in numbers["seed_mean_diff"].items())
    print(f"zero map PSNR:            {numbers['zero_psnr_db']:.2f} dB")
    print(f"same seed, max diff:      {numbers['same_seed_max_diff']:.1f} of 255")
    print(f"between seeds, mean diff: {seeds}")
    print(f"tiled vs untiled, mean:   {numbers['tiling_mean_diff']:.2f} of 255")
    for test, ok in passed.items():
        print(f"{'PASS' if ok else 'FAIL'}  {test}")
    print(f"Outputs: {out_dir}\nContact sheet: {figure_path}")


if __name__ == "__main__":
    main()
