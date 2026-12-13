"""Phase 0 golden test: our run_bokeh() against upstream Inference_bokehNet.py.

Both get the same photo, the same synthetic depth, focus point, K and seeds, so the outputs
should be (nearly) identical. Needs a GPU. Run from anywhere:
    python scripts/golden_test_phase0.py
"""

import argparse
import subprocess
import sys

import numpy as np
from PIL import Image

from bokehfid.genfocus_wrapper import (
    GENFOCUS_DIR,
    depth_to_defocus,
    load_pipeline,
    run_bokeh,
)
from bokehfid.io import load_image_float, save_png, save_run_meta

SIZE = 1024
K = 15.0
FOCUS_XY = (512, 512)
# Upstream hard-codes these two.
SEED = 1234
GLOBAL_SEED = 42
PASS_PSNR_DB = 40.0

REPO_ROOT = GENFOCUS_DIR.parents[1]


def square_input(path):
    """Center-crop to a square and resize to SIZE x SIZE, RGB."""
    with Image.open(path) as im:
        im = im.convert("RGB")
        side = min(im.size)
        left = (im.width - side) // 2
        top = (im.height - side) // 2
        im = im.crop((left, top, left + side, top + side))
        return im.resize((SIZE, SIZE), Image.LANCZOS)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--image", default=str(GENFOCUS_DIR / "example" / "cello.jpg"))
    args = parser.parse_args()

    out_dir = REPO_ROOT / "runs" / "phase0" / "golden"
    out_dir.mkdir(parents=True, exist_ok=True)
    input_path = out_dir / "input.png"
    depth_path = out_dir / "depth.npy"
    upstream_path = out_dir / "upstream.png"

    square_input(args.image).save(input_path)
    # A ramp from 1 m (left) to 10 m (right).
    depth = np.tile(np.linspace(1.0, 10.0, SIZE, dtype=np.float32), (SIZE, 1))
    np.save(depth_path, depth)
    upstream_path.unlink(missing_ok=True)

    # Upstream first, in its own process, so only one pipeline is on the GPU at a time.
    subprocess.run(
        [
            sys.executable, "Inference_bokehNet.py",
            "-i", str(input_path),
            "-o", str(upstream_path),
            "-d", str(depth_path),
            "-p", f"{FOCUS_XY[0]},{FOCUS_XY[1]}",
            "-k", str(K),
        ],
        cwd=GENFOCUS_DIR,
        check=True,
    )
    # Upstream returns normally even if the LoRA fails to load, so check for the output.
    if not upstream_path.exists():
        sys.exit("ERROR: upstream wrote no output image, see its log above.")

    pipe = load_pipeline()
    ours, info = run_bokeh(
        pipe,
        load_image_float(input_path),
        depth_to_defocus(depth, K, FOCUS_XY),
        seed=SEED,
        global_seed=GLOBAL_SEED,
        return_info=True,
    )
    save_png(out_dir / "ours.png", ours)

    upstream = load_image_float(upstream_path)
    diff = np.abs(ours.astype(np.float64) - upstream)
    mse = float(np.mean(diff**2))
    psnr = float("inf") if mse == 0 else 10.0 * float(np.log10(1.0 / mse))
    save_png(out_dir / "diff_x10.png", 10.0 * diff)

    passed = psnr >= PASS_PSNR_DB
    save_run_meta(
        out_dir / "numbers.json",
        {
            "image": args.image,
            "K": K,
            "focus_xy": FOCUS_XY,
            "seed": SEED,
            "global_seed": GLOBAL_SEED,
            "steps": 28,
            "tiled": True,
            "max_abs_diff": float(diff.max()),
            "mean_abs_diff": float(diff.mean()),
            # JSON has no infinity: identical images are recorded as the string "inf".
            "psnr_db": "inf" if mse == 0 else psnr,
            "passed": passed,
            **info,
        },
    )

    print(f"max abs diff:  {diff.max():.6f} ({diff.max() * 255:.1f} of 255)")
    print(f"mean abs diff: {diff.mean():.6f}")
    print(f"PSNR:          {psnr:.2f} dB")
    print(f"run_bokeh:     {info['seconds']:.1f} s, "
          f"peak {info['peak_memory_bytes'] / 1024**3:.1f} GiB")
    print(f"{'PASS' if passed else 'FAIL'} (needs {PASS_PSNR_DB:.0f} dB). Outputs: {out_dir}")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
