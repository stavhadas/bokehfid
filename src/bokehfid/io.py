"""Filled in Phase 0. Shared helpers for image input/output (floats in [0, 1]), exact
sRGB <-> linear-light conversion, and the run-metadata JSON written next to every output.
"""

import json
import subprocess
from pathlib import Path

import numpy as np

# PIL is imported inside the two functions that need it: Blender's Python has numpy but not PIL,
# and the Blender scripts use the rest of this module.


def save_png(path, img_float01):
    """Save an HxW or HxWx3 float image in [0, 1] as an 8-bit PNG (values are clipped)."""
    from PIL import Image

    img = np.asarray(img_float01)
    img8 = np.round(np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img8).save(path, format="PNG")


def load_image_float(path):
    """Load an image as float32 HxWx3 RGB in [0, 1]. Values stay sRGB-encoded."""
    from PIL import Image

    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0


def srgb_to_linear(x):
    """IEC 61966-2-1 decoding: sRGB-encoded values in [0, 1] to linear light."""
    x = np.asarray(x)
    # np.maximum keeps the unused power branch defined for negative inputs.
    power = ((np.maximum(x, 0.04045) + 0.055) / 1.055) ** 2.4
    return np.where(x <= 0.04045, x / 12.92, power)


def linear_to_srgb(x):
    """IEC 61966-2-1 encoding: linear-light values in [0, 1] to sRGB."""
    x = np.asarray(x)
    power = 1.055 * np.maximum(x, 0.0031308) ** (1.0 / 2.4) - 0.055
    return np.where(x <= 0.0031308, x * 12.92, power)


def _git_commit():
    """Commit hash of the repo this package lives in, or None if git cannot tell."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def _to_json(value):
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, (np.generic, np.ndarray)):
        return value.tolist()
    raise TypeError(f"Cannot write {type(value).__name__} to run metadata")


def save_run_meta(path, meta):
    """Write the run's inputs as JSON, adding the current git commit as "git_commit"."""
    record = {**meta, "git_commit": _git_commit()}
    text = json.dumps(record, indent=2, default=_to_json)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")
