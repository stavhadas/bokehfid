"""Filled in Phase 0. Shared helpers for image input/output (floats in [0, 1]), exact
sRGB <-> linear-light conversion, and the run-metadata JSON written next to every output.
"""

import json
import os
import subprocess
from pathlib import Path

import numpy as np

from bokehfid.optics import Camera, planar_depth_from_ray_distance

# PIL and cv2 are imported inside the functions that need them: Blender's Python has numpy but
# neither of those, and the Blender scripts use the rest of this module.

# A Blender depth pass holds about 1e10 where a ray hits nothing.
NO_HIT_DEPTH = 1e9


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


def load_exr(path):
    """An EXR file as float32, linear and unclipped: HxWx3 RGB, or HxW for a single channel."""
    # OpenCV ships with its EXR codec switched off.
    os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
    import cv2

    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise OSError(f"cannot read {path}")
    img = img.astype(np.float32)
    return img if img.ndim == 2 else img[..., 2::-1]  # OpenCV orders colors BGR


def load_depth(scene_dir):
    """Planar depth in metres of a rendered scene, inf where there is no object.

    Every depth read goes through this function. It applies the ray-distance conversion if the
    scene's meta.json says its depth pass needs it.
    """
    scene_dir = Path(scene_dir)
    meta = json.loads((scene_dir / "meta.json").read_text(encoding="utf-8"))
    planar = meta.get("z_pass_is_planar")
    if planar is None:
        raise ValueError(f"{scene_dir}: the depth pass type is not recorded, render the scene again")

    depth = load_exr(scene_dir / "depth.exr")
    if depth.ndim == 3:
        depth = depth[..., 0]
    depth = np.where(depth < NO_HIT_DEPTH, depth, np.inf)
    if not planar:
        camera = meta["camera"]
        depth = planar_depth_from_ray_distance(
            depth, Camera(camera["f_mm"], camera["sensor_mm"], camera["width_px"],
                          camera["height_px"]))
    return depth.astype(np.float32)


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
