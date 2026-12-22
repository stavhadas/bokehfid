"""Training data for Correction B: (image, D asked, blur r measured) triples. Phase 4 Step 3.

scripts/collect_train.py makes the data with the functions here, and training reads it through
:class:`CorrectionDataset`. Only the dataset's items need torch.

Blur is measured on a grid of patches, while the network works on 256x256 maps. Two steps connect
them: :func:`to_grid` averages a full-size map over the patches, and :func:`grid_to_map` enlarges a
grid to 256x256. The measured r only needs the second. The desired r_star is a detailed full-size
map, so at test time it goes through both (:func:`to_grid_and_back`), and the network always sees
the same kind of input.

Grid entry [row, col] is the patch whose top-left pixel is (col * stride, row * stride), as in
``measure.measure_effective_blur_grid``.
"""

import json
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from bokehfid.closed_loop import CONF_MIN
from bokehfid.probe import UNTILED_CONST_D_GRID

PATCH, STRIDE, MAP_SIZE = 64, 32, 256
# The largest D of each training map is drawn from a range that depends on the camera's number.
# Cameras 0 and 1 cover the blurs our scenes ask for. Camera 2 covers the rest of what BokehNet
# accepts (students' decision, phase4.md).
MAX_D_RANGE = (10.0, 33.0)
CAMERA_D_RANGES = {0: MAX_D_RANGE, 1: MAX_D_RANGE, 2: (33.0, 100.0)}
# Up to 340 px, because untiled BokehNet draws 2.2-2.9 px per unit of D. A best fit at the last
# value means "this or more".
TRIAL_BLURS = UNTILED_CONST_D_GRID


@dataclass(frozen=True)
class Thresholds:
    """What makes a patch valid (students' decisions, phase4.md)."""

    conf_min: float = CONF_MIN
    texture_min: float = 0.0  # none, as in Phase 2: the confidence rule drops weak texture
    D_std_rel: float = 0.05  # D may vary by this share of its mean inside a patch...
    D_std_min: float = 0.25  # ...or by this much, whichever is larger
    # The disc rule: around the patch, as far as its blur reaches, signed D may range over...
    disc_range_rel: float = 0.10  # ...this share of the patch's D
    disc_range_min: float = 1.0  # ...or this much, whichever is larger
    px_per_D: float = 2.9  # blur width assumed for the reach: the high end of untiled BokehNet


# --- cameras -----------------------------------------------------------------------------------

def stable_seed(*parts) -> int:
    """The same number for the same parts in every process, unlike Python's hash()."""
    return zlib.crc32("_".join(map(str, parts)).encode())


def signed_defocus(depth_m, K: float, disp_focus: float) -> np.ndarray:
    """``K * (1/depth - disp_focus)``, float32: positive in front of the focus, negative behind.

    Its absolute value is ``genfocus_wrapper.depth_to_defocus`` (the map BokehNet gets). Pixels
    without an object (depth inf) have disparity 0.
    """
    return (K * (1.0 / np.asarray(depth_m, dtype=np.float64) - disp_focus)).astype(np.float32)


def random_camera(depth_m, rng: np.random.Generator, max_d_range=MAX_D_RANGE) -> dict:
    """A random focus and blur strength for one scene.

    The focus is drawn uniformly in disparity between the near and far depth (the 1st and 99th
    percentile of the object pixels) and moved to the nearest depth in the picture, so that
    something is always in focus. K then puts the map's largest D uniformly in ``max_d_range``.

    Returns K, disp_focus, focus_m and max_D.
    """
    disparity = 1.0 / np.asarray(depth_m, dtype=np.float64)
    objects = disparity[np.isfinite(depth_m)]
    if objects.size == 0:
        raise ValueError("the scene has no object pixels")
    far, near = np.percentile(objects, (1, 99))
    wanted = rng.uniform(far, near)
    disp_focus = float(objects[np.argmin(np.abs(objects - wanted))])
    max_d = float(rng.uniform(*max_d_range))
    spread = float(np.abs(disparity - disp_focus).max())
    if spread < 1e-6:
        raise ValueError("the scene has a single depth, so no camera gives it blur")
    return {"K": max_d / spread, "disp_focus": disp_focus, "focus_m": 1 / disp_focus,
            "max_D": max_d}


def camera_maps(depth_m, scene: str, camera: int) -> tuple[dict, np.ndarray]:
    """(camera, signed D map) of camera number ``camera`` of a scene, the same in every process.

    The random camera is drawn from its own seed (not BokehNet's noise seed), so the collection and
    the closed loop on the same run build the same map.
    """
    rng = np.random.default_rng(stable_seed(scene, camera, "camera"))
    cam = random_camera(depth_m, rng, CAMERA_D_RANGES[camera])
    return cam, signed_defocus(depth_m, cam["K"], cam["disp_focus"])


def measure_grid(aif_lin, out_srgb) -> tuple[dict, dict]:
    """Blur of every patch of an output: (arrays for the .npz, entries for the .json)."""
    import time

    from bokehfid.io import srgb_to_linear
    from bokehfid.measure import measure_effective_blur_grid

    start = time.perf_counter()
    readings = measure_effective_blur_grid(aif_lin, srgb_to_linear(out_srgb), PATCH, STRIDE,
                                           TRIAL_BLURS)
    return ({"r_grid": readings["d_eff"], "conf_grid": readings["confidence"],
             "tex_grid": readings["texture_energy"]},
            {"patch": PATCH, "stride": STRIDE, "r_limit": float(TRIAL_BLURS[-1]),
             "measure_seconds": time.perf_counter() - start})


# --- grids and maps ----------------------------------------------------------------------------

def to_grid(full, patch: int = PATCH, stride: int = STRIDE) -> np.ndarray:
    """Mean of a full-size HxW map inside every patch."""
    sums = np.pad(np.asarray(full, dtype=np.float64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    height, width = np.shape(full)
    y = np.arange(0, height - patch + 1, stride)[:, None]
    x = np.arange(0, width - patch + 1, stride)[None, :]
    total = sums[y + patch, x + patch] - sums[y, x + patch] - sums[y + patch, x] + sums[y, x]
    return total / patch**2


def grid_std(full, patch: int = PATCH, stride: int = STRIDE) -> np.ndarray:
    """Standard deviation of a full-size map inside every patch."""
    full = np.asarray(full, dtype=np.float64)
    full = full - full.mean()  # smaller numbers, smaller rounding errors
    variance = to_grid(full**2, patch, stride) - to_grid(full, patch, stride) ** 2
    return np.sqrt(np.maximum(variance, 0))


def _centers(n: int, full: int, patch: int, stride: int, out: int) -> np.ndarray:
    """Patch centres along one axis, in continuous pixels of the small map."""
    return (patch / 2 + stride * np.arange(n)) * out / full


def grid_to_map(grid, full: int = 1024, patch: int = PATCH, stride: int = STRIDE,
                out: int = MAP_SIZE) -> np.ndarray:
    """Enlarge a grid to ``out x out`` (float32), linearly between the patch centres.

    Outside the outermost centres the values stay constant. ``full`` is the side of the image the
    grid was measured on.
    """
    grid = np.asarray(grid, dtype=np.float64)
    pixels = np.arange(out) + 0.5
    rows = _centers(grid.shape[0], full, patch, stride, out)
    columns = _centers(grid.shape[1], full, patch, stride, out)
    wide = np.stack([np.interp(pixels, columns, row) for row in grid])
    return np.stack([np.interp(pixels, rows, column) for column in wide.T], 1).astype(np.float32)


def to_grid_and_back(full, patch: int = PATCH, stride: int = STRIDE,
                     out: int = MAP_SIZE) -> np.ndarray:
    """What the network sees of a full-size square map, e.g. r_star at test time."""
    height, width = np.shape(full)
    if height != width:
        raise ValueError(f"need a square map, got {height}x{width}")
    return grid_to_map(to_grid(full, patch, stride), width, patch, stride, out)


def area_average(img, out: int = MAP_SIZE) -> np.ndarray:
    """Shrink an HxW or HxWxC image to ``out x out`` by averaging blocks of pixels (float32)."""
    img = np.asarray(img, dtype=np.float64)
    if img.shape[0] != img.shape[1] or img.shape[0] % out:
        raise ValueError(f"need a square image with a side divisible by {out}, got {img.shape}")
    k = img.shape[0] // out
    return img.reshape(out, k, out, k, *img.shape[2:]).mean(axis=(1, 3)).astype(np.float32)


# --- which patches count -----------------------------------------------------------------------

def disc_range(D_signed, D_mean, px_per_D: float = Thresholds.px_per_D, full: int = 1024,
               patch: int = PATCH, stride: int = STRIDE) -> np.ndarray:
    """Range (largest - smallest) of signed D over everything that each patch's blur mixes.

    A pixel blurred by a disc of diameter d takes light from d/2 around it. So the area is the
    patch plus half the expected blur, ``px_per_D * D_mean / 2``, on each side. If it holds two
    depths, the ruler's question "which one disc blur is this?" has no right answer.

    ``D_signed`` is square and may be smaller than the ``full``-size image, like D_signed_256.
    """
    D_signed, D_mean = np.asarray(D_signed), np.asarray(D_mean)
    small = D_signed.shape[0] / full
    result = np.empty(D_mean.shape)
    for row, column in np.ndindex(D_mean.shape):
        reach = px_per_D * D_mean[row, column] / 2
        window = []
        for start in (row * stride, column * stride):
            first = int(np.floor((start - reach) * small))
            last = int(np.ceil((start + patch + reach) * small))
            window.append(slice(max(first, 0), last))
        area = D_signed[tuple(window)]
        result[row, column] = area.max() - area.min()
    return result


def readable(r, conf, tex, thresholds: Thresholds = Thresholds(),
             r_limit: float = TRIAL_BLURS[-1]) -> np.ndarray:
    """Patches whose blur could be measured."""
    return ((np.asarray(conf) >= thresholds.conf_min) & (np.asarray(tex) >= thresholds.texture_min)
            & (np.asarray(r) < r_limit))


def valid_mask(r, conf, tex, D_mean, D_std, D_range, thresholds: Thresholds = Thresholds(),
               r_limit: float = TRIAL_BLURS[-1]) -> np.ndarray:
    """Patches that count in the loss: readable, and (nearly) one D in the patch and its blur.

    ``D_range`` comes from :func:`disc_range`.
    """
    D_mean = np.asarray(D_mean)
    inside = np.maximum(thresholds.D_std_min, thresholds.D_std_rel * D_mean)
    around = np.maximum(thresholds.disc_range_min, thresholds.disc_range_rel * D_mean)
    return (readable(r, conf, tex, thresholds, r_limit) & (np.asarray(D_std) <= inside)
            & (np.asarray(D_range) <= around))


def fill_unreadable(r, ok) -> np.ndarray:
    """Give each unreadable patch the reading of the nearest readable one.

    The network needs a value everywhere. These patches never count in the loss themselves.
    """
    from scipy.ndimage import distance_transform_edt

    if not np.any(ok):
        raise ValueError("no readable patch")
    nearest = distance_transform_edt(~np.asarray(ok), return_distances=False, return_indices=True)
    return np.asarray(r)[tuple(nearest)]


def patch_mask(valid, full: int = 1024, patch: int = PATCH, stride: int = STRIDE,
               out: int = MAP_SIZE) -> np.ndarray:
    """``out x out`` bools: the middle of every valid patch, one stride wide (8x8 pixels).

    The middles of neighbouring patches touch, so the loss sees whole areas. With only the 2x2
    centre pixels, the network learned to correct dots and left the rest of the map alone.
    """
    valid = np.asarray(valid)
    mask = np.zeros((out, out), dtype=bool)
    rows = np.round(_centers(valid.shape[0], full, patch, stride, out)).astype(int)
    columns = np.round(_centers(valid.shape[1], full, patch, stride, out)).astype(int)
    half = round(stride * out / full / 2)
    for i, j in zip(*np.nonzero(valid)):
        mask[rows[i] - half:rows[i] + half, columns[j] - half:columns[j] + half] = True
    return mask


# --- collected runs ----------------------------------------------------------------------------

def load_sample(folder, name: str) -> dict:
    """One collected run: its arrays, plus "meta" (its JSON)."""
    folder = Path(folder)
    with np.load(folder / f"{name}.npz") as arrays:
        sample = {key: arrays[key] for key in arrays}
    return {**sample, "meta": json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))}


def sample_masks(sample: dict, thresholds: Thresholds = Thresholds()) -> tuple:
    """(readable, valid) grids of a collected run."""
    r, conf, tex = sample["r_grid"], sample["conf_grid"], sample["tex_grid"]
    full, patch, stride, limit = (sample["meta"][key] for key in
                                  ("image_px", "patch", "stride", "r_limit"))
    around = disc_range(sample["D_signed_256"], sample["D_mean_grid"], thresholds.px_per_D, full,
                        patch, stride)
    return (readable(r, conf, tex, thresholds, limit),
            valid_mask(r, conf, tex, sample["D_mean_grid"], sample["D_std_grid"], around,
                       thresholds, limit))


class CorrectionDataset:
    """The collected runs of one side of the split, for a torch DataLoader.

    Item i is (r_256, aif_256, D_256, mask_256): float32 tensors of shapes (1, 256, 256),
    (3, 256, 256) and (1, 256, 256), and a bool tensor (1, 256, 256) that is True in the middle
    of valid patches. r is in px, D in Genfocus units, the image is sRGB in [0, 1].

    Runs without a valid patch are left out (their names are in ``skipped``). ``r_max`` is the
    largest blur in a valid patch: beyond it, a network trained on these runs knows nothing.

    Only runs of ``cameras`` are read (the number at the end of the name, ``train_0003_1`` is camera
    1). B stops at D = 33, so by default that is cameras 0 and 1: a camera 2 run (D 33-100, Phase 6)
    that ends up in the folder is left out.

    Tiled and untiled runs never mix: a folder with both raises ValueError. ``tiled`` says which
    (a run without the entry is untiled). Items of tiled runs carry a fifth tensor, (1, 256, 256):
    the tiles' lowest D over every pixel (``D_tile_low_256``, from collect_train.py --tiled).
    """

    def __init__(self, folder, split: str, thresholds: Thresholds = Thresholds(),
                 cameras=(0, 1)):
        if split not in ("train", "val"):
            raise ValueError(f"split must be train or val, got {split!r}")
        self.names, self.skipped, self.items, self.n_valid, self.r_max = [], [], [], 0, 0.0
        self.tiled = None
        # The JSON is written last, so a run that has one is complete.
        for path in sorted(Path(folder).glob("train_*.json")):
            if int(path.stem.rsplit("_", 1)[1]) not in cameras:
                continue
            meta = json.loads(path.read_text(encoding="utf-8"))
            tiled = bool(meta.get("tiled", False))
            if self.tiled is None:
                self.tiled = tiled
            elif tiled != self.tiled:
                raise ValueError(f"{folder} mixes tiled and untiled runs ({path.stem} is "
                                 f"{'tiled' if tiled else 'untiled'}); keep them in separate folders")
            if meta["split"] != split:
                continue
            sample = load_sample(folder, path.stem)
            ok, valid = sample_masks(sample, thresholds)
            if not valid.any():
                self.skipped.append(path.stem)
                continue
            geometry = [sample["meta"][key] for key in ("image_px", "patch", "stride")]
            r = grid_to_map(fill_unreadable(sample["r_grid"], ok), *geometry)
            self.names.append(path.stem)
            self.n_valid += int(valid.sum())
            self.r_max = max(self.r_max, float(sample["r_grid"][valid].max()))
            item = (r[None], sample["aif_256"], sample["D_256"][None],
                    patch_mask(valid, *geometry)[None])
            if tiled:
                item += (sample["D_tile_low_256"][None],)
            self.items.append(item)
        self.tiled = bool(self.tiled)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        import torch

        return tuple(torch.from_numpy(array) for array in self.items[index])
