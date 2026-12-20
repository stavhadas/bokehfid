"""The blur "ruler": read a blur diameter in pixels off an image.

Two methods. :func:`measure_disc` measures the disc of one defocused point light.
:func:`measure_effective_blur` asks, for a textured region, which disc blur of the sharp image
best reproduces the blurred one.

All images must be in **linear light** (EXR, or ``srgb_to_linear`` of a PNG), because defocus
mixes light linearly. Images are HxW or HxWxC floats. Diameters are in pixels. Points are
continuous pixel coordinates, (x, y) from the top-left corner, so pixel (col, row) is centred at
(col + 0.5, row + 0.5). Boxes are (x0, y0, x1, y1) in whole pixels, x1 and y1 excluded.
"""

import math
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

# 0 to 40 px in 0.5 px steps, then 2 px steps to 220 px (above the 200 px disc that the largest
# map value would mean if Genfocus units are a radius).
DEFAULT_D_GRID = np.concatenate([np.arange(0, 40.5, 0.5), np.arange(42, 222, 2.0)])
# The fitted gain may not leave this range: a nearly flat prediction could otherwise be stretched
# to fit noise.
GAIN_LIMITS = (0.5, 2.0)
BORDER_RING_PX = 2
PEAK_PIXELS = 10


# --- disc blur ---------------------------------------------------------------------------------

def _kernel_half(diameter_px: float) -> int:
    """Pixels the disc reaches from the centre pixel."""
    return max(math.ceil(diameter_px / 2 - 0.5), 0)


def disc_kernel(diameter_px: float, supersample: int = 8) -> np.ndarray:
    """Normalized kernel of a uniform disc, anti-aliased.

    Each value is the fraction of the pixel's area inside the disc, estimated on
    ``supersample x supersample`` points, then the kernel is scaled to sum to 1.

    Args:
        diameter_px: disc diameter, >= 0. Up to 1 px (the disc fits in one pixel) gives a delta.
        supersample: points per pixel side.

    Returns:
        Odd-sized square float64 array.
    """
    if diameter_px < 0:
        raise ValueError(f"diameter must not be negative, got {diameter_px}")
    half = _kernel_half(diameter_px)
    if half == 0:
        return np.ones((1, 1))
    size = 2 * half + 1
    # Sample positions relative to the centre of the middle pixel.
    points = (np.arange(size * supersample) + 0.5) / supersample - (half + 0.5)
    inside = points[None, :] ** 2 + points[:, None] ** 2 <= (diameter_px / 2) ** 2
    kernel = inside.reshape(size, supersample, size, supersample).mean(axis=(1, 3))
    return kernel / kernel.sum()


def _fft_length(n: int) -> int:
    """Smallest length >= n with no prime factor above 5, which the FFT handles quickly."""
    while True:
        m = n
        for p in (2, 3, 5):
            while m % p == 0:
                m //= p
        if m == 1:
            return n
        n += 1


def pad_reflect(img: np.ndarray, margin: int) -> np.ndarray:
    """``img`` with ``margin`` pixels added on each side, mirrored at the edges."""
    width = [(margin, margin), (margin, margin)] + [(0, 0)] * (img.ndim - 2)
    return np.pad(img, width, mode="reflect")


def crop_center(img: np.ndarray, height: int, width: int) -> np.ndarray:
    """The central ``height x width`` part of ``img``."""
    top, left = (img.shape[0] - height) // 2, (img.shape[1] - width) // 2
    return img[top:top + height, left:left + width]


def crop_padded(img: np.ndarray, box, margin: int) -> np.ndarray:
    """The box grown by ``margin`` pixels on each side.

    Uses real image pixels where there are any, and mirrors the image outside it.
    """
    x0, y0, x1, y1 = box
    if not (0 <= x0 < x1 <= img.shape[1] and 0 <= y0 < y1 <= img.shape[0]):
        raise ValueError(f"box {box} does not fit in an image of shape {img.shape[:2]}")
    return pad_reflect(img, margin)[y0:y1 + 2 * margin, x0:x1 + 2 * margin]


class _Blurrer:
    """Disc blurs of one image at many diameters, transforming the image only once."""

    def __init__(self, img: np.ndarray, max_diameter_px: float):
        self.height, self.width = img.shape[:2]
        self.margin = _kernel_half(max_diameter_px)
        padded = pad_reflect(img, self.margin)
        self.shape = tuple(_fft_length(n) for n in padded.shape[:2])
        self.spectrum = np.fft.rfft2(padded, s=self.shape, axes=(0, 1))

    def blur(self, diameter_px: float) -> np.ndarray:
        kernel = disc_kernel(diameter_px)
        half = kernel.shape[0] // 2
        kernel_spectrum = np.fft.rfft2(kernel, s=self.shape)
        if self.spectrum.ndim == 3:
            kernel_spectrum = kernel_spectrum[..., None]
        full = np.fft.irfft2(self.spectrum * kernel_spectrum, s=self.shape, axes=(0, 1))
        # The kernel's centre sits at (half, half), so the output is shifted by margin + half.
        start = self.margin + half
        return full[start:start + self.height, start:start + self.width]


def disc_blur(img, diameter_px: float) -> np.ndarray:
    """Convolve with a uniform disc, per channel, mirroring the image at its edges.

    Returns a float64 array of the shape of ``img``. Diameters up to 1 px leave it unchanged.
    """
    img = np.asarray(img, dtype=np.float64)
    if _kernel_half(diameter_px) == 0:
        disc_kernel(diameter_px)  # rejects negative diameters
        return img.copy()
    return _Blurrer(img, diameter_px).blur(diameter_px)


# --- point lights ------------------------------------------------------------------------------

def measure_disc(img_lin, center_xy, window_px: int) -> dict:
    """Diameter of the one bright disc on a darker background inside a window.

    The disc is every pixel above the 50% level between background and plateau. Its area A gives
    the diameter ``2 * sqrt(A / pi)``, which averages out noise and does not require a perfectly
    round disc.

    Args:
        img_lin: linear image. Color channels are averaged.
        center_xy: approximate disc centre.
        window_px: side of the square window around the centre. It must contain the whole disc,
            some background and no other disc.

    Returns:
        diameter_px, area_px, and the plateau and background levels. The background is the median
        of the window's 2 px border. The plateau is the median of the disc pixels, found from the
        10 brightest and then refined. A window with nothing above the background gives 0.

    Raises:
        ValueError: the disc touches the window's edge or is larger than the window. A window that
            lies entirely inside a disc is uniform, cannot be told from an empty one and gives 0.
    """
    img = np.asarray(img_lin, dtype=np.float64)
    if img.ndim == 3:
        img = img.mean(axis=2)
    cx, cy = center_xy
    x0, y0 = round(cx - window_px / 2), round(cy - window_px / 2)
    window = img[max(y0, 0):max(y0 + window_px, 0), max(x0, 0):max(x0 + window_px, 0)]

    ring = np.ones(window.shape, dtype=bool)
    ring[BORDER_RING_PX:-BORDER_RING_PX, BORDER_RING_PX:-BORDER_RING_PX] = False
    background = float(np.median(window[ring]))
    signal = window - background

    brightest = np.partition(signal.ravel(), -PEAK_PIXELS)[-PEAK_PIXELS:]
    plateau = float(brightest.mean())
    # Much darker than the border: the border lies on the disc, so it is not the background.
    if -signal.min() > max(2 * plateau, 1e-3):
        raise ValueError(f"the {window_px} px window at {center_xy} is smaller than its disc")
    if plateau <= 1e-6:
        return {"diameter_px": 0.0, "plateau": background, "background": background, "area_px": 0}
    for _ in range(2):
        plateau = float(np.median(signal[signal > plateau / 2]))

    disc = signal > plateau / 2
    if disc[0].any() or disc[-1].any() or disc[:, 0].any() or disc[:, -1].any():
        raise ValueError(f"the disc at {center_xy} touches the edge of the {window_px} px window")
    area = int(disc.sum())
    return {
        "diameter_px": 2 * math.sqrt(area / math.pi),
        "plateau": background + plateau,
        "background": background,
        "area_px": area,
    }


# --- textured regions --------------------------------------------------------------------------

def _fit_mse(pred: np.ndarray, out: np.ndarray) -> float:
    """MSE of ``gain * pred + offset`` against ``out``, best gain and offset for each channel."""
    pred = pred - pred.mean(axis=(0, 1))
    out = out - out.mean(axis=(0, 1))
    variance = (pred * pred).mean(axis=(0, 1))
    covariance = (pred * out).mean(axis=(0, 1))
    gain = np.divide(covariance, variance, out=np.ones_like(variance), where=variance > 1e-20)
    gain = np.clip(gain, *GAIN_LIMITS)
    # With both centred, the best offset for any gain has already been applied.
    return float(((out - gain * pred) ** 2).mean())


def effective_blur_error(aif_lin_padded, out_lin_patch, d: float) -> float:
    """How badly a disc blur of diameter ``d`` explains the output patch.

    Blurs the sharp patch, fits ``a * blurred + b`` to the output by least squares per channel
    (a within GAIN_LIMITS), and returns the mean squared error. The fit absorbs small brightness
    and color shifts, which are not blur.

    Args:
        aif_lin_padded: the sharp patch with the same margin on all four sides, at least about
            d/2, so the blur sees the true surroundings.
        out_lin_patch: the blurred patch, without margin.
        d: disc diameter in pixels.
    """
    sharp = np.asarray(aif_lin_padded, dtype=np.float64)
    out = np.asarray(out_lin_patch, dtype=np.float64)
    height, width = out.shape[:2]
    extra_y, extra_x = sharp.shape[0] - height, sharp.shape[1] - width
    if extra_y != extra_x or extra_y % 2 or extra_y // 2 < _kernel_half(d):
        raise ValueError(
            f"padded patch {sharp.shape[:2]} must add the same margin of at least "
            f"{_kernel_half(d)} px on all sides of the {out.shape[:2]} patch"
        )
    return _fit_mse(crop_center(disc_blur(sharp, d), height, width), out)


def _texture_energy(patch: np.ndarray) -> float:
    """Mean squared gradient. A smooth ramp or a flat area says little about blur."""
    gray = patch.mean(axis=2) if patch.ndim == 3 else patch
    dy, dx = np.gradient(gray)
    return float((dx**2 + dy**2).mean())


def _best_diameter(grid: np.ndarray, errors: np.ndarray) -> tuple[float, float]:
    """(d_eff, confidence) from the error curve.

    d_eff is the minimum of the parabola through the best grid point and its two neighbours.
    Confidence is ``1 - err_min / median(err)``: how far the minimum dips below a typical value,
    about 0 when every diameter fits equally well.
    """
    i = int(np.argmin(errors))
    d = float(grid[i])
    if 0 < i < len(grid) - 1:
        (x0, x1, x2), (y0, y1, y2) = grid[i - 1:i + 2], errors[i - 1:i + 2]
        left, right = x1 - x0, x1 - x2
        denominator = left * (y1 - y2) - right * (y1 - y0)
        if denominator != 0:
            vertex = x1 - 0.5 * (left**2 * (y1 - y2) - right**2 * (y1 - y0)) / denominator
            d = float(np.clip(vertex, x0, x2))
    typical = float(np.median(errors))
    # Below this the curve is rounding noise: the patch is flat.
    confidence = 1 - float(errors[i]) / typical if typical > 1e-12 else 0.0
    return d, confidence


def _grid(d_grid) -> np.ndarray:
    grid = DEFAULT_D_GRID if d_grid is None else np.asarray(d_grid, dtype=np.float64)
    if len(grid) == 0 or np.any(np.diff(grid) <= 0):
        raise ValueError("d_grid must be increasing")
    return grid


def measure_effective_blur(aif_lin, out_lin, box, d_grid=None) -> dict:
    """The disc diameter that best turns the sharp image into the output inside ``box``.

    Args:
        aif_lin: whole sharp (all-in-focus) image.
        out_lin: whole blurred image, same shape.
        box: (x0, y0, x1, y1) of the region to compare.
        d_grid: increasing diameters to try (default DEFAULT_D_GRID).

    Returns:
        d_eff (pixels), err_curve (MSE for each grid diameter), confidence (0 to 1, see
        :func:`_best_diameter`) and texture_energy (mean squared gradient of the sharp region).
    """
    aif, out = np.asarray(aif_lin, dtype=np.float64), np.asarray(out_lin, dtype=np.float64)
    if aif.shape != out.shape:
        raise ValueError(f"images differ in shape: {aif.shape} and {out.shape}")
    grid = _grid(d_grid)
    x0, y0, x1, y1 = box
    padded = crop_padded(aif, box, _kernel_half(grid[-1]))
    patch = out[y0:y1, x0:x1]
    errors = np.array([effective_blur_error(padded, patch, d) for d in grid])
    d_eff, confidence = _best_diameter(grid, errors)
    return {
        "d_eff": d_eff,
        "err_curve": errors,
        "confidence": confidence,
        "texture_energy": _texture_energy(aif[y0:y1, x0:x1]),
    }


def measure_effective_blur_boxes(aif_lin, outs_lin, boxes, d_grid=None) -> list[list[dict]]:
    """:func:`measure_effective_blur` for many boxes of many outputs of one sharp image.

    Gives the same results, but blurs the whole sharp image once per diameter and fits every box
    of every output from it.

    Args:
        aif_lin: whole sharp (all-in-focus) image.
        outs_lin: list of blurred images of the same shape, e.g. one per lens setting.
        boxes: list of (x0, y0, x1, y1) regions.
        d_grid: increasing diameters to try (default DEFAULT_D_GRID).

    Returns:
        result[j][k], the dict of :func:`measure_effective_blur` for output j and box k.
    """
    aif = np.asarray(aif_lin, dtype=np.float64)
    outs = [np.asarray(out, dtype=np.float64) for out in outs_lin]
    for out in outs:
        if aif.shape != out.shape:
            raise ValueError(f"images differ in shape: {aif.shape} and {out.shape}")
    for x0, y0, x1, y1 in boxes:
        if not (0 <= x0 < x1 <= aif.shape[1] and 0 <= y0 < y1 <= aif.shape[0]):
            raise ValueError(f"box {(x0, y0, x1, y1)} does not fit in {aif.shape[:2]}")
    grid = _grid(d_grid)
    windows = [(slice(y0, y1), slice(x0, x1)) for x0, y0, x1, y1 in boxes]

    blurrer = _Blurrer(aif, grid[-1])
    errors = np.empty((len(grid), len(outs), len(windows)))
    for i, d in enumerate(grid):
        blurred = blurrer.blur(d) if _kernel_half(d) else aif
        for j, out in enumerate(outs):
            for k, window in enumerate(windows):
                errors[i, j, k] = _fit_mse(blurred[window], out[window])

    energies = [_texture_energy(aif[window]) for window in windows]
    results = []
    for j in range(len(outs)):
        row = []
        for k, energy in enumerate(energies):
            d_eff, confidence = _best_diameter(grid, errors[:, j, k])
            row.append({"d_eff": d_eff, "err_curve": errors[:, j, k].copy(),
                        "confidence": confidence, "texture_energy": energy})
        results.append(row)
    return results


def _patch_means(img: np.ndarray, patch: int, stride: int) -> np.ndarray:
    """Mean of an HxWxC image inside every patch of the grid: (rows, columns, C)."""
    sums = np.pad(img.cumsum(0).cumsum(1), ((1, 0), (1, 0), (0, 0)))
    y = np.arange(0, img.shape[0] - patch + 1, stride)[:, None]
    x = np.arange(0, img.shape[1] - patch + 1, stride)[None, :]
    total = sums[y + patch, x + patch] - sums[y, x + patch] - sums[y + patch, x] + sums[y, x]
    return total / patch**2


def measure_effective_blur_grid(aif_lin, out_lin, patch: int = 64, stride: int = 64,
                                d_grid=None, workers: int | None = None) -> dict:
    """:func:`measure_effective_blur` for every patch of a regular grid.

    Gives the same readings, but computes the fit of all patches at once from running sums, which
    is many times faster when there are hundreds of overlapping patches. ``workers`` threads
    share the trial diameters (default: one per CPU this process may use, at most 8).

    Returns:
        d_eff, confidence and texture_energy, each a (rows, columns) array. Entry [r, c] is the
        patch whose top-left pixel is (x, y) = (c * stride, r * stride).
    """
    aif, out = np.asarray(aif_lin, dtype=np.float64), np.asarray(out_lin, dtype=np.float64)
    if aif.shape != out.shape:
        raise ValueError(f"images differ in shape: {aif.shape} and {out.shape}")
    if aif.ndim == 2:
        aif, out = aif[..., None], out[..., None]
    grid = _grid(d_grid)
    # Centred first: the variances below are differences of large sums.
    aif, out = aif - aif.mean(axis=(0, 1)), out - out.mean(axis=(0, 1))

    def means(img):
        return _patch_means(img, patch, stride)

    out_mean = means(out)
    out_variance = means(out * out) - out_mean**2
    blurrer = _Blurrer(aif, grid[-1])

    def errors_at(d):
        """:func:`_fit_mse` of every patch, written with means, variances and covariances."""
        pred = blurrer.blur(d) if _kernel_half(d) else aif
        pred_mean = means(pred)
        variance = means(pred * pred) - pred_mean**2
        covariance = means(pred * out) - pred_mean * out_mean
        gain = np.divide(covariance, variance, out=np.ones_like(variance), where=variance > 1e-20)
        gain = np.clip(gain, *GAIN_LIMITS)
        error = out_variance - 2 * gain * covariance + gain**2 * variance
        return np.maximum(error, 0).mean(axis=2)

    if workers is None:
        cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
        workers = min(cpus or 1, 8)
    with ThreadPoolExecutor(workers) as pool:
        errors = np.stack(list(pool.map(errors_at, grid)))

    rows, columns = errors.shape[1:]
    readings = {name: np.empty((rows, columns))
                for name in ("d_eff", "confidence", "texture_energy")}
    for r in range(rows):
        for c in range(columns):
            window = (slice(r * stride, r * stride + patch), slice(c * stride, c * stride + patch))
            d_eff, confidence = _best_diameter(grid, errors[:, r, c])
            readings["d_eff"][r, c], readings["confidence"][r, c] = d_eff, confidence
            readings["texture_energy"][r, c] = _texture_energy(aif[window])
    return readings
