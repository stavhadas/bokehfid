"""Defocus optics: how large the blur disc of a point is, in pixels.

The circle of confusion (CoC) of a point at depth S2, for a lens of focal length f and f-number N
focused at distance S1, has this diameter on the sensor::

    c = A * f / S1 * |S2 - S1| / S2        A = f / N (aperture diameter)

which can be rewritten as ``c = K * |1/S1 - 1/S2|`` with ``K = f^2 / N``.
So blur is linear in disparity (1/depth), not in depth.

This is the camera Blender renders, with the sensor at distance f behind the lens. The textbook
thin-lens formula puts it at ``f * S1 / (S1 - f)``, which makes every disc larger by
``S1 / (S1 - f)`` (3.4% when focused at 1.5 m with f = 50 mm). We follow Blender, so that the
formula and the rendered ground truth agree (decided in Phase 1, see
reports/checkpoints/phase1.md).

Depths are planar (along the optical axis) and in metres. Blur values are CoC *diameters* in
pixels of an image ``cam.width_px`` wide.

Worked example (f = 50 mm, N = 1.8, focus 1.5 m, 36 mm sensor, 1024 px): K is about 39.5 px*m
and the CoC of a point at infinity is about 26.3 px.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Camera:
    """Lens and sensor. Pixels are square and the sensor fit is horizontal.

    Attributes:
        f_mm: focal length in mm.
        sensor_mm: sensor width in mm.
        width_px: image width in pixels.
        height_px: image height in pixels.
    """

    f_mm: float = 50.0
    sensor_mm: float = 36.0
    width_px: int = 1024
    height_px: int = 1024

    @property
    def pixel_mm(self) -> float:
        """Side of one pixel on the sensor, in mm."""
        return self.sensor_mm / self.width_px


def _check_lens(focus_m: float, N: float, cam: Camera) -> None:
    if N <= 0:
        raise ValueError(f"f-number must be positive, got {N}")
    if focus_m <= cam.f_mm / 1000:
        raise ValueError(f"focus distance {focus_m} m must exceed the focal length {cam.f_mm} mm")


def coc_diameter_px(depth_m, focus_m: float, N: float, cam: Camera):
    """CoC diameter in pixels, ``A * f / S1 * |S2 - S1| / S2 / pixel``.

    Args:
        depth_m: planar depth S2 in metres, scalar or array, positive. ``inf`` is allowed and
            gives the limit value.
        focus_m: focus distance S1 in metres.
        N: f-number.
        cam: camera.

    Returns:
        CoC diameter in pixels, float64, same shape as ``depth_m``.

    Worked example (f = 50 mm, N = 1.8, S1 = 1.5 m, 36 mm / 1024 px): about 26.3 px at infinity.
    """
    _check_lens(focus_m, N, cam)
    f_m = cam.f_mm / 1000
    aperture_m = f_m / N
    depth = np.asarray(depth_m, dtype=np.float64)
    # |S2 - S1| / S2 written as |1 - S1/S2|, which stays finite for S2 = inf.
    coc_m = aperture_m * f_m / focus_m * np.abs(1.0 - focus_m / depth)
    return coc_m / (cam.pixel_mm / 1000)


def k_phys_px(focus_m: float, N: float, cam: Camera) -> float:
    """The constant K in px*m such that ``coc = K * |1/S1 - 1/S2|``.

    ``K = f^2 / N / pixel``, with f and the pixel size in metres. It does not depend on the focus
    distance, which is only checked to be a possible one.

    Worked example (f = 50 mm, N = 1.8, 36 mm / 1024 px): about 39.5 px*m.
    """
    _check_lens(focus_m, N, cam)
    f_m = cam.f_mm / 1000
    return float(f_m**2 / N / (cam.pixel_mm / 1000))


def signed_coc_px(depth_m, focus_m: float, N: float, cam: Camera):
    """CoC diameter in pixels with a sign: positive behind focus, negative in front.

    ``K * (1/S1 - 1/S2)``, with K from :func:`k_phys_px`. The absolute value equals
    :func:`coc_diameter_px`.

    Worked example (f = 50 mm, N = 1.8, S1 = 1.5 m, 36 mm / 1024 px): about +26.3 px at infinity.
    """
    depth = np.asarray(depth_m, dtype=np.float64)
    return k_phys_px(focus_m, N, cam) * (1.0 / focus_m - 1.0 / depth)


def planar_depth_from_ray_distance(dist, cam: Camera) -> np.ndarray:
    """Convert distance along each pixel's camera ray to depth along the optical axis.

    For a pinhole camera, the ray through a pixel at sensor offset (x, y) from the image centre
    has length ``sqrt(f^2 + x^2 + y^2)`` up to the sensor plane, so
    ``z = dist * f / sqrt(f^2 + x^2 + y^2)``.

    Args:
        dist: (height_px, width_px) array of ray distances, in metres. The result has the same
            unit.
        cam: camera. The principal point is the image centre.

    Returns:
        (height_px, width_px) float64 array of planar depths. ``z <= dist`` everywhere, with the
        largest difference in the corners.
    """
    dist = np.asarray(dist, dtype=np.float64)
    if dist.shape != (cam.height_px, cam.width_px):
        raise ValueError(f"expected shape {(cam.height_px, cam.width_px)}, got {dist.shape}")
    # Offsets of the pixel centres from the image centre, in mm.
    x = (np.arange(cam.width_px) + 0.5 - cam.width_px / 2) * cam.pixel_mm
    y = (np.arange(cam.height_px) + 0.5 - cam.height_px / 2) * cam.pixel_mm
    ray_mm = np.sqrt(cam.f_mm**2 + x[None, :] ** 2 + y[:, None] ** 2)
    return dist * cam.f_mm / ray_mm
