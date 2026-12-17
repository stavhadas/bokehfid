"""Scene geometry for the calibration scenes. No bpy here, so it can be tested without Blender.

Image coordinates are continuous pixels: (0, 0) is the top-left corner of the image, so pixel
(col, row) has its centre at (col + 0.5, row + 0.5). World coordinates are Blender's, with the
camera at the origin looking down -Z, +X right and +Y up. "Depth" is planar: the distance along
the optical axis, so a point at depth z has world coordinate -z.
"""

import math
import random

from bokehfid.optics import Camera

CAMERA = Camera()

FOCUS_DISTANCES_M = (1.5, 4.0)
F_NUMBERS = (1.8, 2.8, 4.0)

POINT_DEPTH_RANGE_M = (0.5, 20.0)
POINT_DEPTH_COUNT = 10
POINT_DIAMETER_PX = 2.5
# A 7x7 grid of cell centres at 92, 232, ..., 932 px, each jittered by up to 10 px: centres stay
# at least 120 px apart and 80 px from the border.
GRID_CELLS = 7
GRID_FIRST_PX = 92.0
GRID_PITCH_PX = 140.0
GRID_JITTER_PX = 10.0

PLANE_DEPTH_RANGE_M = (0.6, 12.0)
PLANE_COUNTS = (4, 5, 6)
PLANE_GAP_PX = 24

# A card is one textured plane filling the frame (Phase 2 probe mode, where depth plays no role).
CARD_DEPTH_M = 2.0
# The plane reaches this far past every image edge, so no background shows at the border.
CARD_OVERSCAN_PX = 8


def focal_px(cam: Camera = CAMERA) -> float:
    """Focal length in pixels."""
    return cam.f_mm / cam.pixel_mm


def config_name(focus_m: float, N: float) -> str:
    return f"f{focus_m:.1f}_N{N:.1f}"


def all_configs() -> list[dict]:
    """The six depth-of-field configurations."""
    return [
        {"name": config_name(focus, N), "focus_m": focus, "N": N}
        for focus in FOCUS_DISTANCES_M
        for N in F_NUMBERS
    ]


def parse_config(name: str) -> dict:
    """The configuration called ``name``, e.g. "f1.5_N1.8"."""
    for config in all_configs():
        if config["name"] == name:
            return config
    names = ", ".join(c["name"] for c in all_configs())
    raise ValueError(f"unknown config {name!r}; expected one of: {names}")


def pixel_to_world(u: float, v: float, depth_m: float, cam: Camera = CAMERA) -> tuple:
    """World position of the point at planar depth ``depth_m`` that projects to pixel (u, v)."""
    scale = depth_m / focal_px(cam)
    return ((u - cam.width_px / 2) * scale, (cam.height_px / 2 - v) * scale, -depth_m)


def world_to_pixel(xyz, cam: Camera = CAMERA) -> tuple:
    """Pixel position (u, v) of a world point in front of the camera."""
    x, y, z = xyz
    scale = focal_px(cam) / -z
    return (cam.width_px / 2 + x * scale, cam.height_px / 2 - y * scale)


def sphere_radius_m(depth_m: float, cam: Camera = CAMERA,
                    diameter_px: float = POINT_DIAMETER_PX) -> float:
    """Radius that makes a sphere at ``depth_m`` about ``diameter_px`` wide."""
    return diameter_px / 2 * depth_m / focal_px(cam)


def projected_diameter_px(u: float, v: float, depth_m: float, radius_m: float,
                          cam: Camera = CAMERA) -> float:
    """Area-equivalent diameter of a small sphere's image.

    Off axis a sphere projects to a slightly elongated ellipse: ``2*r*f/z`` across and that
    divided by cos(theta) along the radial direction, theta being the angle off the axis.
    """
    f = focal_px(cam)
    cos_theta = f / math.sqrt(f**2 + (u - cam.width_px / 2) ** 2 + (v - cam.height_px / 2) ** 2)
    return 2 * radius_m * f / depth_m / math.sqrt(cos_theta)


def _log_spaced(low: float, high: float, count: int) -> list[float]:
    ratio = (high / low) ** (1 / (count - 1))
    return [low * ratio**i for i in range(count)]


def point_layout(seed: int, cam: Camera = CAMERA,
                 diameter_px: float = POINT_DIAMETER_PX) -> list[dict]:
    """Spheres of a point board: 3 or 4 at each of 10 depths, spread over the image grid.

    ``diameter_px`` sets the spheres' size in the image. It does not change the random draws, so
    one seed gives the same centres and depths at every size.
    """
    rng = random.Random(seed)
    depths = [
        depth
        for depth in _log_spaced(*POINT_DEPTH_RANGE_M, POINT_DEPTH_COUNT)
        for _ in range(rng.choice((3, 4)))
    ]
    cells = rng.sample([(c, r) for r in range(GRID_CELLS) for c in range(GRID_CELLS)],
                       len(depths))
    spheres = []
    for index, (depth, (col, row)) in enumerate(zip(depths, cells)):
        u = GRID_FIRST_PX + col * GRID_PITCH_PX + rng.uniform(-GRID_JITTER_PX, GRID_JITTER_PX)
        v = GRID_FIRST_PX + row * GRID_PITCH_PX + rng.uniform(-GRID_JITTER_PX, GRID_JITTER_PX)
        radius = sphere_radius_m(depth, cam, diameter_px)
        spheres.append({
            "id": index,
            "xyz": list(pixel_to_world(u, v, depth, cam)),
            "depth_m": depth,
            "radius_m": radius,
            "center_px": [u, v],
            "diameter_px": projected_diameter_px(u, v, depth, radius, cam),
        })
    return spheres


def texture_layout(seed: int, textures: list[str], cam: Camera = CAMERA) -> list[dict]:
    """4-6 fronto-parallel planes in separate cells of a 2x2 or 3x2 (columns x rows) grid.

    Args:
        seed: chooses the number of planes, their depths, cells and textures.
        textures: names to pick from, without repeats. Needs at least 6.
    """
    rng = random.Random(seed)
    count = rng.choice(PLANE_COUNTS)
    columns, rows = (2, 2) if count == 4 else (3, 2)
    low, high = PLANE_DEPTH_RANGE_M
    depths = [min(max(d * math.exp(rng.uniform(-0.1, 0.1)), low), high)
              for d in _log_spaced(low, high, count)]
    cells = rng.sample([(c, r) for r in range(rows) for c in range(columns)], count)
    chosen = rng.sample(sorted(textures), count)

    half_gap = PLANE_GAP_PX // 2
    planes = []
    for index, (depth, (col, row), texture) in enumerate(zip(depths, cells, chosen)):
        u0 = round(col * cam.width_px / columns) + half_gap
        u1 = round((col + 1) * cam.width_px / columns) - half_gap
        v0 = round(row * cam.height_px / rows) + half_gap
        v1 = round((row + 1) * cam.height_px / rows) - half_gap
        planes.append({
            "id": index,
            "depth_m": depth,
            "bbox_px": [u0, v0, u1, v1],
            # Corners in the order top left, bottom left, bottom right, top right, which is
            # counter-clockwise as seen by the camera (the face points towards it).
            "corners": [list(pixel_to_world(u, v, depth, cam))
                        for u, v in ((u0, v0), (u0, v1), (u1, v1), (u1, v0))],
            "texture": texture,
            "texture_offset": [rng.random(), rng.random()],
        })
    return planes


def card_layout(seed: int, textures: list[str], cam: Camera = CAMERA) -> dict:
    """One fronto-parallel plane at CARD_DEPTH_M filling the whole frame.

    Same keys as a :func:`texture_layout` plane. The texture is ``sorted(textures)[seed % n]``,
    so consecutive seeds give different textures.
    """
    rng = random.Random(seed)
    texture = sorted(textures)[seed % len(textures)]
    pad = CARD_OVERSCAN_PX
    u0, v0, u1, v1 = -pad, -pad, cam.width_px + pad, cam.height_px + pad
    return {
        "id": 0,
        "depth_m": CARD_DEPTH_M,
        "bbox_px": [u0, v0, u1, v1],
        "corners": [list(pixel_to_world(u, v, CARD_DEPTH_M, cam))
                    for u, v in ((u0, v0), (u0, v1), (u1, v1), (u1, v0))],
        "texture": texture,
        "texture_offset": [rng.random(), rng.random()],
    }
