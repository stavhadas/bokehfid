"""Random training scenes for Phase 4, as data. No bpy here, so it can be tested without Blender.

Coordinates are those of layout.py: camera at the origin looking down -Z, +Y up, depth along the
optical axis, image positions in pixels from the top left.

The scenes are collages, not rooms: what matters is variety in texture, depth and highlights.
Objects get a size in the *image* instead of their real size, so that far objects are still large
enough to measure blur on. Training and validation scenes draw from separate asset pools
(asset_pools.json), so validation tests textures the network has never seen.

A scene depends on its id (which pool), its seed, and the pools. Changing asset_pools.json changes
the scenes, so leave it alone once the full set is rendered.
"""

import json
import math
import random
import re
import sys
from pathlib import Path

import layout
import recipes

POOLS_PATH = Path(__file__).resolve().parent / "asset_pools.json"
SPLITS = ("train", "val")
KINDS = ("textures", "models", "hdris")

# 3 of every 20 scenes (15%) are validation. Decided by the scene's number, so a scene never
# changes side when more scenes are added.
VAL_PERIOD = 20
VAL_REMAINDERS = (3, 9, 16)

HDRI_SHARE = 0.7
# Share of the HDRI scenes without a wall, where the HDRI itself is the background.
OPEN_SHARE = 0.4
WALL_DEPTH_M = (7.0, 20.0)
WALL_MAX_TILT_DEG = 25.0
# Slope of the rays to the wall's edges. The image edge is at 0.36, so the wall fills the frame.
WALL_SLOPE = 0.4
FLOOR_BELOW_M = (0.6, 1.2)
OPEN_FLOOR_END_M = 20.0

OBJECT_COUNT = (5, 10)
NEAREST_OBJECT_M = 0.55
# One object is drawn from each band, the others anywhere.
NEAR_M, MIDDLE_M, FAR_FROM_M = (NEAREST_OBJECT_M, 1.45), (1.6, 3.9), 4.2
# Longest side of an object, as a share of the image width.
OBJECT_SIZE = (0.12, 0.45)
# No object reaches further from its centre than this share of its longest side (a cube's corner).
REACH = 0.87
CENTER_RANGE_PX = (130.0, 894.0)
# Textures denser than one texel per pixel would alias in the nearly point-sampled AIF.
PIXELS_PER_TEXEL = (1.0, 1.4)
TEXTURE_PX = 1024

LIGHT_COUNT = (0, 8)
NEAREST_LIGHT_M = 0.6


def load_pools(path: Path = POOLS_PATH) -> dict:
    """{"train"/"val": {"textures": [...], "models": {slug: [x, y, z] in metres}, "hdris": [...]}}.

    Raises:
        ValueError: an asset is in two pools, or in a calibration or test scene.
    """
    pools = json.loads(Path(path).read_text(encoding="utf-8"))
    scripts = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts not in sys.path:
        sys.path.append(scripts)
    from fetch_polyhaven import TEXTURES  # here, because fetch_polyhaven imports this module

    owner = {slug: "calibration" for slug in TEXTURES}
    owner.update({slug: "test" for slugs in recipes.assets().values() for slug in slugs})
    for split in SPLITS:
        for kind in KINDS:
            for slug in pools[split][kind]:
                if slug in owner:
                    raise ValueError(f"{slug} is in two pools: {owner[slug]} and {split}")
                owner[slug] = split
    return pools


def scene_index(scene_id: str) -> int:
    match = re.fullmatch(r"train_(\d{4})", scene_id)
    if not match:
        raise ValueError(f"expected a scene id like train_0007, got {scene_id!r}")
    return int(match.group(1))


def split_of(scene_id: str) -> str:
    """The side of a scene, one of SPLITS."""
    return "val" if scene_index(scene_id) % VAL_PERIOD in VAL_REMAINDERS else "train"


def image_to_metres(pixels: float, depth_m: float) -> float:
    """Length that covers ``pixels`` in the image at ``depth_m``."""
    return pixels * depth_m / layout.focal_px()


def _log_uniform(rng, low: float, high: float) -> float:
    return math.exp(rng.uniform(math.log(low), math.log(high)))


def _surface(rng, texture: str, depth_m: float) -> dict:
    """A texture with the width in metres of one repeat, right for a surface at ``depth_m``."""
    pixels = TEXTURE_PX * rng.uniform(*PIXELS_PER_TEXEL)
    return {"texture": texture, "tile_m": image_to_metres(pixels, depth_m),
            "offset": [rng.random(), rng.random()]}


def _wall(rng, texture: str) -> dict:
    """A plane behind everything, turned about the vertical axis in half of the cases."""
    depth = _log_uniform(rng, *WALL_DEPTH_M)
    tilt = rng.choice((0.0, rng.uniform(-WALL_MAX_TILT_DEG, WALL_MAX_TILT_DEG)))
    tangent, cosine = math.tan(math.radians(tilt)), math.cos(math.radians(tilt))
    corners, along = [], []
    for side, up in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        edge = depth / (1 - side * WALL_SLOPE * tangent)  # depth where the outer ray meets it
        x, y = side * WALL_SLOPE * edge, up * WALL_SLOPE * edge
        corners.append([x, y, -edge])
        along.append([x / cosine, y])
    edges = [-z for _, _, z in corners]
    return {**_surface(rng, texture, depth), "depth_m": depth, "tilt_deg": tilt,
            "nearest_m": min(edges), "farthest_m": max(edges), "corners": corners,
            # The corners' position on the wall in metres, for the texture coordinates.
            "along_m": along}


def _spread_center(rng, taken: list) -> tuple:
    """Of 10 random places, the one farthest from the objects already there."""
    candidates = [(rng.uniform(*CENTER_RANGE_PX), rng.uniform(*CENTER_RANGE_PX))
                  for _ in range(10)]
    if not taken:
        return candidates[0]
    return max(candidates, key=lambda c: min(math.dist(c, t) for t in taken))


def _object(rng, kind: str, depth: float, center: tuple, floor, texture: str,
            model: tuple) -> dict:
    """One object. ``model`` is (slug, dimensions), used if ``kind`` is "model"."""
    longest = image_to_metres(rng.uniform(*OBJECT_SIZE) * layout.CAMERA.width_px, depth)
    x, y, z = layout.pixel_to_world(*center, depth)
    # The floor comes into view at about 2.8 times its distance below the camera.
    on_floor = floor is not None and depth > 3 * floor["below_m"]
    if floor is not None and not on_floor:
        y = max(y, -floor["below_m"] + REACH * longest)  # floating, but not through the floor

    if kind == "model":
        size = [d * longest / max(model[1]) for d in model[1]]
        height, rotation = size[2], [0.0, rng.uniform(0, 360), 0.0]  # model files are Z-up
    elif kind == "plane":
        size = [longest, longest * rng.uniform(0.6, 1.0)]
        height, rotation = size[1], [rng.uniform(-30, 30), rng.uniform(-35, 35), 0.0]
    elif kind == "cube":
        size = [longest] * 3
        height, rotation = longest, [rng.uniform(-40, 40), rng.uniform(0, 90), 0.0]
    else:
        size, height, rotation = [longest], longest, [0.0, rng.uniform(0, 360), 0.0]
    if on_floor:
        rotation[0] = 0.0  # upright
        y = -floor["below_m"] + height / 2

    placed = {"kind": kind, "depth_m": depth, "longest_m": longest, "size_m": size,
              "height_m": height, "rotation_deg": rotation, "on_floor": on_floor,
              "xyz": [x, y, z]}  # the centre
    if kind == "model":
        return {"slug": model[0], **placed}
    return {**placed, **_surface(rng, texture, depth)}


def _area_lights(rng, farthest_m: float) -> list[dict]:
    """Two panels, one for the near objects and one for the far ones.

    Light falls off with distance squared, so a single panel would burn out the near objects or
    leave the far ones dark. Each stands to the side of its target, between it and the camera.
    """
    lights = []
    side = rng.choice((-1, 1))
    for target_depth in (rng.uniform(1.2, 2.0), 0.6 * farthest_m):
        distance = 0.9 * target_depth
        direction = (side * rng.uniform(0.5, 0.8), rng.uniform(0.3, 0.8), rng.uniform(0.4, 0.7))
        norm = math.hypot(*direction)
        position = [distance * d / norm for d in direction]
        position[2] -= target_depth
        lights.append({
            "xyz": position,
            "target": [0.0, 0.0, -target_depth],
            "size_m": distance * rng.uniform(0.2, 0.7),
            # A diffuse surface at distance r from a panel of P watts looks about
            # albedo * P / (pi * r)^2 bright, so 10 r^2 gives about its own albedo.
            "power_w": 10 * distance**2 * rng.uniform(0.5, 1.2),
            "color": [1.0, rng.uniform(0.85, 1.0), rng.uniform(0.7, 1.0)],
        })
        side = -side
    return lights


def build(scene_id: str, seed: int, pools: dict | None = None) -> dict:
    """The whole scene as numbers: light, wall, floor, objects and highlights."""
    split = split_of(scene_id)
    pool = (pools or load_pools())[split]
    rng = random.Random(seed)

    count = rng.randint(*OBJECT_COUNT)
    textures = rng.sample(sorted(pool["textures"]), count + 2)
    models = rng.sample(sorted(pool["models"]), count)
    wall_texture, floor_texture = textures.pop(), textures.pop()
    with_hdri = rng.random() < HDRI_SHARE
    open_scene = with_hdri and rng.random() < OPEN_SHARE

    wall = None if open_scene else _wall(rng, wall_texture)
    end = OPEN_FLOOR_END_M if open_scene else wall["nearest_m"]
    floor = None
    if rng.random() < 0.5:
        below = rng.uniform(*FLOOR_BELOW_M)
        floor = {**_surface(rng, floor_texture, 3 * below), "below_m": below,
                 # Up to the far side of a tilted wall; the rest is hidden behind the wall.
                 "end_m": OPEN_FLOOR_END_M if open_scene else wall["farthest_m"]}

    # Far enough in front of the wall that no corner goes through it.
    reach = REACH * OBJECT_SIZE[1] * layout.CAMERA.width_px / layout.focal_px()
    farthest = end / (1 + reach)
    bands = [NEAR_M, MIDDLE_M, (FAR_FROM_M, farthest)]
    objects, centers = [], []
    for index in range(count):
        band = bands[index] if index < len(bands) else (NEAREST_OBJECT_M, farthest)
        depth = _log_uniform(rng, *band)
        kind = "model" if rng.random() < 0.5 else rng.choice(("cube", "sphere", "plane"))
        slug = models[index]
        placed = _object(rng, kind, depth, _spread_center(rng, centers), floor, textures[index],
                         (slug, pool["models"][slug]))
        objects.append(placed)
        centers.append(layout.world_to_pixel(placed["xyz"]))

    lights = []
    margin = recipes.LIGHT_MARGIN_PX
    for index in range(rng.randint(*LIGHT_COUNT)):
        depth = _log_uniform(rng, NEAREST_LIGHT_M, farthest)
        lowest = layout.CAMERA.height_px - margin
        if floor:  # 5 cm above the floor at that depth
            lowest = min(lowest, layout.world_to_pixel((0, 0.05 - floor["below_m"], -depth))[1])
        u = rng.uniform(margin, layout.CAMERA.width_px - margin)
        v = rng.uniform(margin, lowest)
        lights.append({"id": index, **recipes.light_position(u, v, depth)})

    hdri = None
    if with_hdri:
        hdri = {"slug": rng.choice(sorted(pool["hdris"])), "yaw_deg": rng.uniform(0, 360),
                "strength": rng.uniform(0.8, 1.2)}
    return {
        "scene_id": scene_id,
        "split": split,
        "hdri": hdri,
        "area_lights": [] if with_hdri else _area_lights(rng, farthest),
        "ambient": None if with_hdri else rng.uniform(0.2, 0.5),
        "wall": wall,
        "floor": floor,
        "objects": objects,
        "lights": lights,
    }
