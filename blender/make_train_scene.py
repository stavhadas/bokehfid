"""Phase 4 Step 2: build and render one random training scene (train_recipes.py).

Run:  bash jobs/blender_job_template.sh blender/make_train_scene.py -- \\
          --scene-id train_0000 --seed 1000 --out data/scenes/train/train_0000
Writes only aif.{exr,png}, depth.exr and meta.json into --out: training needs no ground-truth
depth-of-field renders. Needs scripts/fetch_polyhaven.py to have run first.
"""

import argparse
import json
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
# Blender's Python sees neither this folder nor the project package by itself.
sys.path[:0] = [str(REPO_ROOT / "blender"), str(REPO_ROOT / "src")]

import bpy  # noqa: E402
from mathutils import Euler, Vector  # noqa: E402

import common  # noqa: E402
import train_recipes  # noqa: E402
from make_test_scene import (  # noqa: E402
    ASSET_DIR, add_lights, add_model, add_quad, add_world, check_textures, texture_material)

# The corners of the faces of a cube with side 1, counter-clockwise from outside. Front first.
CUBE_FACES = (
    ((-.5, -.5, .5), (.5, -.5, .5), (.5, .5, .5), (-.5, .5, .5)),
    ((.5, -.5, -.5), (-.5, -.5, -.5), (-.5, .5, -.5), (.5, .5, -.5)),
    ((.5, -.5, .5), (.5, -.5, -.5), (.5, .5, -.5), (.5, .5, .5)),
    ((-.5, -.5, -.5), (-.5, -.5, .5), (-.5, .5, .5), (-.5, .5, -.5)),
    ((-.5, .5, .5), (.5, .5, .5), (.5, .5, -.5), (-.5, .5, -.5)),
    ((-.5, -.5, -.5), (.5, -.5, -.5), (.5, -.5, .5), (-.5, -.5, .5)),
)


def load_manifest(split: str) -> dict:
    """{"textures"/"models"/"hdris": {slug: record}} for the split's pool."""
    path = ASSET_DIR / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    pool = train_recipes.load_pools()[split]
    found = {}
    for kind in train_recipes.KINDS:
        found[kind] = {r["slug"]: r for r in manifest.get(f"{split}_{kind}", [])}
        missing = [slug for slug in pool[kind] if slug not in found[kind]]
        if missing:
            raise RuntimeError(f"not in {path}: {', '.join(missing)}. "
                               "Run: python scripts/fetch_polyhaven.py")
    return found


def add_ambient(scene, strength: float):
    """Weak white light from everywhere, so that the panels' shadows are not black."""
    world = bpy.data.worlds.new("ambient")
    scene.world = world
    tree = common.node_tree(world)
    background = tree.nodes.new("ShaderNodeBackground")
    background.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    background.inputs["Strength"].default_value = strength
    output = tree.nodes.new("ShaderNodeOutputWorld")
    tree.links.new(background.outputs["Background"], output.inputs["Surface"])


def add_area_light(scene, index: int, light: dict):
    data = bpy.data.lights.new(f"panel_{index}", "AREA")
    data.energy = light["power_w"]
    data.size = light["size_m"]
    data.color = light["color"]
    panel = bpy.data.objects.new(data.name, data)
    panel.location = light["xyz"]
    # An area light shines along its own -Z.
    direction = Vector(light["target"]) - Vector(light["xyz"])
    panel.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    panel.visible_camera = False
    scene.collection.objects.link(panel)


def to_uv(point_m, surface: dict) -> tuple:
    """Texture coordinates of a point given in metres along the surface."""
    s, t = surface["offset"]
    return (s + point_m[0] / surface["tile_m"], t + point_m[1] / surface["tile_m"])


def add_sphere(name: str, placed: dict, material):
    diameter = placed["size_m"][0]
    bpy.ops.mesh.primitive_uv_sphere_add(segments=96, ring_count=48, radius=diameter / 2)
    obj = bpy.context.object
    obj.name = name
    # Blender's 0-1 coordinates run once around the sphere and once from pole to pole.
    around, pole_to_pole = math.pi * diameter, math.pi * diameter / 2
    for loop in obj.data.uv_layers.active.data:
        loop.uv = to_uv((loop.uv[0] * around, loop.uv[1] * pole_to_pole), placed)
    for polygon in obj.data.polygons:
        polygon.use_smooth = True
    obj.data.materials.append(material)
    # The poles are on Z in Blender, and up is Y here.
    obj.rotation_euler = Euler((-math.pi / 2, math.radians(placed["rotation_deg"][1]), 0.0))
    obj.location = placed["xyz"]


def add_box_or_plane(scene, name: str, placed: dict, material):
    if placed["kind"] == "cube":
        width = height = depth = placed["size_m"][0]
        faces = CUBE_FACES
    else:
        (width, height), depth = placed["size_m"], 0.0
        faces = CUBE_FACES[:1]
    vertices = [(x * width, y * height, z * depth) for face in faces for x, y, z in face]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices, [], [tuple(range(4 * i, 4 * i + 4)) for i in range(len(faces))])
    layer = mesh.uv_layers.new(name="uv")
    corners = [(0, 0), (width, 0), (width, height), (0, height)] * len(faces)
    for loop, corner in zip(layer.data, corners):
        loop.uv = to_uv(corner, placed)
    mesh.materials.append(material)
    obj = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(obj)
    obj.rotation_euler = Euler([math.radians(angle) for angle in placed["rotation_deg"]])
    obj.location = placed["xyz"]


def build_scene(scene, scene_id: str, seed: int) -> tuple[dict, list[dict]]:
    """Returns (meta entries, assets)."""
    plan = train_recipes.build(scene_id, seed)
    manifest = load_manifest(plan["split"])
    used = []

    def material(surface):
        record = manifest["textures"][surface["texture"]]
        used.append(record)
        return texture_material(surface["texture"], ASSET_DIR / record["file"])

    if plan["hdri"]:
        record = manifest["hdris"][plan["hdri"]["slug"]]
        used.append(record)
        add_world(scene, record, plan["hdri"]["yaw_deg"], plan["hdri"]["strength"])
    else:
        add_ambient(scene, plan["ambient"])
        for index, light in enumerate(plan["area_lights"]):
            add_area_light(scene, index, light)

    wall, floor = plan["wall"], plan["floor"]
    if wall:
        add_quad(scene, "wall", wall["corners"], [to_uv(p, wall) for p in wall["along_m"]],
                 material(wall))
    if floor:
        y, far = -floor["below_m"], floor["end_m"]
        half = 0.4 * far + 2.0  # past the edges of the view
        corners = [(-half, y, -0.3), (half, y, -0.3), (half, y, -far), (-half, y, -far)]
        add_quad(scene, "floor", corners, [to_uv((x, -z), floor) for x, _, z in corners],
                 material(floor))

    objects = []
    for index, placed in enumerate(plan["objects"]):
        name = f"{placed['kind']}_{index}"
        if placed["kind"] == "model":
            record = manifest["models"][placed["slug"]]
            used.append(record)
            x, y, z = placed["xyz"]
            model = add_model(scene, record, {
                "slug": placed["slug"], "height_m": placed["height_m"],
                "yaw_deg": placed["rotation_deg"][1],
                "xyz": [x, y - placed["height_m"] / 2, z],  # the bottom centre
            })
            nearest = -model["bbox"][1][2]
            print(f"{placed['slug']}: nearest point at {nearest:.2f} m")
            if nearest < 0.3:
                raise RuntimeError(f"{placed['slug']} reaches too close to the camera")
            placed = {**placed, "scale": model["scale"], "bbox": model["bbox"]}
        elif placed["kind"] == "sphere":
            add_sphere(name, placed, material(placed))
        else:
            add_box_or_plane(scene, name, placed, material(placed))
        objects.append(placed)

    lights = add_lights(scene, plan["lights"], skip_hidden=True)
    check_textures()
    entries = {**plan, "objects": objects, "lights": lights,
               "lights_planned": len(plan["lights"])}
    # An asset used twice is listed once.
    return entries, list({(a["slug"], a["file"]): a for a in used}.values())


def parse_args(argv):
    parser = argparse.ArgumentParser(prog="make_train_scene.py")
    parser.add_argument("--scene-id", required=True, help="train_0000, train_0001, ...")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=common.DEFAULT_SAMPLES)
    return parser.parse_args(argv)


def main():
    args = parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    # meta.json is written last, so its presence means the scene is complete.
    (out_dir / "meta.json").unlink(missing_ok=True)

    print("Blender", bpy.app.version_string)
    scene, settings = common.setup_scene(args.seed, args.samples)
    entries, assets = build_scene(scene, args.scene_id, args.seed)
    times = {"depth": common.render_depth(scene, out_dir),
             "aif": common.render_aif(scene, out_dir)}
    common.write_meta(out_dir, settings, args.seed, [], assets, {
        "kind": "train",
        "render_times_s": {name: round(value, 2) for name, value in times.items()},
        **entries,
    })
    print(f"DONE: {out_dir} ({sum(times.values()):.1f} s of rendering)")


if __name__ == "__main__":
    main()
