"""Phase 1 Step 7: build and render one test scene (recipes.py).

Run:  bash jobs/blender_job_template.sh blender/make_test_scene.py -- \\
          --scene-id desk_with_lamp --seed 101 --out data/scenes/test/desk_with_lamp
Writes aif.{exr,png}, depth.exr, gt_<config>.{exr,png} and meta.json into --out.
--preview renders only a quick aif.{exr,png}, to check the composition.
Needs scripts/fetch_polyhaven.py to have run first.

The test scenes are locked until Phase 5: look at them once, to check that they rendered.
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
from mathutils import Matrix, Vector  # noqa: E402

import common  # noqa: E402
import layout  # noqa: E402
import recipes  # noqa: E402

ASSET_DIR = REPO_ROOT / "data" / "assets"
# A ray hits a 5 px light blurred over a d px disc about (5/d)^2 of the time. At 2048 samples
# that is about 20 hits per pixel for d = 50 px.
TEST_SAMPLES = 2048
PREVIEW_SAMPLES = 64
# Size in metres of one repeat of a surface texture. The textures are 1024 px wide; repeats much
# smaller than this would alias in the nearly point-sampled AIF render.
TILE_M = {"floor": 3.0, "wall": 3.0, "table": 0.9}
# Poly Haven and Blender are Z-up, our world is Y-up with the camera looking down -Z. This turns
# +Z into +Y, and a model's front (-Y) into +Z, towards the camera.
Z_UP_TO_Y_UP = Matrix.Rotation(-math.pi / 2, 4, "X")


def load_manifest() -> dict:
    """{manifest key: {slug: record}}, for the assets of scripts/fetch_polyhaven.py."""
    path = ASSET_DIR / "manifest.json"
    if not path.is_file():
        raise RuntimeError(f"{path} is missing. Run: python scripts/fetch_polyhaven.py")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    wanted = recipes.assets()
    found = {key: {r["slug"]: r for r in manifest.get(key, [])}
             for key in ("test_textures", "models", "hdris")}
    for key, slugs in (("test_textures", wanted["textures"]), ("models", wanted["models"]),
                       ("hdris", wanted["hdris"])):
        missing = [slug for slug in slugs if slug not in found[key]]
        if missing:
            raise RuntimeError(f"not in {path}: {', '.join(missing)}. "
                               "Run: python scripts/fetch_polyhaven.py")
    return found


def add_world(scene, record: dict, yaw_deg: float, strength: float):
    """The HDRI as light and background, turned so that its up direction is our +Y."""
    world = bpy.data.worlds.new(record["slug"])
    scene.world = world
    tree = common.node_tree(world)
    nodes, links = tree.nodes, tree.links
    coordinates = nodes.new("ShaderNodeTexCoord")
    mapping = nodes.new("ShaderNodeMapping")
    # Applied X first, then Z: our Y onto the image's up axis, then a turn about that axis.
    mapping.inputs["Rotation"].default_value = (math.pi / 2, 0.0, math.radians(yaw_deg))
    environment = nodes.new("ShaderNodeTexEnvironment")
    environment.image = bpy.data.images.load(str(ASSET_DIR / record["file"]))
    background = nodes.new("ShaderNodeBackground")
    background.inputs["Strength"].default_value = strength
    output = nodes.new("ShaderNodeOutputWorld")
    links.new(coordinates.outputs["Generated"], mapping.inputs["Vector"])
    links.new(mapping.outputs["Vector"], environment.inputs["Vector"])
    links.new(environment.outputs["Color"], background.inputs["Color"])
    links.new(background.outputs["Background"], output.inputs["Surface"])


def texture_material(name: str, path: Path):
    material = bpy.data.materials.new(name)
    tree = common.node_tree(material)
    texture = tree.nodes.new("ShaderNodeTexImage")
    texture.image = bpy.data.images.load(str(path))
    diffuse = tree.nodes.new("ShaderNodeBsdfDiffuse")
    output = tree.nodes.new("ShaderNodeOutputMaterial")
    tree.links.new(texture.outputs["Color"], diffuse.inputs["Color"])
    tree.links.new(diffuse.outputs["BSDF"], output.inputs["Surface"])
    return material


def add_quad(scene, name: str, corners, uvs, material):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(corners, [], [(0, 1, 2, 3)])
    layer = mesh.uv_layers.new(name="uv")
    for loop, uv in zip(layer.data, uvs):
        loop.uv = uv
    mesh.materials.append(material)
    scene.collection.objects.link(bpy.data.objects.new(name, mesh))


def add_floor(scene, floor: dict, material):
    y, far = -floor["below_m"], floor["end_m"]
    half = 0.36 * far + 2.0  # past the edges of the view (half the sensor over the focal length)
    corners = [(-half, y, -0.3), (half, y, -0.3), (half, y, -far), (-half, y, -far)]
    uvs = [(x / TILE_M["floor"], -z / TILE_M["floor"]) for x, _, z in corners]
    add_quad(scene, "floor", corners, uvs, material)


def add_wall(scene, wall: dict, floor_y: float, material):
    z = -wall["depth_m"]
    x0, x1 = (layout.pixel_to_world(u, 0, wall["depth_m"])[0] for u in wall["u"])
    top = 0.36 * wall["depth_m"] + 0.5
    corners = [(x0, floor_y, z), (x1, floor_y, z), (x1, top, z), (x0, top, z)]
    uvs = [(x / TILE_M["wall"], y / TILE_M["wall"]) for x, y, _ in corners]
    add_quad(scene, "wall", corners, uvs, material)


def add_table(scene, table: dict, floor_y: float, material):
    """A counter reaching down to the floor, so that nothing floats."""
    x0, x1 = table["x_m"]
    near, far = table["depth_m"]
    top, z0, z1, tile = -table["below_m"], -near, -far, TILE_M["table"]
    faces = {
        "top": [(x0, top, z0), (x1, top, z0), (x1, top, z1), (x0, top, z1)],
        "front": [(x0, floor_y, z0), (x1, floor_y, z0), (x1, top, z0), (x0, top, z0)],
        "left": [(x0, floor_y, z1), (x0, floor_y, z0), (x0, top, z0), (x0, top, z1)],
        "right": [(x1, floor_y, z0), (x1, floor_y, z1), (x1, top, z1), (x1, top, z0)],
    }
    # Which two world axes run across each face.
    axes = {"top": (0, 2), "front": (0, 1), "left": (2, 1), "right": (2, 1)}
    for name, corners in faces.items():
        a, b = axes[name]
        uvs = [(corner[a] / tile, corner[b] / tile) for corner in corners]
        add_quad(scene, f"table_{name}", corners, uvs, material)


def world_bbox(objects) -> tuple:
    """Lowest and highest corner of the rendered meshes, in world coordinates."""
    bpy.context.view_layer.update()
    corners = [obj.matrix_world @ Vector(corner)
               for obj in objects if obj.type == "MESH" and not obj.hide_render
               for corner in obj.bound_box]
    return (Vector(min(c[i] for c in corners) for i in range(3)),
            Vector(max(c[i] for c in corners) for i in range(3)))


def add_model(scene, record: dict, placement: dict) -> dict:
    """Append every object of the model's .blend and stand it, scaled to height, at its place."""
    path = ASSET_DIR / record["file"]
    images_before = set(bpy.data.images)
    with bpy.data.libraries.load(str(path), link=False) as (source, target):
        target.objects = source.objects
        target.collections = source.collections
    collections = [c for c in target.collections if c is not None]
    objects = []
    for obj in target.objects:
        if obj is None:
            continue
        if obj.type in ("CAMERA", "LIGHT"):
            bpy.data.objects.remove(obj)
            continue
        scene.collection.objects.link(obj)
        objects.append(obj)

    # Switched off rather than removed: a helper can still be what a modifier points at.
    hidden = []
    for obj in objects:
        inside = [c for c in collections if obj.name in c.all_objects]
        if (obj.hide_render or any(c.hide_render for c in inside)
                or recipes.is_helper(obj.name, [c.name for c in inside])):
            # hide_viewport also keeps it out of the ray cast that checks the lights.
            obj.hide_render = obj.hide_viewport = True
            hidden.append(obj.name)
    if hidden:
        print(f"{record['slug']}: switched off {', '.join(sorted(hidden))}")
    if not any(obj.type == "MESH" and not obj.hide_render for obj in objects):
        raise RuntimeError(f"no visible mesh in {path}")

    # Relative texture paths are relative to the model's file, not to this unsaved scene.
    for image in set(bpy.data.images) - images_before:
        if image.filepath.startswith("//"):
            image.filepath = str(path.parent / image.filepath[2:])

    root = bpy.data.objects.new(f"model_{record['slug']}", None)
    scene.collection.objects.link(root)
    for obj in objects:
        if obj.parent is None:
            obj.parent = root

    turn = Z_UP_TO_Y_UP @ Matrix.Rotation(math.radians(placement["yaw_deg"]), 4, "Z")
    root.matrix_world = turn
    low, high = world_bbox(objects)
    scale = placement["height_m"] / (high.y - low.y)
    root.matrix_world = turn @ Matrix.Scale(scale, 4)
    low, high = world_bbox(objects)
    base = Vector(((low.x + high.x) / 2, low.y, (low.z + high.z) / 2))
    root.matrix_world = Matrix.Translation(Vector(placement["xyz"]) - base) @ root.matrix_world
    low, high = world_bbox(objects)
    return {**placement, "scale": scale, "bbox": [list(low), list(high)]}


def check_textures():
    """A missing texture renders magenta without any error, so look for it before rendering."""
    missing = [
        image.filepath for image in bpy.data.images
        if image.source == "FILE" and image.users and not image.packed_file
        and not Path(bpy.path.abspath(image.filepath)).is_file()
    ]
    if missing:
        raise RuntimeError(f"missing textures: {missing}")


def add_lights(scene, lights: list[dict], skip_hidden: bool = False) -> list[dict]:
    """Emissive spheres, each moved if needed until the camera can see its centre.

    A light that stays hidden is an error, or is left out with ``skip_hidden`` (training scenes).
    """
    material = bpy.data.materials.new("glow")
    tree = common.node_tree(material)
    emission = tree.nodes.new("ShaderNodeEmission")
    emission.inputs["Color"].default_value = (1.0, 0.85, 0.6, 1.0)
    emission.inputs["Strength"].default_value = recipes.LIGHT_EMISSION
    output = tree.nodes.new("ShaderNodeOutputMaterial")
    tree.links.new(emission.outputs["Emission"], output.inputs["Surface"])

    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=4, radius=1.0)
    template = bpy.context.object
    mesh = template.data
    mesh.materials.append(material)
    bpy.data.objects.remove(template)

    placed = []
    width, margin = layout.CAMERA.width_px, recipes.LIGHT_MARGIN_PX
    for light in lights:
        sphere = bpy.data.objects.new(f"light_{light['id']}", mesh)
        scene.collection.objects.link(sphere)
        u, v = light["center_px"]
        for du, dv in recipes.LIGHT_NUDGES_PX:
            candidate = recipes.light_position(
                min(max(u + du, margin), width - margin), max(v + dv, margin), light["depth_m"])
            sphere.location = candidate["xyz"]
            sphere.scale = (candidate["radius_m"],) * 3
            bpy.context.view_layer.update()
            depsgraph = bpy.context.evaluated_depsgraph_get()
            direction = Vector(candidate["xyz"]).normalized()
            hit, _, _, _, obj, _ = scene.ray_cast(depsgraph, (0.0, 0.0, 0.0), direction)
            if hit and obj.name == sphere.name:
                placed.append({"id": light["id"], **candidate, "moved_px": [du, dv]})
                break
        else:
            if skip_hidden:
                print(f"light {light['id']} is hidden, left out")
                bpy.data.objects.remove(sphere)
                continue
            raise RuntimeError(f"light {light['id']} at {light['center_px']} is hidden")
        if (du, dv) != (0, 0):
            print(f"light {light['id']} was hidden, moved by ({du}, {dv}) px")
    return placed


def build_scene(scene, scene_id: str, seed: int) -> tuple[dict, list[dict]]:
    """Returns (meta entries, assets)."""
    manifest = load_manifest()
    plan = recipes.build(scene_id, seed)
    used = []

    hdri = manifest["hdris"][plan["hdri"]]
    used.append(hdri)
    add_world(scene, hdri, plan["hdri_yaw_deg"], plan["hdri_strength"])

    floor_y = -plan["floor"]["below_m"]
    for name, add in (("floor", add_floor), ("wall", add_wall), ("table", add_table)):
        surface = plan[name]
        if surface is None:
            continue
        record = manifest["test_textures"][surface["texture"]]
        used.append(record)
        material = texture_material(f"{name}_{surface['texture']}", ASSET_DIR / record["file"])
        if name == "floor":
            add(scene, surface, material)
        else:
            add(scene, surface, floor_y, material)

    objects = []
    for placement in plan["objects"]:
        record = manifest["models"][placement["slug"]]
        used.append(record)
        objects.append(add_model(scene, record, placement))
        low, high = objects[-1]["bbox"]
        print(f"{placement['slug']}: depth {-high[2]:.2f} to {-low[2]:.2f} m, "
              f"width {high[0] - low[0]:.2f} m")
        if -high[2] < 0.3:
            raise RuntimeError(f"{placement['slug']} reaches too close to the camera")

    lights = add_lights(scene, plan["lights"])
    check_textures()
    entries = {
        "lights": lights,
        "objects": objects,
        "surfaces": {name: plan[name] for name in ("floor", "wall", "table")},
        "hdri": {"slug": plan["hdri"], "yaw_deg": plan["hdri_yaw_deg"],
                 "strength": plan["hdri_strength"]},
        "emission_strength": recipes.LIGHT_EMISSION,
    }
    # An asset used twice is listed once.
    return entries, list({(a["slug"], a["file"]): a for a in used}.values())


def parse_args(argv):
    parser = argparse.ArgumentParser(prog="make_test_scene.py")
    parser.add_argument("--scene-id", choices=recipes.SCENE_IDS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--preview", action="store_true",
                        help=f"only a quick AIF render ({PREVIEW_SAMPLES} samples)")
    parser.add_argument("--samples", type=int, help=f"default {TEST_SAMPLES}")
    parser.add_argument("--filter-width", type=float, default=common.DEFAULT_FILTER_WIDTH_PX)
    return parser.parse_args(argv)


def main():
    args = parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    default_samples = PREVIEW_SAMPLES if args.preview else TEST_SAMPLES
    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    # meta.json is written last, so its presence means the scene is complete.
    (out_dir / "meta.json").unlink(missing_ok=True)

    print("Blender", bpy.app.version_string)
    scene, settings = common.setup_scene(args.seed, args.samples or default_samples,
                                         args.filter_width)
    entries, assets = build_scene(scene, args.scene_id, args.seed)

    if args.preview:
        common.render_aif(scene, out_dir)
        print(f"DONE (preview): {out_dir}")
        return

    configs = layout.all_configs()
    times = {"depth": common.render_depth(scene, out_dir),
             "aif": common.render_aif(scene, out_dir)}
    for config in configs:
        times[config["name"]] = common.render_dof(scene, out_dir, config["focus_m"], config["N"])

    common.write_meta(out_dir, settings, args.seed, configs, assets, {
        "scene_id": args.scene_id,
        "kind": "test",
        "render_times_s": {name: round(value, 2) for name, value in times.items()},
        **entries,
    })
    print(f"DONE: {out_dir} ({sum(times.values()):.1f} s of rendering)")


if __name__ == "__main__":
    main()
