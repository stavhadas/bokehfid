"""Phase 1 Step 3 (and Phase 2 Step 2, cards): build and render one calibration scene.

Run:  bash jobs/blender_job_template.sh blender/make_calib_scene.py -- \\
          --kind {points,texture,card} --scene-id ID --seed S --out data/scenes/calib/ID \\
          [--only-config f1.5_N1.8] [--aif-only] [--point-px 16 --background grey]
Writes aif.{exr,png}, depth.exr, gt_<config>.{exr,png} and meta.json into --out. Cards (one
textured plane filling the frame, for Phase 2 probe mode) and --aif-only scenes get no gt_
renders. --point-px and --background change a point board's sphere size and background
(Phase 2 probe boards); the seed still sets the same centres as at the default size.
Texture scenes and cards need scripts/fetch_polyhaven.py to have run first.
"""

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
# Blender's Python sees neither this folder nor the project package by itself.
sys.path[:0] = [str(REPO_ROOT / "blender"), str(REPO_ROOT / "src")]

import bpy  # noqa: E402

import common  # noqa: E402
import layout  # noqa: E402

ASSET_DIR = REPO_ROOT / "data" / "assets"
# A ray hits a 2.5 px sphere blurred over a d px disc about (2.5/d)^2 of the time. At d = 70,
# the largest here, 512 samples would give less than one hit per pixel.
POINT_SAMPLES = 16384
POINT_EMISSION = 50.0
# What the camera sees between the planes; the planes themselves are lit with strength 1.
VISIBLE_BACKGROUND = 0.18
# Point board backgrounds (linear). Dark grey shows as about 63/255 in the sRGB PNG.
POINT_BACKGROUNDS = {"black": 0.0, "grey": 0.05}


def build_points(scene, seed: int, point_px: float = layout.POINT_DIAMETER_PX,
                 background_name: str = "black") -> dict:
    """A black (or dark grey) world and glowing spheres, ``point_px`` wide in the image."""
    level = POINT_BACKGROUNDS[background_name]
    world = bpy.data.worlds.new(background_name)
    scene.world = world
    tree = common.node_tree(world)
    background = tree.nodes.new("ShaderNodeBackground")
    background.inputs["Color"].default_value = (level, level, level, 1.0)
    output = tree.nodes.new("ShaderNodeOutputWorld")
    tree.links.new(background.outputs["Background"], output.inputs["Surface"])

    material = bpy.data.materials.new("glow")
    tree = common.node_tree(material)
    emission = tree.nodes.new("ShaderNodeEmission")
    emission.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    emission.inputs["Strength"].default_value = POINT_EMISSION
    output = tree.nodes.new("ShaderNodeOutputMaterial")
    tree.links.new(emission.outputs["Emission"], output.inputs["Surface"])

    spheres = layout.point_layout(seed, diameter_px=point_px)
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=4, radius=1.0)
    template = bpy.context.object
    mesh = template.data
    mesh.materials.append(material)
    bpy.data.objects.remove(template)
    for sphere in spheres:
        obj = bpy.data.objects.new(f"sphere_{sphere['id']}", mesh)
        obj.location = sphere["xyz"]
        obj.scale = (sphere["radius_m"],) * 3
        scene.collection.objects.link(obj)
    return {"spheres": spheres, "emission_strength": POINT_EMISSION,
            "point_diameter_px": point_px, "background": background_name,
            "background_level": level}


def even_world(scene):
    """White light from every direction, seen as mid grey by the camera."""
    world = bpy.data.worlds.new("even")
    scene.world = world
    tree = common.node_tree(world)
    nodes, links = tree.nodes, tree.links
    lighting = nodes.new("ShaderNodeBackground")
    lighting.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    visible = nodes.new("ShaderNodeBackground")
    visible.inputs["Color"].default_value = (*[VISIBLE_BACKGROUND] * 3, 1.0)
    path = nodes.new("ShaderNodeLightPath")
    mix = nodes.new("ShaderNodeMixShader")
    output = nodes.new("ShaderNodeOutputWorld")
    links.new(path.outputs["Is Camera Ray"], mix.inputs[0])
    links.new(lighting.outputs["Background"], mix.inputs[1])
    links.new(visible.outputs["Background"], mix.inputs[2])
    links.new(mix.outputs["Shader"], output.inputs["Surface"])


def load_manifest() -> dict:
    """slug -> record, for the textures downloaded by scripts/fetch_polyhaven.py."""
    path = ASSET_DIR / "manifest.json"
    if not path.is_file():
        raise RuntimeError(f"{path} is missing. Run: python scripts/fetch_polyhaven.py")
    records = json.loads(path.read_text(encoding="utf-8"))["textures"]
    return {record["slug"]: record for record in records}


def add_plane(scene, plane: dict, texture_path: Path):
    """A textured rectangle facing the camera, at about one texel per image pixel.

    Denser textures would alias in the nearly point-sampled AIF render, which would then not
    match the blurred renders.
    """
    image = bpy.data.images.load(str(texture_path))
    u0, v0, u1, v1 = plane["bbox_px"]
    du, dv = (u1 - u0) / image.size[0], (v1 - v0) / image.size[1]
    s, t = plane["texture_offset"]

    mesh = bpy.data.meshes.new(f"plane_{plane['id']}")
    mesh.from_pydata(plane["corners"], [], [(0, 1, 2, 3)])
    uv_layer = mesh.uv_layers.new(name="uv")
    # Same order as the corners: top left, bottom left, bottom right, top right.
    for loop, uv in zip(uv_layer.data, ((s, t + dv), (s, t), (s + du, t), (s + du, t + dv))):
        loop.uv = uv

    material = bpy.data.materials.new(f"texture_{plane['texture']}")
    tree = common.node_tree(material)
    texture = tree.nodes.new("ShaderNodeTexImage")
    texture.image = image
    diffuse = tree.nodes.new("ShaderNodeBsdfDiffuse")
    output = tree.nodes.new("ShaderNodeOutputMaterial")
    tree.links.new(texture.outputs["Color"], diffuse.inputs["Color"])
    tree.links.new(diffuse.outputs["BSDF"], output.inputs["Surface"])
    mesh.materials.append(material)

    scene.collection.objects.link(bpy.data.objects.new(mesh.name, mesh))


def build_texture(scene, seed: int) -> tuple[dict, list[dict]]:
    """Textured fronto-parallel planes under even light. Returns (meta entries, assets)."""
    manifest = load_manifest()
    planes = layout.texture_layout(seed, list(manifest))
    even_world(scene)
    assets = []
    for plane in planes:
        record = manifest[plane["texture"]]
        add_plane(scene, plane, ASSET_DIR / record["file"])
        assets.append(record)
    return {"planes": planes, "visible_background": VISIBLE_BACKGROUND}, assets


def build_card(scene, seed: int) -> tuple[dict, list[dict]]:
    """One textured plane filling the frame, under even light. Returns (meta entries, assets).

    The texture repeats if the plane is wider than the texture (Image Texture's default).
    """
    manifest = load_manifest()
    plane = layout.card_layout(seed, list(manifest))
    even_world(scene)
    record = manifest[plane["texture"]]
    add_plane(scene, plane, ASSET_DIR / record["file"])
    return {"planes": [plane], "visible_background": VISIBLE_BACKGROUND}, [record]


def parse_args(argv):
    parser = argparse.ArgumentParser(prog="make_calib_scene.py")
    parser.add_argument("--kind", choices=("points", "texture", "card"), required=True)
    parser.add_argument("--scene-id", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--only-config", type=layout.parse_config,
                        help="render the AIF and this config only, e.g. f1.5_N1.8")
    parser.add_argument("--aif-only", action="store_true",
                        help="render the AIF and depth only, no ground-truth configs")
    parser.add_argument("--point-px", type=float, default=layout.POINT_DIAMETER_PX,
                        help="points: sphere diameter in the image (px)")
    parser.add_argument("--background", choices=sorted(POINT_BACKGROUNDS), default="black",
                        help="points: what the camera sees behind the spheres")
    parser.add_argument("--samples", type=int,
                        help=f"default {common.DEFAULT_SAMPLES}, {POINT_SAMPLES} for points")
    parser.add_argument("--filter-width", type=float, default=common.DEFAULT_FILTER_WIDTH_PX)
    args = parser.parse_args(argv)
    if (args.kind == "card" or args.aif_only) and args.only_config:
        parser.error("cards and --aif-only render the AIF and depth only; "
                     "--only-config does not apply")
    if args.kind != "points" and (args.point_px != layout.POINT_DIAMETER_PX
                                  or args.background != "black"):
        parser.error("--point-px and --background are for --kind points")
    if args.point_px <= 0:
        parser.error("--point-px must be positive")
    return args


def main():
    args = parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    default_samples = POINT_SAMPLES if args.kind == "points" else common.DEFAULT_SAMPLES
    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    # meta.json is written last, so its presence means the scene is complete.
    (out_dir / "meta.json").unlink(missing_ok=True)

    print("Blender", bpy.app.version_string)
    scene, settings = common.setup_scene(args.seed, args.samples or default_samples,
                                         args.filter_width)
    if args.kind == "points":
        entries, assets = build_points(scene, args.seed, args.point_px, args.background), []
    elif args.kind == "texture":
        entries, assets = build_texture(scene, args.seed)
    else:
        entries, assets = build_card(scene, args.seed)

    if args.kind == "card" or args.aif_only:
        configs = []  # probe mode needs only the AIF (and depth for completeness)
    else:
        configs = [args.only_config] if args.only_config else layout.all_configs()
    times = {"depth": common.render_depth(scene, out_dir),
             "aif": common.render_aif(scene, out_dir)}
    for config in configs:
        times[config["name"]] = common.render_dof(scene, out_dir, config["focus_m"], config["N"])

    common.write_meta(out_dir, settings, args.seed, configs, assets, {
        "scene_id": args.scene_id,
        "kind": args.kind,
        "render_times_s": {name: round(value, 2) for name, value in times.items()},
        **entries,
    })
    print(f"DONE: {out_dir} ({sum(times.values()):.1f} s of rendering)")


main()
