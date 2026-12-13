"""Shared Blender code for the Phase 1 scenes (Blender 5.2). Runs only inside Blender.

Camera convention: at the origin, looking down **-Z**, with +X right and +Y up (Blender's
default camera with no rotation). Depths are metres along the optical axis.

Every render is checked after saving, because a wrong color setting or a failed GPU kernel
gives a plausible looking file rather than an error.
"""

import shutil
import sys
import tempfile
import time
from pathlib import Path

import bpy
import numpy as np

import layout
from bokehfid.io import NO_HIT_DEPTH, linear_to_srgb, save_run_meta

# Otherwise messages still in Python's buffer are lost when Blender crashes, and the log does not
# show how far the script got.
sys.stdout.reconfigure(line_buffering=True)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SAMPLES = 512
DEFAULT_FILTER_WIDTH_PX = 0.01
# Checked by experiment (check_depth_pass.py, Blender 5.2.5): a flat wall facing the camera at 3 m
# reads 3.0000 m at the centre, an edge and two corners. Recorded in every meta.json, and applied
# by bokehfid.io.load_depth.
Z_PASS_IS_PLANAR = True


def enable_gpu() -> str:
    """Enable the GPU in Cycles, trying OPTIX then CUDA. Returns the backend that worked."""
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for backend in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = backend
        except TypeError:
            print(f"{backend}: not offered by this Blender on this machine")
            continue
        prefs.refresh_devices()
        print(f"{backend}: devices:", [(d.name, d.type) for d in prefs.devices])
        if any(d.type == backend for d in prefs.devices):
            # GPUs only: a CPU left enabled would share the render and hide a slow GPU.
            for device in prefs.devices:
                device.use = device.type == backend
            return backend
    # Fail instead of rendering on the CPU without saying so.
    raise RuntimeError("no GPU found with OPTIX or CUDA")


def setup_scene(seed: int, samples: int = DEFAULT_SAMPLES,
                filter_width_px: float = DEFAULT_FILTER_WIDTH_PX):
    """Empty scene with the camera and the render settings for measuring.

    Returns (scene, settings), where settings records what was set, for meta.json.
    """
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    backend = enable_gpu()
    cam = layout.CAMERA

    scene.render.engine = "CYCLES"
    scene.cycles.device = "GPU"
    scene.cycles.samples = samples
    scene.cycles.seed = seed
    # All three are ways for Cycles to change a disc's shape or brightness.
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = False
    scene.cycles.sample_clamp_direct = 0.0
    scene.cycles.sample_clamp_indirect = 0.0
    scene.cycles.filter_width = filter_width_px

    scene.render.resolution_x = cam.width_px
    scene.render.resolution_y = cam.height_px
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = False
    scene.render.dither_intensity = 0.0
    # The GPU compositor needs a graphics context, which a headless container may not provide.
    scene.render.compositor_device = "CPU"

    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0

    data = bpy.data.cameras.new("camera")
    data.lens = cam.f_mm
    data.sensor_width = cam.sensor_mm
    data.sensor_fit = "HORIZONTAL"
    data.clip_start = 0.05
    data.clip_end = 1000.0
    camera = bpy.data.objects.new("camera", data)
    scene.collection.objects.link(camera)
    scene.camera = camera

    settings = {
        "engine": "CYCLES",
        "backend": backend,
        "samples": samples,
        "depth_samples": 1,
        "filter_type": scene.cycles.pixel_filter_type,
        "filter_width_px": filter_width_px,
        "denoising": False,
        "adaptive_sampling": False,
        "view_transform": "Standard",
    }
    return scene, settings


def node_tree(idblock):
    """The empty node tree of a material or world, ready for new nodes."""
    if idblock.node_tree is None:
        idblock.use_nodes = True
    idblock.node_tree.nodes.clear()
    return idblock.node_tree


def read_pixels(path: Path) -> np.ndarray:
    """A saved image as HxWx3 float32, top row first. Values are as stored in the file."""
    image = bpy.data.images.load(str(path))
    try:
        width, height = image.size
        buffer = np.empty(width * height * image.channels, dtype=np.float32)
        image.pixels.foreach_get(buffer)
        channels = image.channels
    finally:
        bpy.data.images.remove(image)
    # Blender stores rows bottom to top.
    return buffer.reshape(height, width, channels)[::-1, :, :3]


def _render_still(scene, out_dir: Path, name: str) -> float:
    """Render once and save the result as <name>.exr (linear) and <name>.png (sRGB)."""
    exr, png = out_dir / f"{name}.exr", out_dir / f"{name}.png"
    exr.unlink(missing_ok=True)
    png.unlink(missing_ok=True)

    print(f"rendering {name} ...")
    start = time.perf_counter()
    bpy.ops.render.render(write_still=False)
    elapsed = time.perf_counter() - start

    result = bpy.data.images["Render Result"]
    settings = scene.render.image_settings
    settings.file_format = "OPEN_EXR"
    settings.color_mode = "RGB"
    settings.color_depth = "32"
    result.save_render(str(exr), scene=scene)
    settings.file_format = "PNG"
    settings.color_mode = "RGB"
    settings.color_depth = "8"
    result.save_render(str(png), scene=scene)

    for path in (exr, png):
        if not path.is_file():
            raise RuntimeError(f"render wrote no image at {path}")
    linear, encoded = read_pixels(exr), read_pixels(png)
    if not linear.max() > 0:
        raise RuntimeError(f"the image is completely black: {exr}")
    # The PNG must be the plain sRGB encoding of the EXR, with no tone curve in between.
    error = np.abs(linear_to_srgb(np.clip(linear, 0.0, 1.0)) - encoded).max()
    if error > 2 / 255:
        raise RuntimeError(f"{png.name} is not the sRGB encoding of {exr.name} (off by {error})")
    print(f"rendered {name} in {elapsed:.1f} s")
    return elapsed


def render_aif(scene, out_dir: Path) -> float:
    """All-in-focus render (depth of field off) to aif.{exr,png}. Returns the render time."""
    scene.camera.data.dof.use_dof = False
    return _render_still(scene, out_dir, "aif")


def render_dof(scene, out_dir: Path, focus_m: float, fstop: float) -> float:
    """Thin-lens render with a circular aperture to gt_<config>.{exr,png}."""
    dof = scene.camera.data.dof
    dof.use_dof = True
    dof.focus_object = None
    dof.focus_distance = focus_m
    dof.aperture_fstop = fstop
    dof.aperture_blades = 0
    dof.aperture_rotation = 0.0
    dof.aperture_ratio = 1.0
    return _render_still(scene, out_dir, f"gt_{layout.config_name(focus_m, fstop)}")


def render_depth(scene, out_dir: Path) -> float:
    """Write the Z pass, depth of field off, to depth.exr (float32). Returns the render time.

    The file holds the pass unchanged: planar depth (see Z_PASS_IS_PLANAR), and about 1e10 where
    a ray hits nothing. Read it with bokehfid.io.load_depth.
    """
    target = out_dir / "depth.exr"
    target.unlink(missing_ok=True)
    print("rendering depth ...")
    scene.camera.data.dof.use_dof = False
    scene.view_layers[0].use_pass_z = True
    samples = scene.cycles.samples
    # The depth pass is not averaged over samples, so one is enough.
    scene.cycles.samples = 1

    # Blender 5 compositor: a node group on the scene, and a File Output node per file.
    tree = bpy.data.node_groups.new("depth", "CompositorNodeTree")
    layers = tree.nodes.new("CompositorNodeRLayers")
    output = tree.nodes.new("CompositorNodeOutputFile")
    with tempfile.TemporaryDirectory(dir=out_dir) as temporary:
        output.directory = temporary
        output.file_name = "depth"
        output.format.media_type = "IMAGE"
        output.format.file_format = "OPEN_EXR"
        output.format.color_depth = "32"
        output.file_output_items.new("FLOAT", "z")
        tree.links.new(layers.outputs["Depth"], output.inputs["z"])
        scene.compositing_node_group = tree
        scene.render.use_compositing = True

        start = time.perf_counter()
        bpy.ops.render.render(write_still=False)
        elapsed = time.perf_counter() - start

        # The node adds its own suffixes to the name, so take whatever single EXR it wrote.
        written = list(Path(temporary).rglob("*.exr"))
        if len(written) != 1:
            raise RuntimeError(f"expected one depth file, got {[p.name for p in written]}")
        shutil.move(written[0], target)

    # Detach, or the later renders would write depth files too.
    scene.compositing_node_group = None
    bpy.data.node_groups.remove(tree)
    scene.cycles.samples = samples

    depth = read_pixels(target)[..., 0]
    hit = depth[depth < NO_HIT_DEPTH]
    if hit.size == 0 or not (0.3 < hit.min() and hit.max() < 40):
        raise RuntimeError(
            f"implausible depth pass: {hit.size} object pixels, "
            f"range {(hit.min(), hit.max()) if hit.size else None}"
        )
    print(f"rendered depth in {elapsed:.1f} s: {hit.size} object pixels, "
          f"{hit.min():.3f} to {hit.max():.3f} m")
    return elapsed


def write_meta(out_dir: Path, settings: dict, seed: int, configs: list[dict], assets: list[dict],
               extra: dict) -> None:
    """Write meta.json: camera, configs, render settings, versions, seed and asset licenses."""
    cam = layout.CAMERA
    meta = {
        **extra,
        "seed": seed,
        "camera": {
            "f_mm": cam.f_mm,
            "sensor_mm": cam.sensor_mm,
            "width_px": cam.width_px,
            "height_px": cam.height_px,
            "sensor_fit": "HORIZONTAL",
            "pose": "at the origin, looking down -Z, +X right, +Y up",
        },
        "configs": configs,
        "render": settings,
        "blender_version": bpy.app.version_string,
        "assets": assets,
        "z_pass_is_planar": Z_PASS_IS_PLANAR,
    }
    save_run_meta(out_dir / "meta.json", meta)
