"""Phase 1 Step 2: check that Cycles renders on the GPU.

Run:  bash jobs/blender_job_template.sh blender/smoke_test.py
Writes runs/phase1/smoke.png and prints the device list and the render time.
"""

import time
from pathlib import Path

import bpy
from mathutils import Vector

OUTPUT = Path(__file__).resolve().parents[1] / "runs" / "phase1" / "smoke.png"
RESOLUTION = 256
SAMPLES = 64


def build_scene():
    """Empty scene with a cube, a point light and a camera looking at the cube."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene

    bpy.ops.mesh.primitive_cube_add(size=2.0, location=(0.0, 0.0, 0.0))

    light = bpy.data.lights.new("light", type="POINT")
    light.energy = 1000.0
    light_obj = bpy.data.objects.new("light", light)
    light_obj.location = (4.0, -2.0, 5.0)
    scene.collection.objects.link(light_obj)

    camera = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
    camera.location = (5.0, -5.0, 4.0)
    camera.rotation_euler = (-Vector(camera.location)).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(camera)
    scene.camera = camera
    return scene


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


def main():
    print("Blender", bpy.app.version_string)
    scene = build_scene()
    backend = enable_gpu()

    scene.render.engine = "CYCLES"
    scene.cycles.device = "GPU"
    scene.cycles.samples = SAMPLES
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = False
    scene.render.resolution_x = RESOLUTION
    scene.render.resolution_y = RESOLUTION
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = str(OUTPUT)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.unlink(missing_ok=True)

    print(f"BACKEND: {backend}")
    start = time.perf_counter()
    bpy.ops.render.render(write_still=True)
    elapsed = time.perf_counter() - start

    if not OUTPUT.is_file():
        raise RuntimeError(f"render wrote no image at {OUTPUT}")
    # A failed GPU kernel can leave a black image without raising.
    pixels = bpy.data.images.load(str(OUTPUT)).pixels[:]
    if max(pixels[0::4] + pixels[1::4] + pixels[2::4]) == 0:
        raise RuntimeError(f"the image is completely black: {OUTPUT}")
    print(f"RENDER TIME: {elapsed:.1f} s ({RESOLUTION}x{RESOLUTION}, {SAMPLES} samples)")
    print(f"saved {OUTPUT}")


main()
