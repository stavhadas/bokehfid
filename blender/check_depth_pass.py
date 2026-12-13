"""Phase 1 Step 4: does the depth pass hold planar depth or distance along the ray?

A flat wall faces the camera at exactly 3 m. Prints the depth file's values at a few pixels.
Run:  bash jobs/blender_job_template.sh blender/check_depth_pass.py
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO_ROOT / "blender"), str(REPO_ROOT / "src")]

import bpy  # noqa: E402

import common  # noqa: E402

scene, _ = common.setup_scene(seed=0)
# 10 x 10 m, far larger than the 2.16 m the camera sees at 3 m.
bpy.ops.mesh.primitive_plane_add(size=10.0, location=(0.0, 0.0, -3.0))
out_dir = REPO_ROOT / "runs" / "phase1" / "depth_check"
out_dir.mkdir(parents=True, exist_ok=True)
common.render_depth(scene, out_dir)

depth = common.read_pixels(out_dir / "depth.exr")[..., 0]
for name, (row, col) in {"centre": (512, 512), "middle of left edge": (512, 0),
                         "top left corner": (0, 0), "bottom right corner": (1023, 1023)}.items():
    print(f"DEPTH {name:20s} {depth[row, col]:.4f} m")
