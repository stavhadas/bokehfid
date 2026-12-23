"""Paper figure "closeups", step 1 of 2: collect the pictures on the cluster. No BokehNet runs.

Reads the outputs that scripts/evaluate.py saved (runs/phase5/<run_id>/output.png) and, for the same scenes, the
sharp image and Blender's render, and writes them as PNGs in one small folder to copy to the laptop:
    runs/phase5/closeups/<scene>/{sharp,GT,<mode>_<method>}.png and lights.json
Step 2, the layout, is scripts/reports/paper_figures.py closeups (on the laptop).

Run through: bash jobs/eval_phase5.sh closeups
The two scenes are those where the tile-aware A lowers and raises the blur error the most at this lens
(mean of the two seeds, runs/phase5/results.csv).
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from bokehfid import evaluation as ev  # noqa: E402
from bokehfid import metrics  # noqa: E402
from bokehfid.io import linear_to_srgb, save_png  # noqa: E402
from bokehfid.maps import load_scene  # noqa: E402

SCENES, CONFIG, SEED = ("study_shelf", "desk_with_lamp"), "f1.5_N1.8", 0


def collect(scene_root: Path, runs: Path, out: Path, scenes=SCENES, config_name=CONFIG, seed=SEED) -> list[str]:
    """Write the panels of every scene; returns the run ids whose output is missing."""
    unlock = ev.ensure_unlocked(scene_root)
    missing = []
    for name in scenes:
        scene = load_scene(scene_root / name, unlock_test=unlock)
        config = ev.config_of(scene, config_name)
        folder = out / name
        folder.mkdir(parents=True, exist_ok=True)
        save_png(folder / "sharp.png", scene["aif"])
        save_png(folder / "GT.png", np.clip(linear_to_srgb(scene["gt"](config_name)), 0, 1))
        for mode, methods in ev.METHODS.items():
            for method in methods:
                run_id = f"{name}_{config_name}_{mode}_{method}_s{seed}"
                source = runs / run_id / "output.png"
                if source.is_file():
                    shutil.copyfile(source, folder / f"{mode}_{method}.png")
                else:
                    missing.append(run_id)
        lights = [{"id": s["id"], "center_px": s["center_px"], "sharp_px": s["diameter_px"],
                   "coc_px": float(metrics.coc_diameter_px(s["depth_m"], config["focus_m"], config["N"],
                                                           scene["cam"]))}
                  for s in metrics.lights_of(scene["meta"])]
        (folder / "lights.json").write_text(json.dumps(lights, indent=1), encoding="utf-8")
        print(f"{name}: {len(list(folder.glob('*.png')))} pictures, {len(lights)} lights -> {folder}")
    return missing


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scene-root", type=Path, default=REPO_ROOT / "data" / "scenes" / "test")
    parser.add_argument("--runs", type=Path, default=REPO_ROOT / "runs" / "phase5")
    parser.add_argument("--out", type=Path, help="default: <runs>/closeups")
    args = parser.parse_args(argv)
    missing = collect(args.scene_root, args.runs, args.out or args.runs / "closeups")
    if missing:
        sys.exit("no saved output for: " + ", ".join(missing))


if __name__ == "__main__":
    main()
