"""Phase 5: add the highlight columns (lights_*) to finished runs, from their saved outputs. No GPU, no re-render.

The first full evaluation looked for ``spheres`` in the test scenes' meta.json; they call them ``lights``. This reads
every run's output.png (and Blender's GT for the reference rows), measures the lights as evaluation.lights_row does, writes
them into the run's row.json and rebuilds results.csv. Safe to run twice (runs that have the columns are skipped).
    UNLOCK_TEST=True python scripts/add_highlights.py
"""
import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from bokehfid import evaluation as ev  # noqa: E402
from bokehfid.io import load_image_float, srgb_to_linear  # noqa: E402
from bokehfid.maps import load_scene  # noqa: E402
from evaluate import rebuild_csv  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "runs" / "phase5")
    parser.add_argument("--scene-root", type=Path, default=REPO_ROOT / "data" / "scenes" / "test")
    args = parser.parse_args(argv)
    unlock = ev.ensure_unlocked(args.scene_root)

    rows = sorted(args.out.glob("*/row.json")) + sorted(args.out.glob("gt/*/row.json"))
    todo = [path for path in rows if "lights_total" not in json.loads(path.read_text(encoding="utf-8"))]
    print(f"{len(rows)} rows, {len(todo)} without highlight columns", flush=True)
    scenes = {}
    added = 0
    for path in todo:
        row = json.loads(path.read_text(encoding="utf-8"))
        if row["scene"] not in scenes:
            scenes = {row["scene"]: load_scene(args.scene_root / row["scene"], unlock_test=unlock)}
        scene = scenes[row["scene"]]
        config = ev.config_of(scene, row["config"])
        if row["mode"] == "gt":
            out_lin = scene["gt"](row["config"])
        else:
            out_lin = srgb_to_linear(load_image_float(path.parent / "output.png"))
        extra = ev.lights_row(out_lin, scene, config)
        if extra:
            path.write_text(json.dumps({**row, **extra}, indent=1, default=float), encoding="utf-8")
            added += 1
    print(f"added to {added} rows; {rebuild_csv(args.out)} rows in results.csv")


if __name__ == "__main__":
    main()
