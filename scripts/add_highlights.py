"""Phase 5: add the highlight columns (lights_*) to finished runs, from their saved outputs. No GPU, no re-render.

The first full evaluation looked for ``spheres`` in the test scenes' meta.json; they call them ``lights``. This reads
every run's output.png (and Blender's GT for the reference rows), measures the lights as evaluation.lights_row does, writes
them into the run's row.json and rebuilds results.csv. Safe to run twice (runs that have the columns are skipped).
    UNLOCK_TEST=True python scripts/add_highlights.py
Safe to run while evaluate.py is still running another mode: --mode untiled touches only that mode's finished runs, every
row.json is replaced atomically (a reader never sees half a file), and --no-csv leaves results.csv to the running job, which
rebuilds it after every run.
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


def write_atomic(path: Path, data: dict):
    """Write a JSON file so that a reader sees the old file or the new one, never half of it."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1, default=float), encoding="utf-8")
    tmp.replace(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "runs" / "phase5")
    parser.add_argument("--mode", choices=["untiled", "tiled", "gt"], action="append",
                        help="only these (default: all; 'gt' = the reference rows)")
    parser.add_argument("--no-csv", action="store_true", help="do not rebuild results.csv")
    parser.add_argument("--scene-root", type=Path, default=REPO_ROOT / "data" / "scenes" / "test")
    args = parser.parse_args(argv)
    unlock = ev.ensure_unlocked(args.scene_root)

    rows = sorted(args.out.glob("*/row.json")) + sorted(args.out.glob("gt/*/row.json"))
    todo = []
    for path in rows:
        row = json.loads(path.read_text(encoding="utf-8"))
        if "lights_total" not in row and (not args.mode or row["mode"] in args.mode):
            todo.append(path)
    print(f"{len(rows)} rows, {len(todo)} to fill in", flush=True)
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
            write_atomic(path, {**row, **extra})
            added += 1
    print(f"added to {added} rows"
          + ("" if args.no_csv else f"; {rebuild_csv(args.out)} rows in results.csv"))


if __name__ == "__main__":
    main()
