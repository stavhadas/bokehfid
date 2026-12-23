"""Phase 5: the full evaluation. Resumable, one model load, one folder per run.

Needs a GPU for the runs (the reference rows are CPU only). Run from the repo root, normally through
jobs/eval_phase5.sh:
    python scripts/evaluate.py --dry-run                    # the plan, nothing is opened
    UNLOCK_TEST=True python scripts/evaluate.py --mode untiled   # the locked test scenes
    python scripts/evaluate.py --scene-root data/scenes/calib ...  # a dry rehearsal on other scenes
The test folder opens only with UNLOCK_TEST=True and a committed, unchanged
reports/checkpoints/phase5.md (evaluation.ensure_unlocked).

Plan (reports/checkpoints/phase5.md): scenes x 4 lens configs x 2 seeds x the methods of each mode.
A mode's B joins the plan when it can run (its checkpoint exists; tiled B only with --tiled-b or TILED_B=1).
Writes runs/phase5/<run_id>/{output.png, patches.npz, row.json, run.json} (run.json last: it marks the run done),
runs/phase5/gt/<scene>_<config>/row.json (the reference row: Blender's GT through the same ruler),
and rebuilds runs/phase5/results.csv: one row per run, all metrics and breakdowns.
"""
import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from bokehfid import evaluation as ev  # noqa: E402
from bokehfid.io import save_png, save_run_meta  # noqa: E402
from bokehfid.maps import load_scene  # noqa: E402


def make_renderer(steps: int):
    """f(aif, D, seed, tiled) -> (output, info). Loads the model; torch is imported only here."""
    from bokehfid.genfocus_wrapper import load_pipeline, run_bokeh

    pipe = load_pipeline()
    return lambda aif, D, seed, tiled: run_bokeh(pipe, aif, D, seed=seed, steps=steps, tiled=tiled,
                                                 return_info=True)


def list_scenes(root: Path, only=None) -> list[str]:
    names = sorted(path.parent.name for path in root.glob("*/meta.json"))
    return [name for name in names if not only or name in only]


def check_configs(root: Path, scenes: list[str]):
    for name in scenes:
        meta = json.loads((root / name / "meta.json").read_text(encoding="utf-8"))
        have = {config["name"] for config in meta["configs"]}
        if missing := set(ev.CONFIGS) - have:
            sys.exit(f"{name}: lens settings {sorted(missing)} are not in its meta.json "
                     f"(has {sorted(have)}); fix the protocol or the scene first")


def rebuild_csv(out: Path) -> int:
    rows = [json.loads(path.read_text(encoding="utf-8")) for path in
            sorted(out.glob("*/row.json")) + sorted(out.glob("gt/*/row.json"))]
    if rows:
        pd.DataFrame(rows).to_csv(out / "results.csv", index=False)
    return len(rows)


def identity(scene_name: str, config: dict, mode: str, method: str, seed: int) -> dict:
    return {"scene": scene_name, "config": config["name"], "focus_m": config["focus_m"],
            "N": config["N"], "mode": mode, "method": method, "seed": seed}


def write_json(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1, default=float), encoding="utf-8")


def do_gt_rows(root: Path, out: Path, scenes: list[str], unlock: bool):
    """The reference rows: CPU only, one per (scene, config), done before the model loads."""
    for name in scenes:
        todo = [c for c in ev.CONFIGS if not (out / "gt" / f"{name}_{c}" / "row.json").is_file()]
        if not todo:
            continue
        scene = load_scene(root / name, unlock_test=unlock)
        for config_name in todo:
            config = ev.config_of(scene, config_name)
            row, result = ev.evaluate_gt(scene, config)
            (out / "gt" / f"{name}_{config_name}").mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out / "gt" / f"{name}_{config_name}" / "patches.npz",
                                **result["patches"])
            write_json(out / "gt" / f"{name}_{config_name}" / "row.json",
                       {**identity(name, config, "gt", "GT", -1), **row})
        print(f"reference rows: {name} done", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true", help="list the runs, open nothing")
    parser.add_argument("--scene-root", type=Path, default=REPO_ROOT / "data" / "scenes" / "test")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "runs" / "phase5")
    parser.add_argument("--scene", action="append", help="only these scenes (repeatable)")
    parser.add_argument("--mode", choices=list(ev.METHODS), action="append",
                        help="only these modes (default: both)")
    parser.add_argument("--method", action="append", help="only these methods")
    parser.add_argument("--limit", type=int, help="stop after this many new runs")
    parser.add_argument("--steps", type=int, default=28)
    parser.add_argument("--tiled-b", action="store_true", default=os.environ.get("TILED_B") == "1",
                        help="also run the tiled B (its checkpoint must exist); off until the students decide "
                        "that it enters the final test (or TILED_B=1)")
    args = parser.parse_args(argv)

    unlock = ev.ensure_unlocked(args.scene_root) if not args.dry_run else False
    scenes = list_scenes(args.scene_root, args.scene)
    if not scenes:
        sys.exit(f"no scenes (folders with meta.json) in {args.scene_root}")
    b_ready = {"untiled": ev.B_CHECKPOINTS["untiled"].is_file(),
               "tiled": args.tiled_b and ev.B_CHECKPOINTS["tiled"].is_file()}
    plan = [run for run in ev.make_plan(scenes, args.mode or tuple(ev.METHODS), b_available=b_ready)
            if not args.method or run["method"] in args.method]

    def done(run):
        return (args.out / run["run_id"] / "run.json").is_file()

    todo = [run for run in plan if not done(run)][:args.limit]
    print(f"{len(scenes)} scenes; plan {len(plan)} runs: {sum(map(done, plan))} done, "
          f"{len(todo)} to run now. B ready: {b_ready}", flush=True)
    if args.dry_run:
        for mode in ev.METHODS:
            for method in ev.METHODS[mode]:
                count = sum(r["mode"] == mode and r["method"] == method for r in plan)
                print(f"  {mode:8s} {method:12s} {count} runs" if count else
                      f"  {mode:8s} {method:12s} not in the plan (not available yet)")
        return
    check_configs(args.scene_root, scenes)
    do_gt_rows(args.scene_root, args.out, scenes, unlock)
    if not todo:
        print(f"{rebuild_csv(args.out)} rows in results.csv")
        return

    res = ev.load_resources(todo)  # the curves and networks, before the slow model load
    render = make_renderer(args.steps)
    failed, seconds, scene, start = [], [], None, time.perf_counter()
    for number, run in enumerate(todo, 1):
        t0 = time.perf_counter()
        try:
            if scene is None or scene["dir"].name != run["scene"]:
                scene = load_scene(args.scene_root / run["scene"], unlock_test=unlock)
            config = ev.config_of(scene, run["config"])
            r_star = ev.target(scene, config)
            D, info_map = ev.build_map(run["mode"], run["method"], r_star, scene["aif"], res)
            out_image, info = render(scene["aif"], D, run["seed"], run["tiled"])
            run_dir = args.out / run["run_id"]
            run_dir.mkdir(parents=True, exist_ok=True)
            save_png(run_dir / "output.png", out_image)
            if run["method"] == "A_anchor":
                np.savez_compressed(run_dir / "maps.npz", D=D, anchor_mask=info_map.pop("mask"))
            row, result = ev.evaluate_output(out_image, scene, config)
            np.savez_compressed(run_dir / "patches.npz", **result["patches"])  # for the scatter
            ident = identity(run["scene"], config, run["mode"], run["method"], run["seed"])
            write_json(run_dir / "row.json", {"run_id": run["run_id"], **ident, **row})
            save_run_meta(run_dir / "run.json", {**run, "steps": args.steps, "lens": config,
                                                 "map_info": info_map, "bokehnet": info})
        except Exception:  # one bad run should not stop the others
            traceback.print_exc()
            failed.append(run["run_id"])
            continue
        seconds.append(time.perf_counter() - t0)
        rebuild_csv(args.out)
        left = (len(todo) - number) * float(np.mean(seconds)) / 60
        print(f"[{number}/{len(todo)}] {run['run_id']}: median |r - r*| {row['all_median_abs_px']:.2f}"
              f" px on {row['all_n']} patches; {seconds[-1]:.0f} s; about {left:.0f} min left",
              flush=True)
    print(f"\n{len(todo) - len(failed)} of {len(todo)} runs done in "
          f"{(time.perf_counter() - start) / 60:.0f} min; {rebuild_csv(args.out)} rows in results.csv"
          + (f"; FAILED: {', '.join(failed)}" if failed else ""))
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
