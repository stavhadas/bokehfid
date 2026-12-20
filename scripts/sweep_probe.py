"""Phase 2 Step 4: the probe sweep. Every run of the plan, resumable, one model load.

Needs a GPU. Run from the repository root (normally through jobs/sweep_phase2.sh):
    python scripts/sweep_probe.py --dry-run        # list the runs and which are done
    python scripts/sweep_probe.py                  # run everything that is not done yet
    python scripts/sweep_probe.py --only grid --limit 1   # one run first, to look at it
The plan (probe.sweep_plan, phase2.md Step 4) is texture only: grid maps 0-40 on 4 cards x 2
shuffles x 3 seeds, constant maps 50-100 on 4 cards, and the tiling check (constant 10, 30, 65 on
2 cards, tiled and untiled).
--untiled runs the Phase 3 version instead: the same grid and constant maps, all untiled (40 runs),
into runs/phase3/sweep_untiled/ and runs/phase3/samples_untiled.csv.

Each run writes runs/phase2/sweep/<run_id>/: output.png, overlay.png, samples.csv, details.npz
(the ruler's error curves) and run.json, which is written last and marks the run as done. A
killed job loses at most the run it was in; starting it again skips every finished run. After
each run, runs/phase2/samples.csv is rebuilt from all finished runs.
"""

import argparse
import collections
import json
import sys
import time
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402

from bokehfid.io import save_png, save_run_meta, srgb_to_linear  # noqa: E402
from bokehfid.maps import overlay_numbers  # noqa: E402
from bokehfid.probe import (  # noqa: E402
    UNTILED_CONST_D_GRID,
    build_probe,
    collect_samples,
    execute,
    load_scene,
    measure_probe,
    region_marks,
    run_done,
    sweep_plan,
    sweep_rows,
    write_csv,
)

SCENE_ROOT = REPO_ROOT / "data" / "scenes" / "calib"
SWEEP_DIR = REPO_ROOT / "runs" / "phase2" / "sweep"
SAMPLES_CSV = REPO_ROOT / "runs" / "phase2" / "samples.csv"
PARTS = ("grid", "const", "tiling")


def describe(run: dict) -> str:
    what = f"D = {run['level']:g} everywhere" if run["map_type"] == "const" else \
        f"grid, shuffle {run['shuffle']}"
    tiling = "" if run["tiled"] else ", UNTILED"
    return f"{run['scene']}, {what}, seed {run['seed']}{tiling} [{'+'.join(run['parts'])}]"


def do_run(pipe, run: dict, sweep_dir: Path, scene_root: Path, steps: int) -> dict:
    """Run, measure and save one run of the plan. Returns its info (timing, row counts)."""
    loaded = load_scene(scene_root / run["scene"], with_depth=False)
    meta, aif = loaded["meta"], loaded["aif"]
    probe = build_probe(meta, run["map_type"], shuffle=run["shuffle"] or 0, level=run["level"])
    run_dir = sweep_dir / run["run_id"]
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "run.json").unlink(missing_ok=True)  # not done until written again

    out, info = execute(pipe, aif, probe["map"], run["seed"], steps, tiled=run["tiled"])
    save_png(run_dir / "output.png", out)

    rows, details = measure_probe(srgb_to_linear(aif), srgb_to_linear(out), probe, details=True,
                                  d_grid=None if run["tiled"] or run["map_type"] != "const"
                                  else UNTILED_CONST_D_GRID)
    overlay = overlay_numbers(out, region_marks(probe), [row["D"] for row in rows],
                              [row["r"] for row in rows])
    save_png(run_dir / "overlay.png", overlay / 255.0)
    write_csv(run_dir / "samples.csv", sweep_rows(run, probe["kind"], rows))
    if probe["kind"] != "points":
        np.savez_compressed(run_dir / "details.npz", d_grid=details[0]["d_grid"],
                            err_curves=np.stack([d["err_curve"] for d in details]),
                            regions=np.array([row["region"] for row in rows]))
    measured = sum(row["r"] is not None for row in rows)
    save_run_meta(run_dir / "run.json", {
        **{key: run[key] for key in ("run_id", "scene", "map_type", "shuffle", "level", "seed",
                                     "tiled", "parts")},
        "kind": probe["kind"],
        "steps": steps,
        "regions": [{"id": reg["id"], "D": reg["D"]} for reg in probe["regions"]],
        "measured": measured,
        **info,
    })
    return {**info, "regions": len(rows), "measured": measured}


def summary(samples_csv: Path) -> str:
    """Rows per (map type, D): measured / all, for the 'counts match the plan' check."""
    import csv

    if not samples_csv.is_file():
        return "no samples yet"
    with samples_csv.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    counts = collections.defaultdict(lambda: [0, 0])
    for row in rows:
        key = (row["map_type"], row["tiled"], float(row["D"]))
        counts[key][1] += 1
        counts[key][0] += row["r"] != ""
    lines = [f"{len(rows)} rows in {samples_csv}", "map    tiled   D     measured/all"]
    for (map_type, tiled, level), (ok, total) in sorted(counts.items()):
        lines.append(f"{map_type:6s} {tiled:6s} {level:5g}  {ok:4d}/{total}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true", help="list the runs, run nothing")
    parser.add_argument("--only", choices=PARTS, action="append",
                        help="run only these parts of the plan (repeatable)")
    parser.add_argument("--limit", type=int, help="stop after this many new runs")
    parser.add_argument("--steps", type=int, default=28)
    parser.add_argument("--scene-root", type=Path, default=SCENE_ROOT)
    parser.add_argument("--untiled", action="store_true", help="the untiled sweep (Phase 3)")
    parser.add_argument("--sweep-dir", type=Path)
    parser.add_argument("--samples", type=Path)
    args = parser.parse_args()
    phase3 = REPO_ROOT / "runs" / "phase3"
    args.sweep_dir = args.sweep_dir or (phase3 / "sweep_untiled" if args.untiled else SWEEP_DIR)
    args.samples = args.samples or (phase3 / "samples_untiled.csv" if args.untiled
                                    else SAMPLES_CSV)

    full_plan = plan = sweep_plan(tiled=not args.untiled)
    if args.only:
        plan = [run for run in plan if set(run["parts"]) & set(args.only)]
    open_runs = [run for run in plan if not run_done(args.sweep_dir / run["run_id"])]
    todo = open_runs if args.limit is None else open_runs[:args.limit]
    print(f"plan: {len(plan)} runs, {len(plan) - len(open_runs)} done, {len(todo)} to run now",
          flush=True)

    # Check every scene before the slow model load.
    for scene in sorted({run["scene"] for run in todo}):
        if not (args.scene_root / scene / "meta.json").is_file():
            sys.exit(f"missing scene {args.scene_root / scene}")
    if args.dry_run:
        for run in plan:
            state = "done" if run_done(args.sweep_dir / run["run_id"]) else \
                ("next" if run in todo else "todo")
            print(f"  {state:4s}  {run['run_id']:32s}  {describe(run)}")
        return
    if not todo:
        print(summary(args.samples))
        return

    from bokehfid.genfocus_wrapper import load_pipeline  # torch only here

    start = time.perf_counter()
    pipe = load_pipeline()
    print(f"model loaded in {time.perf_counter() - start:.0f} s", flush=True)

    failed, seconds = [], []
    for k, run in enumerate(todo, 1):
        print(f"\n[{k}/{len(todo)}] {run['run_id']}: {describe(run)}", flush=True)
        t0 = time.perf_counter()
        try:
            info = do_run(pipe, run, args.sweep_dir, args.scene_root, args.steps)
        except Exception:  # one bad run should not stop the sweep
            traceback.print_exc()
            failed.append(run["run_id"])
            continue
        seconds.append(time.perf_counter() - t0)
        rows = collect_samples(args.sweep_dir, args.samples, full_plan)
        left = (len(todo) - k) * float(np.mean(seconds))
        print(f"  {info['measured']}/{info['regions']} regions measured; run_bokeh "
              f"{info['seconds']:.0f} s, whole run {seconds[-1]:.0f} s, peak "
              f"{info['peak_memory_bytes'] / 1024**3:.1f} GiB; samples.csv {rows} rows; "
              f"about {left / 60:.0f} min left", flush=True)

    print(f"\n{len(todo) - len(failed)} of {len(todo)} runs done in "
          f"{(time.perf_counter() - start) / 60:.0f} min"
          + (f"; FAILED: {', '.join(failed)}" if failed else ""))
    print(summary(args.samples))
    args.sweep_dir.mkdir(parents=True, exist_ok=True)
    with (args.sweep_dir / "last_job.json").open("w", encoding="utf-8") as handle:
        json.dump({"ran": [r["run_id"] for r in todo], "failed": failed}, handle, indent=2)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
