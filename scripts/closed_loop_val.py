"""Phase 3 Step 6: closed loop on the validation scenes, untiled: today's A vs the refitted A.

Needs a GPU and an EXR-capable OpenCV. Run from the repo root, normally through
jobs/phase3_refit.sh:
    python scripts/closed_loop_val.py --dry-run                 # list the runs
    python scripts/closed_loop_val.py --count 1 --check-none    # the first scene only; look at it
    python scripts/closed_loop_val.py                           # everything that is not done yet
For every validation run of cameras 0-1 in data/collect_wide (18 scenes x 2 = 36 runs; camera 2 is Phase 6
data and is skipped), the same
camera and seed are rebuilt, the wanted blur is r* = 2 |D| (D: the collected, uncorrected map),
and BokehNet runs untiled with
    A_card   correct_A(r*, response_texture_untiled_c.json)        today's A, from the cards
    A_train  correct_A(r*, response_texture_untiled_train_c.json)  refitted on the train scenes
The uncorrected run ("none") is the collected one. --check-none renders it again for the chosen
scenes, to show that it gives the same output.

Writes runs/phase3/val_loop/<run>_<method>.{png,npz,json}, the JSON last (it marks the run done).
The .npz holds the readings and the *wanted* map (D_mean_grid, D_std_grid, D_signed_256: same for
every method, so that the depth rules for valid patches don't change with the correction), plus
the map BokehNet got (D_256, D_asked_grid). scripts/analyze_val_loop.py reads them.
"""
import argparse
import json
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from bokehfid import correction_data as cd  # noqa: E402
from bokehfid.correction import correct_A, correct_none  # noqa: E402
from bokehfid.io import save_png, save_run_meta  # noqa: E402
from bokehfid.maps import load_scene  # noqa: E402
from bokehfid.response import ResponseCurve  # noqa: E402

CURVES = {"A_card": REPO_ROOT / "reports/response/response_texture_untiled_c.json",
          "A_train": REPO_ROOT / "reports/response/response_texture_untiled_train_c.json"}


def load_curve(path) -> ResponseCurve:
    curve = ResponseCurve.from_json(path)
    if curve.option != "c" or curve.meta.get("tiled") is not False:
        raise ValueError(f"{path}: need option c measured without tiles")
    return curve


def make_renderer(steps: int):
    """f(aif, D, seed) -> (output, info). Loads the model; torch is imported only here."""
    from bokehfid.genfocus_wrapper import load_pipeline, run_bokeh

    pipe = load_pipeline()
    return lambda aif, D, seed: run_bokeh(pipe, aif, D, seed=seed, steps=steps, tiled=False,
                                          return_info=True)


def val_runs(collected: Path) -> list[dict]:
    """The collected validation runs of cameras 0-1 (their JSON), in order."""
    runs = []
    for path in sorted(collected.glob("train_*.json")):
        meta = json.loads(path.read_text(encoding="utf-8"))
        if meta["split"] == "val" and meta["camera"] < 2:
            runs.append(meta)
    return runs


def make_plan(runs: list[dict], count: int | None, check_none: bool) -> list[dict]:
    scenes = list(dict.fromkeys(run["scene"] for run in runs))[:count]
    methods = (["none"] if check_none else []) + list(CURVES)
    return [{"run_id": f"{run['run_id']}_{method}", "source": run["run_id"], "method": method,
             "scene": run["scene"], "camera": run["camera"], "seed": run["seed"]}
            for run in runs if run["scene"] in scenes for method in methods]


def one_run(scene: dict, run: dict, source: dict, curves: dict, render):
    """(output, arrays, meta) of one corrected run."""
    camera, signed = cd.camera_maps(scene["depth_planar"], run["scene"], run["camera"])
    if not np.isclose(camera["K"], source["K"], rtol=1e-6):
        raise ValueError(f"{run['source']}: camera K {camera['K']} differs from the collected "
                         f"{source['K']}; the map would not be the same")
    wanted = np.abs(signed)
    r_star = 2 * wanted
    D = correct_none(r_star) if run["method"] == "none" else correct_A(r_star, curves[run["method"]])
    out, info = render(scene["aif"], D, run["seed"])
    readings, settings = cd.measure_grid(scene["aif_lin"], out)
    arrays = {"aif_256": cd.area_average(scene["aif"]).transpose(2, 0, 1),
              "D_256": cd.area_average(D), "D_signed_256": cd.area_average(signed), **readings,
              "D_mean_grid": cd.to_grid(wanted), "D_std_grid": cd.grid_std(wanted),
              "D_asked_grid": cd.to_grid(D)}
    meta = {**run, "split": "val", **camera, "tiled": False, "image_px": scene["aif"].shape[0],
            **settings, "bokehnet": info,
            "curve": None if run["method"] == "none" else str(CURVES[run["method"]].relative_to(REPO_ROOT)),
            "curve_meta": None if run["method"] == "none" else curves[run["method"]].meta}
    return out, arrays, meta


def save(folder: Path, run_id: str, out, arrays: dict, meta: dict):
    folder.mkdir(parents=True, exist_ok=True)
    save_png(folder / f"{run_id}.png", out)
    np.savez_compressed(folder / f"{run_id}.npz",
                        **{name: np.asarray(a, dtype=np.float32) for name, a in arrays.items()})
    save_run_meta(folder / f"{run_id}.json", meta)


def compare_with_collected(folder: Path, collected: Path, run: dict) -> str:
    """How far the re-rendered "none" run is from the collected one."""
    new, old = cd.load_sample(folder, run["run_id"]), cd.load_sample(collected, run["source"])
    both = (new["conf_grid"] >= cd.CONF_MIN) & (old["conf_grid"] >= cd.CONF_MIN)
    diff = np.abs(new["r_grid"] - old["r_grid"])[both]
    return (f"re-rendered none vs collected: {both.sum()} readable patches, |r difference| median "
            f"{np.median(diff):.3f} px, max {diff.max():.3f} px")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true", help="list the runs, run nothing")
    parser.add_argument("--count", type=int, help="only the first this many validation scenes")
    parser.add_argument("--limit", type=int, help="stop after this many new runs")
    parser.add_argument("--check-none", action="store_true",
                        help="also render the uncorrected run again, to compare with the collected")
    parser.add_argument("--steps", type=int, default=28)
    parser.add_argument("--scene-root", type=Path, default=REPO_ROOT / "data/scenes/train")
    parser.add_argument("--collected", type=Path, default=REPO_ROOT / "data/collect_wide")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "runs/phase3/val_loop")
    args = parser.parse_args(argv)

    sources = {run["run_id"]: run for run in val_runs(args.collected)}
    if not sources:
        sys.exit(f"no validation runs in {args.collected}")
    plan = make_plan(list(sources.values()), args.count, args.check_none)

    def done(run):
        return (args.out / f"{run['run_id']}.json").is_file()

    todo = [run for run in plan if not done(run)][:args.limit]
    cameras = sorted({run["camera"] for run in sources.values()})
    print(f"{len(sources)} validation runs (cameras {cameras}); plan {len(plan)} runs: "
          f"{sum(map(done, plan))} done, {len(todo)} to run now", flush=True)
    if args.dry_run:
        for run in plan:
            print(f"  {'done' if done(run) else 'todo'}  {run['run_id']}  seed {run['seed']}")
        return
    if not todo:
        return
    curves = {name: load_curve(path) for name, path in CURVES.items()}  # before the model load
    render = make_renderer(args.steps)

    failed, seconds, scene, start = [], [], None, time.perf_counter()
    for number, run in enumerate(todo, 1):
        t0 = time.perf_counter()
        try:
            if scene is None or scene["dir"].name != run["scene"]:
                scene = load_scene(args.scene_root / run["scene"])
            out, arrays, meta = one_run(scene, run, sources[run["source"]], curves, render)
            meta["steps"] = args.steps
            save(args.out, run["run_id"], out, arrays, meta)
        except Exception:  # one bad run should not stop the others
            traceback.print_exc()
            failed.append(run["run_id"])
            continue
        seconds.append(time.perf_counter() - t0)
        ok, valid = cd.sample_masks({**arrays, "meta": meta})
        asked = arrays["D_asked_grid"]
        left = (len(todo) - number) * float(np.mean(seconds)) / 60
        print(f"[{number}/{len(todo)}] {run['run_id']}: max D asked {asked.max():.1f} (wanted "
              f"{meta['max_D']:.1f}); {valid.sum()} valid of {ok.sum()} readable; "
              f"{seconds[-1]:.0f} s; about {left:.0f} min left", flush=True)
        if run["method"] == "none":
            print("   " + compare_with_collected(args.out, args.collected, run), flush=True)
    print(f"\n{len(todo) - len(failed)} of {len(todo)} runs done in "
          f"{(time.perf_counter() - start) / 60:.0f} min"
          + (f"; FAILED: {', '.join(failed)}" if failed else ""))
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
