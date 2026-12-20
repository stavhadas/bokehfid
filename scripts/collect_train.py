"""Phase 4 Step 3: run BokehNet on the training scenes and measure the blur it gives.

Needs a GPU and an EXR-capable OpenCV. Run from the repo root, normally through
jobs/collect_phase4.sh:
    python scripts/collect_train.py --dry-run      # list the runs
    python scripts/collect_train.py --count 1      # the first scene only, to look at it
    python scripts/collect_train.py                # every rendered scene that is not done yet
For each scene and 2 random cameras: build the map D from the depth, run BokehNet untiled, and
measure the blur on 64 px patches every 32 px, in linear light. The cameras and seeds follow from
the scene's name, so a run gives the same result whenever it is done.

Writes into data/collect/, per run <scene>_<k>:
    .png   BokehNet's output
    .npz   aif_256 (3x256x256, sRGB), D_256 and D_signed_256 (positive in front of the focus),
           and per patch r_grid, conf_grid, tex_grid, D_mean_grid, D_std_grid
    .json  camera, seed, settings. Written last, so it marks the run as done
"""
import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from bokehfid import correction_data as cd  # noqa: E402
from bokehfid.io import save_png, save_run_meta, srgb_to_linear  # noqa: E402
from bokehfid.maps import load_scene  # noqa: E402
from bokehfid.measure import measure_effective_blur_grid  # noqa: E402

CAMERAS_PER_SCENE = 2


def make_renderer(steps: int):
    """f(aif, D, seed) -> (output, info). Loads the model; torch is imported only here."""
    from bokehfid.genfocus_wrapper import load_pipeline, run_bokeh

    pipe = load_pipeline()
    return lambda aif, D, seed: run_bokeh(pipe, aif, D, seed=seed, steps=steps, tiled=False,
                                          return_info=True)


def rendered_scenes(root: Path, first: int = 0, count: int | None = None) -> list[str]:
    """Names of the finished scenes with a number in [first, first + count)."""
    names = sorted(meta.parent.name for meta in root.glob("train_*/meta.json"))
    last = float("inf") if count is None else first + count
    return [name for name in names if first <= int(name.removeprefix("train_")) < last]


def make_plan(scenes: list[str]) -> list[dict]:
    return [{"run_id": f"{scene}_{k}", "scene": scene, "camera": k,
             "seed": cd.stable_seed(scene, k) % 1000}
            for scene in scenes for k in range(CAMERAS_PER_SCENE)]


def collect(scene: dict, run: dict, render) -> tuple[np.ndarray, dict, dict]:
    """One run: (output image, arrays for the .npz, entries for the .json)."""
    aif, depth = scene["aif"], scene["depth_planar"]
    # Not the seed of BokehNet's noise: a different word gives an independent number.
    rng = np.random.default_rng(cd.stable_seed(run["scene"], run["camera"], "camera"))
    camera = cd.random_camera(depth, rng)
    signed = cd.signed_defocus(depth, camera["K"], camera["disp_focus"])
    D = np.abs(signed)

    out, info = render(aif, D, run["seed"])
    start = time.perf_counter()
    readings = measure_effective_blur_grid(scene["aif_lin"], srgb_to_linear(out), cd.PATCH,
                                           cd.STRIDE, cd.TRIAL_BLURS)
    arrays = {
        "aif_256": cd.area_average(aif).transpose(2, 0, 1),
        "D_256": cd.area_average(D),
        "D_signed_256": cd.area_average(signed),
        "r_grid": readings["d_eff"],
        "conf_grid": readings["confidence"],
        "tex_grid": readings["texture_energy"],
        "D_mean_grid": cd.to_grid(D),
        "D_std_grid": cd.grid_std(D),
    }
    meta = {**run, "split": scene["meta"]["split"], **camera, "tiled": False,
            "image_px": aif.shape[0], "patch": cd.PATCH, "stride": cd.STRIDE,
            "r_limit": cd.TRIAL_BLURS[-1], "bokehnet": info,
            "measure_seconds": time.perf_counter() - start}
    return out, arrays, meta


def save(folder: Path, run_id: str, out, arrays: dict, meta: dict):
    folder.mkdir(parents=True, exist_ok=True)
    save_png(folder / f"{run_id}.png", out)
    np.savez_compressed(folder / f"{run_id}.npz",
                        **{name: np.asarray(a, dtype=np.float32) for name, a in arrays.items()})
    save_run_meta(folder / f"{run_id}.json", meta)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true", help="list the runs, run nothing")
    parser.add_argument("--first", type=int, default=0, help="first scene number")
    parser.add_argument("--count", type=int, help="how many scene numbers (default: all)")
    parser.add_argument("--limit", type=int, help="stop after this many new runs")
    parser.add_argument("--steps", type=int, default=28)
    parser.add_argument("--scene-root", type=Path, default=REPO_ROOT / "data/scenes/train")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "data" / "collect")
    args = parser.parse_args(argv)

    scenes = rendered_scenes(args.scene_root, args.first, args.count)
    if not scenes:
        sys.exit(f"no rendered scenes in {args.scene_root} for these numbers")
    plan = make_plan(scenes)

    def done(run):
        return (args.out / f"{run['run_id']}.json").is_file()

    todo = [run for run in plan if not done(run)][:args.limit]
    print(f"{len(scenes)} scenes, {len(plan)} runs: {sum(map(done, plan))} done, "
          f"{len(todo)} to run now", flush=True)
    if args.dry_run:
        for run in plan:
            print(f"  {'done' if done(run) else 'todo'}  {run['run_id']}  seed {run['seed']}")
        return
    if not todo:
        return

    render = make_renderer(args.steps)
    failed, seconds, scene, start = [], [], None, time.perf_counter()
    for number, run in enumerate(todo, 1):
        t0 = time.perf_counter()
        try:
            if scene is None or scene["dir"].name != run["scene"]:
                scene = load_scene(args.scene_root / run["scene"])
            out, arrays, meta = collect(scene, run, render)
            save(args.out, run["run_id"], out, arrays, {**meta, "steps": args.steps})
        except Exception:  # one bad run should not stop the others
            traceback.print_exc()
            failed.append(run["run_id"])
            continue
        seconds.append(time.perf_counter() - t0)
        ok, valid = cd.sample_masks({**arrays, "meta": meta})
        left = (len(todo) - number) * float(np.mean(seconds)) / 60
        print(f"[{number}/{len(todo)}] {run['run_id']} ({meta['split']}): focus "
              f"{meta['focus_m']:.1f} m, max D {meta['max_D']:.0f}; {valid.sum()} valid of "
              f"{ok.sum()} readable of {valid.size} patches; {seconds[-1]:.0f} s "
              f"({meta['measure_seconds']:.0f} s measuring); about {left:.0f} min left", flush=True)
    minutes = (time.perf_counter() - start) / 60
    print(f"\n{len(todo) - len(failed)} of {len(todo)} runs done in {minutes:.0f} min"
          + (f", {CAMERAS_PER_SCENE * np.mean(seconds):.0f} s per scene" if seconds else "")
          + (f"; FAILED: {', '.join(failed)}" if failed else ""))

    totals = {"train": [0, 0], "val": [0, 0]}
    for path in sorted(args.out.glob("train_*.json")):
        sample = cd.load_sample(args.out, path.stem)
        totals[sample["meta"]["split"]][0] += 1
        totals[sample["meta"]["split"]][1] += int(cd.sample_masks(sample)[1].sum())
    for split, (runs, patches) in totals.items():
        print(f"collected so far, {split}: {runs} runs, {patches} valid patches")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
