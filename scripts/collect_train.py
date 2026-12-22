"""Phase 4 Step 3: run BokehNet on the training scenes and measure the blur it gives.

Needs a GPU and an EXR-capable OpenCV. Run from the repo root, normally through
jobs/collect_phase4.sh:
    python scripts/collect_train.py --dry-run      # list the runs
    python scripts/collect_train.py --count 1      # the first scene only, to look at it
    python scripts/collect_train.py                # every rendered scene that is not done yet
    python scripts/collect_train.py --cameras 2    # the large-D camera
    python scripts/collect_train.py --remeasure    # no GPU: see below
    python scripts/collect_train.py --tiled        # BokehNet tiled, into data/collect_tiled
For each scene and camera k: build the map D from the depth, run BokehNet untiled (or tiled, with
--tiled), and measure the blur on 64 px patches every 32 px, in linear light. Cameras 0 and 1 have a largest D of 10 to 33,
camera 2 of 33 to 100. The cameras and seeds follow from the scene's name, so a run gives the same
result whenever it is done.

--remeasure reads the finished runs of data/collect/ (made with trial blurs up to 140 px), measures
their saved outputs again with today's trial blurs, and writes them to the output folder. The
originals are not changed. All runs must be measured alike, because the confidence of a reading
depends on the trial blurs.

Writes per run <scene>_<k>, into data/collect_wide/ for cameras 0 and 1 (what Correction B and the
refit use) and into data/collect_large/ for camera 2 (D 33-100, only for the optional Phase 6), so the
two never mix. Tiled runs (cameras 0-1 only) go into data/collect_tiled/: tiled and untiled data never
mix either. --out puts every run in one folder instead:
    .png   BokehNet's output
    .npz   aif_256 (3x256x256, sRGB), D_256 and D_signed_256 (positive in front of the focus),
           and per patch r_grid, conf_grid, tex_grid, D_mean_grid, D_std_grid. Tiled runs also
           D_tile_low_256: the tiles' lowest D over every pixel (tiles.tile_lowest), 256x256
    .json  camera, seed, settings. Written last, so it marks the run as done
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
from bokehfid import tiles  # noqa: E402
from bokehfid.io import load_image_float, save_png, save_run_meta  # noqa: E402
from bokehfid.maps import load_scene  # noqa: E402

DEFAULT_CAMERAS = (0, 1)
LARGE_CAMERAS = (2,)  # D 33-100: Phase 6, kept apart from the data B trains on


def output_folder(camera: int, out: Path | None, tiled: bool = False) -> Path:
    """Where the runs of a camera go: ``out`` if given, otherwise by the kind of camera and mode."""
    if out is not None:
        return out
    if tiled:
        if camera in LARGE_CAMERAS:
            raise ValueError("tiled runs are collected for cameras 0-1 only")
        return REPO_ROOT / "data" / "collect_tiled"
    return REPO_ROOT / "data" / ("collect_large" if camera in LARGE_CAMERAS else "collect_wide")


def make_renderer(steps: int, tiled: bool = False):
    """f(aif, D, seed) -> (output, info). Loads the model; torch is imported only here."""
    from bokehfid.genfocus_wrapper import load_pipeline, run_bokeh

    pipe = load_pipeline()
    return lambda aif, D, seed: run_bokeh(pipe, aif, D, seed=seed, steps=steps, tiled=tiled,
                                          return_info=True)


def rendered_scenes(root: Path, first: int = 0, count: int | None = None) -> list[str]:
    """Names of the finished scenes with a number in [first, first + count)."""
    names = sorted(meta.parent.name for meta in root.glob("train_*/meta.json"))
    last = float("inf") if count is None else first + count
    return [name for name in names if first <= int(name.removeprefix("train_")) < last]


def make_plan(scenes: list[str], cameras=DEFAULT_CAMERAS) -> list[dict]:
    return [{"run_id": f"{scene}_{k}", "scene": scene, "camera": k,
             "seed": cd.stable_seed(scene, k) % 1000}
            for scene in scenes for k in cameras]


def collect(scene: dict, run: dict, render, tiled: bool = False) -> tuple[np.ndarray, dict, dict]:
    """One run: (output image, arrays for the .npz, entries for the .json).

    ``tiled`` must say how ``render`` runs BokehNet: it is recorded, and tiled runs also store the
    tiles' lowest D.
    """
    aif = scene["aif"]
    camera, signed = cd.camera_maps(scene["depth_planar"], run["scene"], run["camera"])
    D = np.abs(signed)

    out, info = render(aif, D, run["seed"])
    readings, settings = cd.measure_grid(scene["aif_lin"], out)
    arrays = {
        "aif_256": cd.area_average(aif).transpose(2, 0, 1),
        "D_256": cd.area_average(D),
        "D_signed_256": cd.area_average(signed),
        **readings,
        "D_mean_grid": cd.to_grid(D),
        "D_std_grid": cd.grid_std(D),
    }
    if tiled:
        arrays["D_tile_low_256"] = cd.area_average(tiles.tile_lowest(D))
    meta = {**run, "split": scene["meta"]["split"], **camera, "tiled": bool(tiled),
            "image_px": aif.shape[0], **settings, "bokehnet": info}
    return out, arrays, meta


def remeasure(scene: dict, source: Path, run_id: str, tiled: bool = False) -> tuple[dict, dict]:
    """A finished run with new readings: (arrays, entries for the .json).

    BokehNet's output is 8-bit, so the saved PNG is exactly what was measured the first time. The
    map and the camera are copied. The commit that made the output is kept as render_git_commit.
    """
    old = cd.load_sample(source, run_id)
    meta = old.pop("meta")
    if bool(meta.get("tiled", False)) != tiled:
        raise ValueError(f"{run_id} in {source} is {'tiled' if meta.get('tiled') else 'untiled'}; "
                         "--remeasure does not cross modes")
    readings, settings = cd.measure_grid(scene["aif_lin"], load_image_float(source / f"{run_id}.png"))
    return {**old, **readings}, {**meta, **settings, "render_git_commit": meta["git_commit"]}


def save(folder: Path, run_id: str, out, arrays: dict, meta: dict):
    """``out`` is the output image, or the path of a PNG to copy."""
    folder.mkdir(parents=True, exist_ok=True)
    if isinstance(out, Path):
        shutil.copyfile(out, folder / f"{run_id}.png")
    else:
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
    parser.add_argument("--cameras", type=int, nargs="+", default=DEFAULT_CAMERAS,
                        choices=sorted(cd.CAMERA_D_RANGES), help="which cameras (default: 0 1)")
    parser.add_argument("--remeasure", action="store_true",
                        help="measure the finished runs of --source again, without BokehNet")
    parser.add_argument("--source", type=Path, default=REPO_ROOT / "data" / "collect",
                        help="where --remeasure reads")
    parser.add_argument("--out", type=Path, help="one folder for every run (default: "
                        "data/collect_wide for cameras 0-1, data/collect_large for camera 2, "
                        "data/collect_tiled with --tiled)")
    parser.add_argument("--tiled", action="store_true",
                        help="run BokehNet tiled (cameras 0-1), into data/collect_tiled")
    args = parser.parse_args(argv)
    if args.tiled and any(k in LARGE_CAMERAS for k in args.cameras):
        parser.error("tiled runs are collected for cameras 0-1 only")

    def folder_of(camera):
        return output_folder(camera, args.out, args.tiled)

    if args.remeasure and any(folder_of(k).resolve() == args.source.resolve()
                              for k in args.cameras):
        parser.error("--remeasure must not write over its own source")

    scenes = rendered_scenes(args.scene_root, args.first, args.count)
    if not scenes:
        sys.exit(f"no rendered scenes in {args.scene_root} for these numbers")
    plan = make_plan(scenes, args.cameras)
    if args.remeasure:
        available = [run for run in plan if (args.source / f"{run['run_id']}.json").is_file()]
        print(f"{len(plan) - len(available)} of {len(plan)} runs are not in {args.source}")
        plan = available

    def done(run):
        return (folder_of(run["camera"]) / f"{run['run_id']}.json").is_file()

    todo = [run for run in plan if not done(run)][:args.limit]
    print(f"{len(scenes)} scenes, {len(plan)} runs: {sum(map(done, plan))} done, "
          f"{len(todo)} to run now", flush=True)
    if args.dry_run:
        for run in plan:
            print(f"  {'done' if done(run) else 'todo'}  {run['run_id']}  seed {run['seed']}")
        return
    if not todo:
        return

    render = None if args.remeasure else make_renderer(args.steps, args.tiled)
    failed, seconds, scene, start = [], [], None, time.perf_counter()
    for number, run in enumerate(todo, 1):
        t0 = time.perf_counter()
        try:
            if scene is None or scene["dir"].name != run["scene"]:
                scene = load_scene(args.scene_root / run["scene"], with_depth=not args.remeasure)
            if args.remeasure:
                out = args.source / f"{run['run_id']}.png"
                arrays, meta = remeasure(scene, args.source, run["run_id"], args.tiled)
            else:
                out, arrays, meta = collect(scene, run, render, args.tiled)
                meta["steps"] = args.steps
            save(folder_of(run["camera"]), run["run_id"], out, arrays, meta)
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
          + (f", {np.mean(seconds):.0f} s per run" if seconds else "")
          + (f"; FAILED: {', '.join(failed)}" if failed else ""))

    for folder in sorted({folder_of(run["camera"]) for run in plan}):
        totals = {"train": [0, 0], "val": [0, 0]}
        for path in sorted(folder.glob("train_*.json")):
            sample = cd.load_sample(folder, path.stem)
            totals[sample["meta"]["split"]][0] += 1
            totals[sample["meta"]["split"]][1] += int(cd.sample_masks(sample)[1].sum())
        for split, (runs, patches) in totals.items():
            print(f"collected so far in {folder.name}, {split}: {runs} runs, {patches} valid patches")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
