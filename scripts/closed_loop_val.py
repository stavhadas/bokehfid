"""Closed loop on the validation scenes, untiled: Phase 3 Step 6 (card A vs refitted A) and Phase 4 Step 7 (B).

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

Phase 4 Step 7 adds a method B: the network of --b-checkpoint (correct_B), on the same runs, seed and
wanted map, so it is scored against A_train on the same patches:
    python scripts/closed_loop_val.py --methods B --out runs/phase4/val_loop --count 1
(normally through jobs/phase4_closed_loop.sh). Its checkpoint must rest on the A_train curve. Its .npz
also holds D_A_256, A_train's map for the same r*, to see how far B moved the map.

Method B_fwd is B's second form, a forward model inverted at use time (correct_B_forward), from a
checkpoint of train_correction.py --kind forward:
    python scripts/closed_loop_val.py --methods B_fwd --b-checkpoint runs/phase4/train/fwd_s0/best.pt \
        --out runs/phase4/val_loop_fwd --count 1
(normally through jobs/phase4_forward_loop.sh). Its JSON records how the inversion went.

--tiled runs the same loop with tiled BokehNet (the upstream default), on the tiled collection
data/collect_tiled. "none" is the collected tiled run. Methods: A_tile, the tile-aware A (Phase 3's tile
model, reports/response/tile_model.json, started from the tiled card curve), which is B's base and the
A to beat; A_card, the tiled card-curve A; and B_fwd, the tiled forward model built on that tile model
(train_correction.py --kind forward --data data/collect_tiled). Output: runs/phase4/val_loop_tiled.
Normally through jobs/phase4_tiled_loop.sh. The inverse B is untiled only.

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
from bokehfid.correction import (  # noqa: E402
    TileModel, correct_A, correct_A_tile_aware, correct_B, correct_B_forward, correct_none,
)
from bokehfid.io import save_png, save_run_meta  # noqa: E402
from bokehfid.maps import load_scene  # noqa: E402
from bokehfid.response import ResponseCurve  # noqa: E402

CURVES = {"A_card": REPO_ROOT / "reports/response/response_texture_untiled_c.json",
          "A_train": REPO_ROOT / "reports/response/response_texture_untiled_train_c.json"}
TILED_CURVES = {"A_card": REPO_ROOT / "reports/response/response_texture_c.json"}
TILE_MODEL = REPO_ROOT / "reports/response/tile_model.json"
TILED_METHODS = ("A_card", "A_tile", "B_fwd")


def load_curve(path, tiled: bool = False) -> ResponseCurve:
    curve = ResponseCurve.from_json(path)
    if curve.option != "c" or curve.meta.get("tiled") is not tiled:
        raise ValueError(f"{path}: need option c measured {'with' if tiled else 'without'} tiles")
    return curve


def make_renderer(steps: int, tiled: bool = False):
    """f(aif, D, seed) -> (output, info). Loads the model; torch is imported only here."""
    from bokehfid.genfocus_wrapper import load_pipeline, run_bokeh

    pipe = load_pipeline()
    return lambda aif, D, seed: run_bokeh(pipe, aif, D, seed=seed, steps=steps, tiled=tiled,
                                          return_info=True)


def val_runs(collected: Path) -> list[dict]:
    """The collected validation runs of cameras 0-1 (their JSON), in order."""
    runs = []
    for path in sorted(collected.glob("train_*.json")):
        meta = json.loads(path.read_text(encoding="utf-8"))
        if meta["split"] == "val" and meta["camera"] < 2:
            runs.append(meta)
    return runs


B_CHECKPOINT = REPO_ROOT / "runs/phase4/train/tv0_s0/best.pt"
B_METHODS = ("B", "B_fwd")  # the first B (inverse) and its second form (forward model)


def load_b(path: Path, curve: ResponseCurve, method: str = "B",
           tile_model: TileModel | None = None):
    """(network, saved dict) of Correction B. It must rest on the same curve as A (A_train untiled,
    the tiled card curve and ``tile_model`` tiled)."""
    tiled = tile_model is not None
    if method == "B_fwd":
        from bokehfid.forward_net import load_checkpoint

        model, saved = load_checkpoint(path)
        if saved["tiled"] != tiled:
            raise ValueError(f"{path} is a {'tiled' if saved['tiled'] else 'untiled'} forward model; "
                             f"this loop is {'tiled' if tiled else 'untiled'}")
        if tiled and saved["tile_model"] != tile_model.to_dict():
            raise ValueError(f"{path} was trained on another tile model than the one A uses")
    else:
        from bokehfid.correction_net import load_checkpoint

        model, saved = load_checkpoint(path)
    if saved["curve"] != vars(curve):
        raise ValueError(f"{path} was trained on another curve than A_train ({CURVES['A_train']}); "
                         "B and A would not rest on the same g")
    return model, saved


def make_plan(runs: list[dict], count: int | None, check_none: bool,
              methods: list[str] | None = None) -> list[dict]:
    scenes = list(dict.fromkeys(run["scene"] for run in runs))[:count]
    methods = (["none"] if check_none else []) + (methods or list(CURVES))
    return [{"run_id": f"{run['run_id']}_{method}", "source": run["run_id"], "method": method,
             "scene": run["scene"], "camera": run["camera"], "seed": run["seed"]}
            for run in runs if run["scene"] in scenes for method in methods]


def one_run(scene: dict, run: dict, source: dict, curves: dict, render, b=None, tile_model=None):
    """(output, arrays, meta) of one corrected run. ``b`` is (network, saved dict) for B or B_fwd.

    ``tile_model`` makes it a tiled run: ``curves`` is then {"A_card": the tiled card curve}.
    """
    tiled = tile_model is not None
    base = "A_card" if tiled else "A_train"  # the curve B rests on
    paths = TILED_CURVES if tiled else CURVES
    camera, signed = cd.camera_maps(scene["depth_planar"], run["scene"], run["camera"])
    if not np.isclose(camera["K"], source["K"], rtol=1e-6):
        raise ValueError(f"{run['source']}: camera K {camera['K']} differs from the collected "
                         f"{source['K']}; the map would not be the same")
    wanted = np.abs(signed)
    r_star = 2 * wanted
    method = run["method"]
    if method == "B":
        model, saved = b
        D = correct_B(model, r_star, scene["aif"], curves["A_train"], saved["r_max"])
    elif method == "B_fwd":
        model, saved = b
        D, inversion = correct_B_forward(model, r_star, scene["aif"], curves[base], saved["r_max"])
    elif method == "A_tile":
        D, tile_info = correct_A_tile_aware(r_star, tile_model, curves["A_card"])
    elif method == "none":
        D = correct_none(r_star)
    else:
        D = correct_A(r_star, curves[method])
    out, info = render(scene["aif"], D, run["seed"])
    readings, settings = cd.measure_grid(scene["aif_lin"], out)
    arrays = {"aif_256": cd.area_average(scene["aif"]).transpose(2, 0, 1),
              "D_256": cd.area_average(D), "D_signed_256": cd.area_average(signed), **readings,
              "D_mean_grid": cd.to_grid(wanted), "D_std_grid": cd.grid_std(wanted),
              "D_asked_grid": cd.to_grid(D)}
    curve_name = base if method in B_METHODS or method == "A_tile" else method
    meta = {**run, "split": "val", **camera, "tiled": tiled, "image_px": scene["aif"].shape[0],
            **settings, "bokehnet": info,
            "curve": None if method == "none" else str(paths[curve_name].relative_to(REPO_ROOT)),
            "curve_meta": None if method == "none" else curves[curve_name].meta}
    if method in B_METHODS:
        # The map B started from: A, or tiled the tile-aware A (the inversion already built it).
        D_A = inversion["D_A"] if tiled else correct_A(r_star, curves["A_train"])
        arrays["D_A_256"] = cd.area_average(D_A)
        meta[method] = {key: saved[key] for key in ("epoch", "lam_tv", "r_max")}
    if method == "B_fwd":
        meta["inversion"] = {key: inversion[key] for key in ("rounds", "settled", "at_cap")}
        if tiled:
            meta["inversion"]["A_settled"] = inversion["A_info"]["settled"]
    if tiled and method != "none":
        meta["tile_model"] = str(TILE_MODEL.relative_to(REPO_ROOT))
    if method == "A_tile":
        meta["tile_aware"] = {key: tile_info[key] for key in ("iters", "settled")}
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
    parser.add_argument("--methods", nargs="+", choices=[*CURVES, "A_tile", *B_METHODS],
                        help="what to run (default: the A curves, tiled: A_tile; B is Phase 4 "
                        "Step 7, B_fwd its second form)")
    parser.add_argument("--tiled", action="store_true",
                        help="tiled BokehNet, on data/collect_tiled (methods A_card, A_tile, B_fwd)")
    parser.add_argument("--tile-model", type=Path, default=TILE_MODEL, help="with --tiled")
    parser.add_argument("--b-checkpoint", type=Path,
                        help="Correction B, from scripts/train_correction.py (default: "
                        "runs/phase4/train/tv0_s0/best.pt, tiled fwd_tiled_s0)")
    parser.add_argument("--scene-root", type=Path, default=REPO_ROOT / "data/scenes/train")
    parser.add_argument("--collected", type=Path,
                        help="default: data/collect_wide, tiled data/collect_tiled")
    parser.add_argument("--out", type=Path,
                        help="default: runs/phase3/val_loop, tiled runs/phase4/val_loop_tiled")
    args = parser.parse_args(argv)
    tiled = args.tiled
    if tiled:
        if set(args.methods or ["A_tile"]) - set(TILED_METHODS):
            parser.error(f"tiled runs support only {', '.join(TILED_METHODS)}")
        args.methods = args.methods or ["A_tile"]
    elif "A_tile" in (args.methods or []):
        parser.error("A_tile is a tiled method: add --tiled")
    args.collected = args.collected or REPO_ROOT / "data" / ("collect_tiled" if tiled else "collect_wide")
    args.out = args.out or (REPO_ROOT / "runs/phase4/val_loop_tiled" if tiled
                            else REPO_ROOT / "runs/phase3/val_loop")
    args.b_checkpoint = args.b_checkpoint or (REPO_ROOT / "runs/phase4/train/fwd_tiled_s0/best.pt"
                                              if tiled else B_CHECKPOINT)

    sources = {run["run_id"]: run for run in val_runs(args.collected)}
    if not sources:
        sys.exit(f"no validation runs in {args.collected}")
    plan = make_plan(list(sources.values()), args.count, args.check_none, args.methods)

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
    # Curves and models are loaded before the slow model load.
    paths = TILED_CURVES if tiled else CURVES
    curves = {name: load_curve(path, tiled) for name, path in paths.items()}
    tile_model = TileModel.from_json(args.tile_model) if tiled else None
    wanted_b = sorted({r["method"] for r in todo} & set(B_METHODS))
    if len(wanted_b) > 1:
        sys.exit("run B and B_fwd separately: each needs its own --b-checkpoint and --out")
    b = (load_b(args.b_checkpoint, curves["A_card" if tiled else "A_train"], wanted_b[0], tile_model)
         if wanted_b else None)
    render = make_renderer(args.steps, tiled)

    failed, seconds, scene, start = [], [], None, time.perf_counter()
    for number, run in enumerate(todo, 1):
        t0 = time.perf_counter()
        try:
            if scene is None or scene["dir"].name != run["scene"]:
                scene = load_scene(args.scene_root / run["scene"])
            out, arrays, meta = one_run(scene, run, sources[run["source"]], curves, render, b,
                                        tile_model)
            meta["steps"] = args.steps
            if b:
                meta["b_checkpoint"] = str(args.b_checkpoint)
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
        if run["method"] in B_METHODS:
            moved = np.abs(arrays["D_256"] - arrays["D_A_256"])
            print(f"   {run['method']} moved D away from A by {moved.mean():.2f} on average, by "
                  f"more than 1 on {(moved > 1).mean():.0%} of the map", flush=True)
        if run["method"] == "B_fwd":
            inv = meta["inversion"]
            print(f"   inversion: {inv['rounds']} rounds, {'settled' if inv['settled'] else 'NOT settled'}"
                  f", {inv['at_cap']:.0%} of the map at the cap", flush=True)
        if run["method"] == "A_tile":
            aware = meta["tile_aware"]
            print(f"   tile-aware A: {aware['iters']} rounds, "
                  f"{'settled' if aware['settled'] else 'NOT settled'}", flush=True)
    print(f"\n{len(todo) - len(failed)} of {len(todo)} runs done in "
          f"{(time.perf_counter() - start) / 60:.0f} min"
          + (f"; FAILED: {', '.join(failed)}" if failed else ""))
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
