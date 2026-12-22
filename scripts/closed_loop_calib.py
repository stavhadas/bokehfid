"""Phase 3 Step 4: the closed loop on all calibration scenes. Resumable, one model load.

Needs a GPU and an EXR-capable OpenCV. Run from the repo root, normally through
jobs/phase3_untiled.sh:
    python scripts/closed_loop_calib.py --dry-run      # list the runs
    python scripts/closed_loop_calib.py                # run everything that is not done yet
Parts, all with seed 0:
    loop       4 texture scenes x 6 lens settings x {none, A}, untiled (48 runs)
    points     points_00 at f1.5_N1.8 x {none, A}, untiled (2 runs): can A make lights blur?
    tiled_ref  4 texture scenes x 6 lens settings, no correction, tiled (24 runs): what Genfocus
               does by default, called method "none_tiled"
    tiled_A    (Step 7, only with --only tiled_A) 4 texture scenes x 6 lens settings x
               {A_tiled, A_anchor, A_tileaware}, tiled (72 runs); needs --anchor-px and the tile model
Correction A uses the untiled curve, option c (runs/phase3/response/, from analyze_response.py
--untiled). A curve measured with tiles is refused there. The tiled methods use the tiled card curve
(reports/response/response_texture_c.json): A_tiled inverts it, A_anchor adds a sharp window of
--anchor-px to every tile, A_tileaware adds the tile model (scripts/fit_tile_model.py).
--scene limits the plan to some scenes, for one scene first.

Writes runs/phase3/closed_loop/<run_id>/: output.png, rows.csv and run.json, written last, which
marks the run as done. After each run runs/phase3/closed_loop.csv is rebuilt: one row per patch or
sphere, with r empty where it could not be measured. scripts/analyze_closed_loop.py reads it.
"""
import argparse
import csv
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from bokehfid.closed_loop import (  # noqa: E402
    LOOP_COLUMNS, measure_planes, plane_patches, plane_table,
)
from bokehfid.correction import (  # noqa: E402
    TileModel, correct_A, correct_A_anchor, correct_A_tile_aware, correct_none,
)
from bokehfid.io import load_exr, save_png, save_run_meta, srgb_to_linear  # noqa: E402
from bokehfid.maps import load_scene, physical_r_star  # noqa: E402
from bokehfid.measure import measure_disc  # noqa: E402
from bokehfid.response import ResponseCurve  # noqa: E402
from bokehfid.validation import WINDOW_PX  # noqa: E402

SCENE_ROOT = REPO_ROOT / "data" / "scenes" / "calib"
TEXTURE_SCENES = ("texture_00", "texture_01", "texture_02", "texture_03")
POINT_SCENE, POINT_CONFIG = "points_00", "f1.5_N1.8"
PARTS = ("loop", "points", "tiled_ref", "tiled_A")
TILED_A_METHODS = ("A_tiled", "A_anchor", "A_tileaware")
SEED = 0


def make_plan(metas: dict) -> list[dict]:
    """Every run, in order. ``metas``: scene name -> meta.json."""
    plan = []

    def add(part, scene, config, method, tiled):
        plan.append({"run_id": f"{scene}_{config}_{method}_s{SEED}", "part": part, "scene": scene,
                     "config": config, "method": method, "tiled": tiled})

    textures = [name for name, meta in metas.items() if meta["kind"] == "texture"]
    for scene in textures:
        for config in metas[scene]["configs"]:
            for method in ("none", "A"):
                add("loop", scene, config["name"], method, False)
    if POINT_SCENE in metas:
        for method in ("none", "A"):
            add("points", POINT_SCENE, POINT_CONFIG, method, False)
    for scene in textures:
        for config in metas[scene]["configs"]:
            add("tiled_ref", scene, config["name"], "none_tiled", True)
    for scene in textures:
        for config in metas[scene]["configs"]:
            for method in TILED_A_METHODS:
                add("tiled_A", scene, config["name"], method, True)
    return plan


def load_curve(path, tiled: bool = False) -> ResponseCurve:
    curve = ResponseCurve.from_json(path)
    if curve.option != "c" or curve.meta.get("tiled") is not tiled:
        raise ValueError(f"{path}: need option c measured {'with' if tiled else 'without'} tiles, "
                         f"got option {curve.option}, tiled = {curve.meta.get('tiled')}")
    return curve


def make_map(method: str, r_star, curves: dict, anchor_px=None, tile_model=None):
    """The defocus map for one method: (D, info). ``info`` is {} or what the method reports
    (anchor windows, tile-aware iterations); an array in it is a mask, kept apart from the json."""
    if method == "A":
        return correct_A(r_star, curves["untiled"]), {}
    if method == "A_tiled":
        return correct_A(r_star, curves["tiled"]), {}
    if method == "A_anchor":
        return correct_A_anchor(r_star, curves["tiled"], anchor_px)
    if method == "A_tileaware":
        return correct_A_tile_aware(r_star, tile_model, curves["tiled"])
    return correct_none(r_star), {}


def make_renderer(steps: int):
    """f(aif, D, tiled) -> (output, info). Loads the model; torch is imported only here."""
    from bokehfid.genfocus_wrapper import load_pipeline, run_bokeh

    pipe = load_pipeline()
    return lambda aif, D, tiled: run_bokeh(pipe, aif, D, seed=SEED, steps=steps, tiled=tiled,
                                           return_info=True)


class Scene:
    """One loaded scene. Blender's renders are measured once, for all lens settings together."""

    def __init__(self, folder):
        self.data = load_scene(folder)
        self.meta = self.data["meta"]
        self.configs = {config["name"]: config for config in self.meta["configs"]}
        self._gt = None

    def gt_blur(self, config: str) -> dict:
        """Object/patch key -> blur in Blender's render (None if not measurable)."""
        if self.meta["kind"] == "points":
            return disc_readings(self.data["gt"](config), self.meta)
        if self._gt is None:
            images = {name: self.data["gt"](name) for name in self.configs}
            readings = measure_planes(load_exr(self.data["dir"] / "aif.exr"), images,
                                      plane_patches(self.meta))
            self._gt = {name: {} for name in self.configs}
            for r in readings:
                self._gt[r["image"]][(r["plane"], r["box"])] = r["r"] if r["used"] else None
        return self._gt[config]


def disc_readings(image_lin, meta) -> dict:
    """Sphere id -> disc diameter, None where no disc can be measured (sharp window, erased...)."""
    readings = {}
    for sphere in meta["spheres"]:
        try:
            diameter = measure_disc(image_lin, sphere["center_px"], WINDOW_PX)["diameter_px"]
        except ValueError:
            diameter = 0
        readings[sphere["id"]] = float(diameter) if diameter > 0 else None
    return readings


def measure_run(scene: Scene, run: dict, r_star, D, out) -> list[dict]:
    """The run's rows of closed_loop.csv (LOOP_COLUMNS)."""
    meta, config = scene.meta, scene.configs[run["config"]]
    gt, out_lin = scene.gt_blur(run["config"]), srgb_to_linear(out)
    base = {"scene": run["scene"], "kind": meta["kind"], "config": run["config"],
            "method": run["method"]}

    def side(depth):
        return "front" if depth < config["focus_m"] else "behind"

    rows = []
    if meta["kind"] == "points":
        for sphere_id, r in disc_readings(out_lin, meta).items():
            sphere = next(s for s in meta["spheres"] if s["id"] == sphere_id)
            x, y = (int(v) for v in sphere["center_px"])
            rows.append({**base, "object": f"sphere_{sphere_id}", "depth": sphere["depth_m"],
                         "side": side(sphere["depth_m"]), "r_star": float(r_star[y, x]),
                         "D": float(D[y, x]), "r": r, "r_gt": gt[sphere_id]})
        return rows
    depths = {plane["id"]: plane["depth_m"] for plane in meta["planes"]}
    for reading in measure_planes(scene.data["aif_lin"], {"out": out_lin}, plane_patches(meta)):
        x0, y0, x1, y1 = reading["box"]
        middle = (y0 + y1) // 2, (x0 + x1) // 2
        plane = reading["plane"]
        rows.append({**base, "object": f"plane_{plane}", "patch_x": x0, "patch_y": y0,
                     "depth": depths[plane], "side": side(depths[plane]),
                     "r_star": float(r_star[middle]), "D": float(D[middle]),
                     "r": reading["r"] if reading["used"] else None,
                     "r_gt": gt[(plane, reading["box"])], "confidence": reading["confidence"]})
    return rows


def write_rows(path, rows):
    tmp = Path(path).with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=LOOP_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def collect(plan, loop_dir, out_csv) -> int:
    rows = []
    for run in plan:
        if (loop_dir / run["run_id"] / "run.json").is_file():
            with (loop_dir / run["run_id"] / "rows.csv").open(newline="", encoding="utf-8") as f:
                rows += list(csv.DictReader(f))
    write_rows(out_csv, rows)
    return len(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true", help="list the runs, run nothing")
    parser.add_argument("--only", choices=PARTS, action="append", help="only these parts")
    parser.add_argument("--limit", type=int, help="stop after this many new runs")
    parser.add_argument("--steps", type=int, default=28)
    parser.add_argument("--scene-root", type=Path, default=SCENE_ROOT)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "runs" / "phase3")
    parser.add_argument("--curve", type=Path, help="default: "
                        "<out>/response/response_texture_untiled_c.json")
    parser.add_argument("--tiled-curve", type=Path, default=REPO_ROOT / "reports" / "response"
                        / "response_texture_c.json", help="the tiled card curve (tiled_A part)")
    parser.add_argument("--tile-model", type=Path, help="default: <out>/response/tile_model.json")
    parser.add_argument("--anchor-px", type=int, help="size of the sharp windows of A_anchor")
    parser.add_argument("--scene", action="append", help="only these scenes (repeatable)")
    args = parser.parse_args(argv)
    curve_path = args.curve or args.out / "response" / "response_texture_untiled_c.json"
    tile_model_path = args.tile_model or args.out / "response" / "tile_model.json"
    loop_dir, out_csv = args.out / "closed_loop", args.out / "closed_loop.csv"

    metas = {}
    for name in (*TEXTURE_SCENES, POINT_SCENE):
        path = args.scene_root / name / "meta.json"
        if not path.is_file():
            sys.exit(f"missing scene {path.parent}")
        metas[name] = json.loads(path.read_text(encoding="utf-8"))
    plan = make_plan(metas)
    # The Step 7 runs are asked for by name: the untiled job must not queue them by accident.
    chosen = [run for run in plan if (run["part"] in args.only if args.only
                                      else run["part"] != "tiled_A")
              and (not args.scene or run["scene"] in args.scene)]

    def done(run):
        return (loop_dir / run["run_id"] / "run.json").is_file()

    todo = [run for run in chosen if not done(run)][:args.limit]
    print(f"plan: {len(chosen)} runs, {sum(map(done, chosen))} done, {len(todo)} to run now",
          flush=True)
    if args.dry_run:
        for run in chosen:
            print(f"  {'done' if done(run) else 'todo'}  {run['part']:9s}  {run['run_id']}")
        return
    if not todo:
        return
    methods = {run["method"] for run in todo}
    curves, tile_model = {}, None   # loaded before the slow model load
    if methods & {"A"}:
        curves["untiled"] = load_curve(curve_path)
    if methods & set(TILED_A_METHODS):
        curves["tiled"] = load_curve(args.tiled_curve, tiled=True)
    if "A_anchor" in methods and not args.anchor_px:
        sys.exit("A_anchor runs need --anchor-px (the size chosen by the anchor test)")
    if "A_tileaware" in methods:
        tile_model = TileModel.from_json(tile_model_path)

    render = make_renderer(args.steps)
    failed, seconds, scene, start = [], [], None, time.perf_counter()
    for k, run in enumerate(todo, 1):
        t0 = time.perf_counter()
        try:
            if scene is None or scene.data["dir"].name != run["scene"]:
                scene = Scene(args.scene_root / run["scene"])
            config = scene.configs[run["config"]]
            r_star = physical_r_star(scene.data["depth_planar"], config["focus_m"], config["N"],
                                     scene.data["cam"])
            D, info_map = make_map(run["method"], r_star, curves, args.anchor_px, tile_model)
            if scene.meta["kind"] == "texture":
                plane_table(scene.meta, config, scene.data["cam"], r_star, {}, [])  # map fits?
            out, info = render(scene.data["aif"], D, run["tiled"])
            run_dir = loop_dir / run["run_id"]
            run_dir.mkdir(parents=True, exist_ok=True)
            save_png(run_dir / "output.png", out)
            if run["part"] == "tiled_A":   # what was asked for, and where the windows are
                mask = info_map.get("mask")
                np.savez_compressed(run_dir / "maps.npz", D=D,
                                    **({"anchor_mask": mask} if mask is not None else {}))
            rows = measure_run(scene, run, r_star, D, out)
            write_rows(run_dir / "rows.csv", rows)
            used = {"A": curve_path, "A_tiled": args.tiled_curve, "A_anchor": args.tiled_curve,
                    "A_tileaware": args.tiled_curve}.get(run["method"])
            save_run_meta(run_dir / "run.json", {
                **run, "seed": SEED, "steps": args.steps, "lens": config, "curve": used,
                "anchor_px": args.anchor_px if run["method"] == "A_anchor" else None,
                "tile_model": tile_model_path if run["method"] == "A_tileaware" else None,
                "map_info": {k: v for k, v in info_map.items() if k != "mask"}, **info})
        except Exception:  # one bad run should not stop the others
            traceback.print_exc()
            failed.append(run["run_id"])
            continue
        seconds.append(time.perf_counter() - t0)
        total = collect(plan, loop_dir, out_csv)
        measured = sum(row["r"] is not None for row in rows)
        left = (len(todo) - k) * float(np.mean(seconds)) / 60
        print(f"[{k}/{len(todo)}] {run['run_id']}: {measured}/{len(rows)} measured, "
              f"{seconds[-1]:.0f} s; {total} rows; about {left:.0f} min left", flush=True)
    print(f"\n{len(todo) - len(failed)} of {len(todo)} runs done in "
          f"{(time.perf_counter() - start) / 60:.0f} min"
          + (f"; FAILED: {', '.join(failed)}" if failed else ""))
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
