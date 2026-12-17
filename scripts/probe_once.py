"""Phase 2 Step 3: one probe run on one scene, measured and printed, before any sweep.

Needs a GPU. Examples:
    python scripts/probe_once.py --scene data/scenes/calib/card_00 --seed 0 --map grid
    python scripts/probe_once.py --scene data/scenes/calib/points_00 --seed 0 --map voronoi
    python scripts/probe_once.py --scene data/scenes/calib/card_01 --seed 0 --map const --level 65
Several runs in one job, loading the model once (shuffle 0):
    python scripts/probe_once.py --seed 0 --run data/scenes/calib/card_00:grid \
        --run data/scenes/calib/card_00:const:40 --run data/scenes/calib/points_00:voronoi
--shuffle (0 or 1) picks the level assignment; --seed only seeds BokehNet's noise, so the seeds
of one shuffle repeat the same map. Writes runs/phase2/once/<run>/:
    sheet.png       overview: input, depth, map, output, overlay, r against D
    input.png       the all-in-focus image BokehNet got
    depth.png       the scene's depth (not used in probe mode; needs an EXR-capable OpenCV)
    map.png         the probe map, requested D per pixel
    output.png      BokehNet's output
    overlay.png     the output with "requested D / measured r" on each region
    r_vs_D.png      measured r against D, with the r = D and r = 2D lines
    regions.png     close-ups of every measured region (boards: the disc and its 50% contour;
                    cards: input | output of each inner box)
    profiles.png    boards: mean radial brightness profile per level (disc or blob?)
    error_curves.png  cards: the ruler's error curve for each cell
    samples.csv, run.json
"""

import argparse
import csv
import io as stringio
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from bokehfid import probe_plots  # noqa: E402
from bokehfid.io import (  # noqa: E402
    load_depth,
    load_image_float,
    save_png,
    save_run_meta,
    srgb_to_linear,
)
from bokehfid.maps import overlay_numbers  # noqa: E402
from bokehfid.probe import (  # noqa: E402
    COLUMNS,
    MAP_TYPES,
    build_probe,
    check_not_test,
    measure_probe,
    parse_run_spec,
    region_marks,
)

MAX_LEVEL = 100


def save_figure(figure, path: Path, dpi=110):
    figure.savefig(path, dpi=dpi)
    plt.close(figure)


def save_map_figure(path: Path, probe_map, title: str):
    """The map in Genfocus units, viridis on a fixed 0-100 range, with a colourbar."""
    figure, axis = plt.subplots(figsize=(7, 6))
    image = axis.imshow(probe_map, cmap="viridis", vmin=0, vmax=MAX_LEVEL, interpolation="nearest")
    figure.colorbar(image, ax=axis, label="requested D (Genfocus units)")
    axis.set_title(title)
    axis.set_axis_off()
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


def csv_text(rows) -> str:
    def fmt(value):
        return f"{value:.3f}" if isinstance(value, float) else ("" if value is None else value)

    buffer = stringio.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows({key: fmt(value) for key, value in row.items()} for row in rows)
    return buffer.getvalue()


def prepare(scene, map_type, level, shuffle, seed, out_root) -> dict:
    """Everything a run needs before the model: scene, probe map, AIF, output folder."""
    scene_dir = check_not_test(scene)
    meta = json.loads((scene_dir / "meta.json").read_text(encoding="utf-8"))
    probe = build_probe(meta, map_type, shuffle=shuffle, level=level)
    name = f"{scene_dir.name}_{map_type}"
    name += f"_L{level:g}" if map_type == "const" else f"_sh{shuffle}"
    # The 8-bit sRGB image BokehNet gets. Its linear copy is the sharp reference, so both sides
    # of the measurement start from the same pixels.
    aif = load_image_float(scene_dir / "aif.png")
    return {"scene_dir": scene_dir, "probe": probe, "name": name, "aif": aif,
            "map_type": map_type, "level": level, "shuffle": shuffle, "seed": seed,
            "out_dir": out_root / f"{name}_s{seed}"}


def run_one(pipe, run: dict, steps: int):
    """Run BokehNet on one prepared probe, measure it and save every output."""
    from bokehfid.genfocus_wrapper import run_bokeh

    scene_dir, probe, name, aif = run["scene_dir"], run["probe"], run["name"], run["aif"]
    out_dir = run["out_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== {name}: {len(probe['regions'])} regions, levels "
          f"{sorted({reg['D'] for reg in probe['regions']})}", flush=True)
    out, info = run_bokeh(pipe, aif, probe["map"], seed=run["seed"], steps=steps, tiled=True,
                          return_info=True)
    save_png(out_dir / "output.png", out)

    aif_lin, out_lin = srgb_to_linear(aif), srgb_to_linear(out)
    rows, details = measure_probe(aif_lin, out_lin, probe, details=True)

    try:
        depth = load_depth(scene_dir)
    except (OSError, KeyError, ValueError) as error:
        print(f"no depth figure: {error}")
        depth = None
    save_png(out_dir / "input.png", aif)
    save_map_figure(out_dir / "map.png", probe["map"], f"{name}: requested D")
    overlay = overlay_numbers(out, region_marks(probe), [row["D"] for row in rows],
                              [row["r"] for row in rows]) / 255.0
    save_png(out_dir / "overlay.png", overlay)
    if depth is not None:
        save_figure(probe_plots.depth_figure(depth, scene_dir.name), out_dir / "depth.png")
    save_figure(probe_plots.sheet_figure(aif, depth, probe["map"], out, overlay, rows,
                                         probe["kind"], name), out_dir / "sheet.png", dpi=90)
    save_figure(probe_plots.r_vs_d_figure(rows, probe["kind"], name), out_dir / "r_vs_D.png")
    if probe["kind"] == "points":
        save_figure(probe_plots.point_regions_figure(out_lin, rows, details, name),
                    out_dir / "regions.png")
        save_figure(probe_plots.point_profiles_figure(out_lin, rows, details, name),
                    out_dir / "profiles.png")
    else:
        save_figure(probe_plots.card_regions_figure(aif, out, rows, probe, name),
                    out_dir / "regions.png")
        save_figure(probe_plots.card_error_figure(rows, details, name),
                    out_dir / "error_curves.png")
    text = csv_text(rows)
    (out_dir / "samples.csv").write_text(text, encoding="utf-8")
    save_run_meta(out_dir / "run.json", {
        "scene": scene_dir.name,
        "kind": probe["kind"],
        "map_type": run["map_type"],
        "level": run["level"],
        "shuffle": run["shuffle"],
        "seed": run["seed"],
        "steps": steps,
        "tiled": True,
        "regions": [{"id": reg["id"], "D": reg["D"]} for reg in probe["regions"]],
        **info,
    })

    failed = sum(row["r"] is None for row in rows)
    print(text, end="")
    print(f"\n{len(rows)} regions, {failed} failed. run_bokeh {info['seconds']:.0f} s, "
          f"peak {info['peak_memory_bytes'] / 1024**3:.1f} GiB")
    print(f"wrote {out_dir}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scene", type=Path, help="a calibration scene folder")
    parser.add_argument("--map", choices=MAP_TYPES)
    parser.add_argument("--level", type=float, help="the level of a constant map")
    parser.add_argument("--run", action="append", default=[], metavar="SCENE:MAP[:LEVEL]",
                        help="a run (shuffle 0); repeat for several runs with one model load")
    parser.add_argument("--seed", type=int, default=0, help="BokehNet's noise seed")
    parser.add_argument("--shuffle", type=int, default=0, choices=(0, 1),
                        help="which level assignment of the scene (voronoi and grid)")
    parser.add_argument("--steps", type=int, default=28)
    parser.add_argument("--out-root", type=Path, default=REPO_ROOT / "runs" / "phase2" / "once")
    args = parser.parse_args()

    if args.run:
        if args.scene or args.map or args.level is not None:
            parser.error("use either --run or --scene/--map/--level, not both")
        try:
            specs = [parse_run_spec(spec) for spec in args.run]
        except ValueError as error:
            parser.error(str(error))
    else:
        if not (args.scene and args.map):
            parser.error("give --scene and --map, or one or more --run")
        if (args.map == "const") != (args.level is not None):
            parser.error("--level goes with --map const, and --map const needs it")
        specs = [(str(args.scene), args.map, args.level)]

    # Check every run before the slow model load, so a typo fails at once.
    runs = [prepare(Path(scene), map_type, level, args.shuffle if not args.run else 0,
                    args.seed, args.out_root)
            for scene, map_type, level in specs]

    # Imported here so that --help and argument errors do not wait for torch.
    from bokehfid.genfocus_wrapper import load_pipeline

    pipe = load_pipeline()
    failed = []
    for run in runs:
        try:
            run_one(pipe, run, args.steps)
        except Exception as error:  # one bad run should not lose the others
            print(f"!!! {run['name']} failed: {error!r}", flush=True)
            failed.append(run["name"])
    print(f"\n{len(runs) - len(failed)} of {len(runs)} runs done"
          + (f"; failed: {', '.join(failed)}" if failed else ""))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
