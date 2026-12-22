"""Phase 3 Step 7: fit the tile-aware model, no GPU. Run from the repo root:
    python scripts/fit_tile_model.py

The model says how much blur tiled BokehNet draws for a request D in a tile whose lowest D is L:
one monotone curve per band of q = L / D (tile holds something sharp, in between, nothing sharp),
mixed linearly in q (bokehfid.correction.TileModel). It is fitted on calibration readings only:
  loop   the 24 tiled, uncorrected closed-loop runs (runs/phase3/closed_loop.csv)
  probe  the tiled grid and constant maps of Phase 2, D <= 40 (runs/phase2/samples.csv)
  gap    the 8 constant-map runs of Step 5 (runs/phase3/tiled_gap/)
Every reading's D map is rebuilt exactly (the loop's from each scene's depth, the probes' from
bokehfid.probe.build_probe), so q is the tile minimum of the map BokehNet really got. Sharp readings
stay in: staying sharp when nothing in the tile is sharp is the effect to learn.

It prints a held-out estimate (each calibration scene predicted from the other three plus the probes
and gaps), measured as in reports/experiments/tiled_correction_analysis.md so the numbers compare:
the error left per plane if the model were perfectly inverted. It is an estimate, not the closed-loop
test. Writes runs/phase3/response/tile_model.json and runs/phase3/tile_model.png.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from bokehfid import tiles  # noqa: E402
from bokehfid.correction import Q_CENTRES, Q_EDGES, TileModel, correct_none  # noqa: E402
from bokehfid.response import ResponseCurve, fit_response  # noqa: E402

CONF_MIN = 0.7
PROBE_D_MAX = 40.0
PROBE_WEIGHT = 4.0       # a probe or gap reading counts like four loop patches (as in the tile analysis)
MIN_PATCHES = 30
PLANE = ["scene", "config", "object"]
COLUMNS = ["source", "scene", "config", "object", "D", "r", "r_star", "lowest", "weight"]


def lowest_at(D, xs, ys) -> np.ndarray:
    """The tiles' lowest D at pixel positions, rounded so that rounding noise cannot matter."""
    return np.round(tiles.blend(tiles.lowest_per_tile(D), xs, ys), 9)


def loop_patches(csv_path, load_scene, physical_r_star) -> pd.DataFrame:
    """Tiled, uncorrected patches of the closed loop on the calibration scenes."""
    data = pd.read_csv(csv_path)
    data = data[(data.kind == "texture") & (data.method == "none_tiled")]
    data = data[data.r.notna() & (data.confidence >= CONF_MIN)]
    parts = []
    for scene, rows in data.groupby("scene"):
        loaded = load_scene(scene)
        configs = {c["name"]: c for c in loaded["meta"]["configs"]}
        for config, run in rows.groupby("config"):
            lens = configs[config]
            r_star = physical_r_star(loaded["depth_planar"], lens["focus_m"], lens["N"],
                                     loaded["cam"])
            D = correct_none(r_star)
            parts.append(pd.DataFrame({
                "source": "loop", "scene": scene, "config": config, "object": run.object.to_numpy(),
                "D": run.D.to_numpy(), "r": run.r.to_numpy(), "r_star": run.r_star.to_numpy(),
                "lowest": lowest_at(D, run.patch_x.to_numpy() + 32, run.patch_y.to_numpy() + 32),
                "weight": 1.0}))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=COLUMNS)


def probe_patches(samples_csv, scene_meta, build_probe) -> pd.DataFrame:
    """Tiled grid and constant maps of Phase 2 (cards, D <= 40)."""
    data = pd.read_csv(samples_csv)
    data = data[data.tiled.astype(bool) & data.map_type.isin(["grid", "const"])
                & data.scene.str.startswith("card")]
    data = data[(data.status == "ok") & (data.confidence >= CONF_MIN) & (data.D <= PROBE_D_MAX)
                & data.r.notna()]
    parts = []
    for run_id, run in data.groupby("run_id"):
        first = run.iloc[0]
        level = None if pd.isna(first.level) else float(first.level)
        probe_map = build_probe(scene_meta(first.scene), first.map_type,
                                0 if pd.isna(first.shuffle) else int(first.shuffle), level)["map"]
        parts.append(_probe_rows(run, probe_map, "probe", f"seed{int(first.seed)}", run_id))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=COLUMNS)


def gap_patches(gap_dir, scene_meta, build_probe) -> pd.DataFrame:
    """The constant-map runs of Step 5 (one D everywhere, tiled)."""
    parts = []
    for folder in sorted(Path(gap_dir).glob("*/run.json")):
        meta = json.loads(folder.read_text(encoding="utf-8"))
        run = pd.read_csv(folder.parent / "samples.csv")
        run = run[(run.status == "ok") & (run.confidence >= CONF_MIN) & run.r.notna()]
        probe_map = build_probe(scene_meta(meta["scene"]), meta["map_type"],
                                int(meta.get("shuffle") or 0), meta["level"])["map"]
        parts.append(_probe_rows(run, probe_map, "gap", f"seed{meta['seed']}", folder.parent.name,
                                 meta["scene"]))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=COLUMNS)


def _probe_rows(run, probe_map, source, config, name, scene=None) -> pd.DataFrame:
    return pd.DataFrame({
        "source": source, "scene": scene or run.scene.to_numpy(), "config": config,
        "object": name + ":" + run.region.astype(str).to_numpy(), "D": run.D.to_numpy(),
        "r": run.r.to_numpy(), "r_star": 2.0 * run.D.to_numpy(),
        "lowest": lowest_at(probe_map, run.x.to_numpy(), run.y.to_numpy()), "weight": PROBE_WEIGHT})


def add_ratio(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(q=np.clip(df.lowest / np.maximum(df.D, 1e-3), 0.0, 1.1))


def fit_model(df: pd.DataFrame) -> TileModel:
    """One isotonic curve per band of q, on all readings in the band (sharp ones too)."""
    df = add_ratio(df)
    curves, counts = [], []
    for low, high in zip(Q_EDGES[:-1], Q_EDGES[1:]):
        band = df[(df.q > low) & (df.q <= high)]
        if len(band) < MIN_PATCHES:
            raise ValueError(f"band q in ({low}, {high}] has {len(band)} readings, "
                             f"need {MIN_PATCHES}")
        curves.append(fit_response(band.D, band.r, weights=band.weight, kind="texture",
                                   option="b"))
        counts.append(len(band))
    model = TileModel(curves)
    model.meta = {"n_per_band": counts, "q_edges": list(Q_EDGES), "tiled": True,
                  "sources": df.groupby("source").size().to_dict()}
    return model


def held_out(df: pd.DataFrame) -> dict:
    """Per-plane error (px) if each scene were predicted from the others (leave one scene out).

    Returns {name: Series of plane median errors}, for no correction, a curve of D alone (the best
    case for the plain tiled A) and the tile model. Only the loop's planes are scored.
    """
    from sklearn.isotonic import IsotonicRegression

    df = add_ratio(df)
    loop = df[df.source == "loop"]
    guess = {"from D alone (plain A)": pd.Series(0.0, index=loop.index),
             "from D and the tile's lowest D (model)": pd.Series(0.0, index=loop.index)}
    for scene in loop.scene.unique():
        test = loop[loop.scene == scene]
        train = df[~((df.source == "loop") & (df.scene == scene))]
        alone = IsotonicRegression(out_of_bounds="clip").fit(
            train.D, train.r, sample_weight=train.weight)
        guess["from D alone (plain A)"][test.index] = alone.predict(test.D)
        model = fit_model(train)
        guess["from D and the tile's lowest D (model)"][test.index] = model.predict(test.D, test.q)
    errors = {"no correction": loop.r - loop.r_star}
    errors |= {name: loop.r - g for name, g in guess.items()}
    return {name: loop.assign(e=e).groupby(PLANE).e.median() for name, e in errors.items()}


def draw(model: TileModel, df: pd.DataFrame, card: ResponseCurve, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = add_ratio(df)
    names = ("tile holds something sharp\n(q up to 0.3)", "in between\n(q 0.3 to 0.7)",
             "nothing sharp in the tile\n(q 0.7 to 1.1)")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharex=True, sharey=True, layout="constrained")
    D = np.linspace(0, 40, 200)
    for k, (axis, name) in enumerate(zip(axes, names)):
        band = df[(df.q > Q_EDGES[k]) & (df.q <= Q_EDGES[k + 1])]
        axis.scatter(band.D, band.r, s=8, alpha=0.35, color="#2a78d6", label=f"readings ({len(band)})")
        axis.plot(D, 2 * D, ":", color="#444444", label="r = 2 D")
        axis.plot(D, card.predict(D), "-", color="#8a8984", lw=1.5, label="tiled card curve")
        axis.plot(D, model.band(k, D), "-", color="#e8590c", lw=2.5, label="this band's curve")
        axis.set(title=name, xlabel="requested D (Genfocus units)", xlim=(0, 40), ylim=(0, 100))
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("measured blur r (px)")
    axes[0].legend(frameon=False, loc="upper left")
    fig.suptitle("Tiled BokehNet: blur drawn for a request D, by what the tile also holds")
    fig.savefig(path, dpi=110)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scenes", type=Path, default=REPO_ROOT / "data" / "scenes" / "calib")
    parser.add_argument("--loop-csv", type=Path, default=REPO_ROOT / "runs/phase3/closed_loop.csv")
    parser.add_argument("--samples", type=Path, default=REPO_ROOT / "runs/phase2/samples.csv")
    parser.add_argument("--gap-dir", type=Path, default=REPO_ROOT / "runs/phase3/tiled_gap")
    parser.add_argument("--card", type=Path,
                        default=REPO_ROOT / "reports/response/response_texture_c.json")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "runs/phase3/response/tile_model.json")
    parser.add_argument("--figure", type=Path, default=REPO_ROOT / "runs/phase3/tile_model.png")
    args = parser.parse_args(argv)

    from bokehfid.maps import load_scene, physical_r_star
    from bokehfid.probe import build_probe

    def scene_meta(name):
        return json.loads((args.scenes / name / "meta.json").read_text(encoding="utf-8"))

    df = pd.concat([
        loop_patches(args.loop_csv, lambda name: load_scene(args.scenes / name), physical_r_star),
        probe_patches(args.samples, scene_meta, build_probe),
        gap_patches(args.gap_dir, scene_meta, build_probe)], ignore_index=True)
    print("readings by source:", df.groupby("source").size().to_dict())
    print(add_ratio(df).groupby("source").q.describe().round(2).to_string())

    model = fit_model(df)
    print("readings per band of q:", model.meta["n_per_band"])
    estimate = held_out(df)
    print("error left per plane if the model were inverted exactly (leave one scene out), px")
    for name, planes in estimate.items():
        print(f"  {name:42s} median |e| {planes.abs().median():5.2f}  mean |e| "
              f"{planes.abs().mean():5.2f}  bias {planes.mean():+5.2f}")
    model.meta["held_out_mean_abs_px"] = {name: float(p.abs().mean())
                                          for name, p in estimate.items()}
    model.to_json(args.out)
    draw(model, df, ResponseCurve.from_json(args.card), args.figure)
    print(f"wrote {args.out}\nwrote {args.figure}")


if __name__ == "__main__":
    main()
