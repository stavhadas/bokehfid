"""Correction A fitted on the training scenes instead of the flat cards. Phase 3 Step 6, untiled.

The card curve (``response_texture_untiled_c.json``) predicts too little blur on varied scenes. Here
the same kind of curve is fitted on the valid patches of the collected training runs
(``data/collect_wide``, train split only; the validation scenes check it in a closed loop).

The students' choices (reports/checkpoints/phase3.md, Step 6):
- how patches are weighted (``weights``): every run equally in each range of D
  (:func:`run_weights`, the students' first choice), or every patch equally. The train-split
  5-fold check found the first biased (phase3.md, Step 6). Decided 2026-12-22: every patch equally,
  through the median of each bin of D (``"patch_median"``, option 1a);
- option c as before: the size curve uses blurred patches only, and its inverse starts at the
  card curve's ``r_sharp``;
- the curve follows the data up to ``D_top``, the last 1-unit bin of D with patches from at least
  ``min_runs`` runs. Between data points it interpolates. Above ``D_top`` it is the card curve,
  scaled to meet the fit there.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from bokehfid import correction_data as cd
from bokehfid.response import BLUR_FLOOR_PX, ResponseCurve, fit_parametric

BIN_WIDTH = 1.0
MIN_RUNS = 5


# --- data --------------------------------------------------------------------------------------

def run_patches(folder, name: str, thresholds: cd.Thresholds = cd.Thresholds()) -> pd.DataFrame:
    """The valid patches of one collected run: scene, run, camera, split, D, r."""
    sample = cd.load_sample(folder, name)
    meta = sample["meta"]
    if meta["tiled"]:
        raise ValueError(f"{name}: a tiled run; this curve is for untiled BokehNet")
    _, valid = cd.sample_masks(sample, thresholds)
    return pd.DataFrame({"scene": meta["scene"], "run": name, "camera": meta["camera"],
                         "split": meta["split"], "D": sample["D_mean_grid"][valid],
                         "r": sample["r_grid"][valid]})


def training_patches(folder, split: str | None = None, cache: Path | None = None,
                     limit: int | None = None) -> pd.DataFrame:
    """Valid patches of every collected run in ``folder`` (one split, or all with None).

    Measuring which patches are valid takes about half a second per run, so with ``cache`` each
    run's table is saved once as ``<cache>/<run>.csv`` and read from there afterwards (it is made
    again if the run's .npz is newer). ``limit`` stops after that many runs that are not cached
    yet, so a long first pass can be split into short ones; the result is then incomplete.
    """
    folder = Path(folder)
    frames, new = [], 0
    for path in sorted(folder.glob("train_*.json")):
        stored = cache / f"{path.stem}.csv" if cache else None
        npz = path.with_suffix(".npz")
        if stored and stored.is_file() and stored.stat().st_mtime >= npz.stat().st_mtime:
            table = pd.read_csv(stored)
        else:
            if limit is not None and new >= limit:
                continue
            table = run_patches(folder, path.stem)
            new += 1
            if stored:
                stored.parent.mkdir(parents=True, exist_ok=True)
                table.to_csv(stored, index=False)
        if split is None or (len(table) and table.split.iloc[0] == split):
            frames.append(table)
    if not frames:
        return pd.DataFrame(columns=["scene", "run", "camera", "split", "D", "r"])
    return pd.concat(frames, ignore_index=True)


def run_weights(df: pd.DataFrame, bin_width: float = BIN_WIDTH) -> np.ndarray:
    """1 / (patches of the same run in the same bin of D): each run has one vote per bin."""
    bins = np.floor(df.D.to_numpy() / bin_width)
    counts = df.assign(bin=bins).groupby(["run", "bin"]).D.transform("size")
    return 1.0 / counts.to_numpy(dtype=float)


# --- the fit -----------------------------------------------------------------------------------

def _steps_only(x, y):
    """Keep the first and last knot of every flat step: the same piecewise-linear curve."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) <= 2:
        return x, y
    changes = np.diff(y) != 0
    keep = np.r_[True, changes] | np.r_[changes, True]
    return x[keep], y[keep]


def top_of_data(df: pd.DataFrame, min_runs: int = MIN_RUNS,
                bin_width: float = BIN_WIDTH) -> float:
    """Upper edge of the last bin of D that holds patches from at least ``min_runs`` runs."""
    runs = df.groupby(np.floor(df.D / bin_width)).run.nunique()
    full = runs.index[runs.to_numpy() >= min_runs]
    if len(full) == 0:
        raise ValueError(f"no bin of D has patches from {min_runs} runs")
    return float((full.max() + 1) * bin_width)


WEIGHTS = ("run", "patch", "patch_median")


def fit_training_curve(df: pd.DataFrame, card: ResponseCurve, weights: str = "run",
                       min_runs: int = MIN_RUNS, bin_width: float = BIN_WIDTH,
                       source: str = "") -> ResponseCurve:
    """The untiled response curve of the scenes in ``df`` (from :func:`training_patches`).

    Isotonic on the blurred patches (r > BLUR_FLOOR_PX) with D <= D_top, weighted by
    :func:`run_weights` (``weights="run"``) or not at all (``"patch"``). ``"patch_median"`` (option
    1a, the students' choice of 2026-12-22): all patches of a bin of D count the same, the bin is
    reduced to its median D and median r, and the isotonic fit goes through those medians, one point
    per bin. Above D_top: ``card``'s knots times fit(D_top) / card(D_top).
    """
    if weights not in WEIGHTS:
        raise ValueError(f"weights must be one of {WEIGHTS}, got {weights!r}")
    from sklearn.isotonic import IsotonicRegression

    if card.option != "c" or card.meta.get("tiled") is not False or card.r_sharp is None:
        raise ValueError("the card curve must be option c, untiled, with r_sharp")
    D_top = top_of_data(df, min_runs, bin_width)
    w_all = run_weights(df, bin_width) if weights == "run" else np.ones(len(df))
    keep = (df.r.to_numpy() > BLUR_FLOOR_PX) & (df.D.to_numpy() <= D_top)
    D, r, w = df.D.to_numpy()[keep], df.r.to_numpy()[keep], w_all[keep]

    fit_D, fit_r, fit_w = D, r, w
    if weights == "patch_median":
        bins = pd.DataFrame({"D": D, "r": r, "bin": np.floor(D / bin_width)})
        medians = bins.groupby("bin")[["D", "r"]].median()
        fit_D, fit_r = medians.D.to_numpy(), medians.r.to_numpy()
        fit_w = np.ones(len(fit_D))
    iso = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(fit_D, fit_r,
                                                                        sample_weight=fit_w)
    x = np.unique(fit_D)
    x, y = _steps_only(x, iso.predict(x))
    if x[-1] < D_top:
        x, y = np.r_[x, D_top], np.r_[y, y[-1]]

    card_x, card_y = np.asarray(card.iso_x, float), np.asarray(card.iso_y, float)
    scale = float(y[-1] / card.predict(D_top))
    above = card_x > D_top
    x, y = np.r_[x, card_x[above]], np.r_[y, scale * card_y[above]]
    if card.r_sharp > y[0]:
        raise ValueError(f"r_sharp {card.r_sharp:g} is above the fit's first value {y[0]:g}")

    a, b, s, r2 = fit_parametric(D, r, w)
    meta = {"tiled": False, "source": source, "weights": weights, "bin_width": bin_width,
            "min_runs": min_runs, "D_top": D_top, "above": "card_scaled",
            "card_scale": scale, "n_runs": int(df.run.nunique()),
            "n_scenes": int(df.scene.nunique()), "n_patches": int(keep.sum()),
            "blur_floor_px": BLUR_FLOOR_PX}
    return ResponseCurve(x.tolist(), y.tolist(), a, b, s, r2, "texture", "c", None, meta,
                         card.r_sharp)


def cross_validated(df: pd.DataFrame, card: ResponseCurve, folds: int = 5,
                    **fit_args) -> np.ndarray:
    """Each patch's predicted r from a curve fitted without its scene's fold (scene number % folds)."""
    fold = df.scene.str[-4:].astype(int).to_numpy() % folds
    out = np.zeros(len(df))
    for k in range(folds):
        test = fold == k
        out[test] = fit_training_curve(df[~test], card, **fit_args).predict(df.D[test])
    return out


# --- scoring -----------------------------------------------------------------------------------

# Bands of wanted blur r* (px). The first three are judged by the success rule; 56+ is reported.
BANDS = ((2.0, 13.0), (13.0, 30.0), (30.0, 56.0), (56.0, np.inf))
MIN_PATCHES = 5   # a run counts in a band only with this many patches there


def predicted_r(curve: ResponseCurve, D) -> np.ndarray:
    """The curve's r at D, starting from (0, r_sharp) for option c, as its inverse does."""
    x, y = list(curve.iso_x), list(curve.iso_y)
    if curve.option == "c" and curve.r_sharp is not None and x[0] > 0:
        x, y = [0.0, *x], [curve.r_sharp, *y]
    return np.interp(np.asarray(D, float), x, y)


def band_table(df: pd.DataFrame, errors: list[str], bands=BANDS,
               min_patches: int = MIN_PATCHES) -> pd.DataFrame:
    """Per band of ``df.r_star`` and per error column: how the runs did.

    Each run is first reduced to its median in the band (a big wall would otherwise count
    hundreds of times). Columns: band, method, runs, typical (median over runs of the run's
    median |error|), mean (mean over runs of the run's mean |error|), bias (median over runs of
    the run's median signed error).
    """
    rows = []
    for low, high in bands:
        band = df[(df.r_star >= low) & (df.r_star < high)]
        sizes = band.groupby("run").size()
        runs = sizes.index[sizes.to_numpy() >= min_patches]
        band = band[band.run.isin(runs)]
        name = f"{low:g}-{high:g}" if np.isfinite(high) else f"{low:g}+"
        for column in errors:
            by_run = band.assign(e=band[column].abs()).groupby("run")
            rows.append({"band": name, "method": column, "runs": len(runs),
                         "typical": by_run.e.median().median() if len(runs) else np.nan,
                         "mean": by_run.e.mean().mean() if len(runs) else np.nan,
                         "bias": band.groupby("run")[column].median().median()
                         if len(runs) else np.nan})
    return pd.DataFrame(rows)


# --- closed loop -------------------------------------------------------------------------------

def valid_for_all(geometry: dict, readings: dict, thresholds: cd.Thresholds = cd.Thresholds(),
                  r_limit: float = cd.TRIAL_BLURS[-1]) -> np.ndarray:
    """Patches valid in the output of every method.

    ``geometry`` holds D_mean, D_std and D_range of the *wanted* map, the same for all methods, so
    the depth rules don't change with the correction. ``readings``: method -> (r, conf, tex).
    """
    masks = [cd.valid_mask(r, conf, tex, geometry["D_mean"], geometry["D_std"],
                           geometry["D_range"], thresholds, r_limit)
             for r, conf, tex in readings.values()]
    return np.logical_and.reduce(masks)
