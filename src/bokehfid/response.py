"""The response curve g: requested D (Genfocus units) -> measured blur diameter r (px).

Fitting (Phase 2) and inversion (Phase 3, ``invert_response``, used by Correction A).

Two fits of the same readings:
- isotonic: the best non-decreasing step curve through the points (no shape assumed);
  predict() interpolates linearly between its knots and stays flat beyond both ends.
- parametric: r = min(a*D + b, s), a line that may saturate at s. Its slope a is the
  "pixels of blur per Genfocus unit" (2 if the units were an exact radius).

Below D ~ 8 BokehNet sometimes leaves a cell sharp (the dead zone, see
reports/experiments/phase2_sweep.md). Three ways to handle it (`option`):
  a  fit only D >= DEAD_ZONE_D; the curve says nothing below it
  b  fit every D as it is; the sharp and blurred cells average out
  c  a logistic P(blurred | D) plus a size curve fitted on blurred cells only; r_sharp, the
     mean reading at D = 0, is where its inverse starts (the option chosen in Phase 3)
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

DEAD_ZONE_D = 8.0       # below this, cells may be left sharp
MAX_D = 100.0           # upstream clips the map here (MAX_COC)
BLUR_FLOOR_PX = 3.5     # r above this counts as "blurred" (sharp cells read about 2-3 px)
OPTIONS = ("a", "b", "c")
SEED_GROUP = ["scene", "map_type", "shuffle", "level", "region"]


@dataclass
class ResponseCurve:
    iso_x: list[float]
    iso_y: list[float]
    a: float
    b: float
    s: float
    r2: float
    kind: str
    option: str = "b"
    p_blur: tuple[float, float] | None = None   # (intercept, slope) of the logistic, option c
    meta: dict = field(default_factory=dict)
    r_sharp: float | None = None   # mean reading at D = 0, the start of option c's inverse

    def predict(self, D):
        """Isotonic curve: linear between knots, flat outside them."""
        return np.interp(np.asarray(D, float), self.iso_x, self.iso_y)

    def predict_parametric(self, D):
        return np.minimum(self.a * np.asarray(D, float) + self.b, self.s)

    def p_blurred(self, D):
        """Chance that a cell asked for D is blurred at all (1 except in option c)."""
        D = np.asarray(D, float)
        if self.p_blur is None:
            return np.ones_like(D)
        c0, c1 = self.p_blur
        return 1.0 / (1.0 + np.exp(-(c0 + c1 * D)))

    def to_json(self, path):
        d = asdict(self)
        d["p_blur"] = list(self.p_blur) if self.p_blur is not None else None
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(d, indent=2))

    @classmethod
    def from_json(cls, path):
        d = json.loads(Path(path).read_text())
        if d.get("p_blur") is not None:
            d["p_blur"] = tuple(d["p_blur"])
        return cls(**d)


def _weights(r, weights):
    return np.ones_like(r) if weights is None else np.asarray(weights, float)


def _r2(y, yhat, w):
    ybar = np.average(y, weights=w)
    ss_tot = np.sum(w * (y - ybar) ** 2)
    return float(1.0 - np.sum(w * (y - yhat) ** 2) / ss_tot) if ss_tot > 0 else float("nan")


def fit_parametric(D, r, weights=None):
    """Weighted least squares of r = min(a*D + b, s). Returns (a, b, s, r2).

    The fit is tried from several starts (a plain line, and lines that bend at quantiles of D)
    and the best is kept. If the data never level off, s is set to the line's value at the
    largest D, so the curve stays flat only beyond the data, like the isotonic one.
    """
    from scipy.optimize import least_squares

    D, r = np.asarray(D, float), np.asarray(r, float)
    w = _weights(r, weights)
    sw = np.sqrt(w)

    def resid(p):
        return sw * (np.minimum(p[0] * D + p[1], p[2]) - r)

    starts = []
    a0, b0 = np.polyfit(D, r, 1, w=sw)
    starts.append((a0, b0, r.max() * 1.5 + 1))
    for q in (0.5, 0.65, 0.8):
        Dq = np.quantile(D, q)
        lo, hi = D <= Dq, D > Dq
        if np.unique(D[lo]).size >= 2 and hi.any():
            a1, b1 = np.polyfit(D[lo], r[lo], 1, w=sw[lo])
            starts.append((a1, b1, np.average(r[hi], weights=w[hi])))
    best = min((least_squares(resid, x0) for x0 in starts), key=lambda res: res.cost)
    a, b, s = best.x
    s = min(s, a * D.max() + b)
    return float(a), float(b), float(s), _r2(r, np.minimum(a * D + b, s), w)


def _isotonic(D, r, w):
    from sklearn.isotonic import IsotonicRegression

    iso = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(D, r, sample_weight=w)
    x = np.unique(D)
    return x.tolist(), iso.predict(x).tolist()


def fit_response(D, r, weights=None, kind="all", option="b"):
    """Fit the response curve of one kind of content for one dead-zone option."""
    if option not in OPTIONS:
        raise ValueError(f"option must be one of {OPTIONS}, got {option!r}")
    D, r = np.asarray(D, float), np.asarray(r, float)
    w = _weights(r, weights)
    p_blur = r_sharp = None
    if option == "a":
        keep = D >= DEAD_ZONE_D
    elif option == "b":
        keep = np.ones_like(D, bool)
    else:
        from sklearn.linear_model import LogisticRegression

        blurred = r > BLUR_FLOOR_PX
        if blurred.all() or not blurred.any():
            raise ValueError("option c needs both blurred and sharp cells")
        lr = LogisticRegression(C=1e6).fit(D[:, None], blurred.astype(int), sample_weight=w)
        p_blur = (float(lr.intercept_[0]), float(lr.coef_[0, 0]))
        keep = blurred
        if (D == 0).any():
            r_sharp = float(np.average(r[D == 0], weights=w[D == 0]))
    iso_x, iso_y = _isotonic(D[keep], r[keep], w[keep])
    a, b, s, r2 = fit_parametric(D[keep], r[keep], w[keep])
    return ResponseCurve(iso_x, iso_y, a, b, s, r2, kind, option, p_blur,
                         {"n_cells": int(keep.sum()), "n_in": int(D.size)}, r_sharp)


def inverse_knots(curve: ResponseCurve):
    """(r, D) points of the inverse curve, with r strictly increasing.

    A flat step (several D with the same r) becomes one point at the middle of its D range, so
    each r has one D. Option c is fitted on blurred cells only and has none at D = 0, so its
    curve starts at (0, r_sharp): what BokehNet's output measures when no blur is asked for.
    """
    D, r = np.asarray(curve.iso_x, float), np.asarray(curve.iso_y, float)
    if curve.option == "c" and D[0] > 0:
        if curve.r_sharp is None:
            raise ValueError("option c needs r_sharp (the reading at D = 0): fit the curve again")
        if curve.r_sharp > r[0]:
            raise ValueError(f"r_sharp {curve.r_sharp:g} is above the curve's first value {r[0]:g}")
        D, r = np.r_[0.0, D], np.r_[curve.r_sharp, r]
    # A new step starts wherever r really rises (equal up to rounding = same step).
    starts = np.flatnonzero(np.r_[True, np.diff(r) > 1e-9])
    ends = np.r_[starts[1:] - 1, len(r) - 1]
    return r[starts], (D[starts] + D[ends]) / 2


def invert_response(curve: ResponseCurve, r_star):
    """The D to request so that BokehNet renders blur diameter r_star (px), elementwise.

    The choices are the students' (reports/checkpoints/phase3.md, Step 1): invert the isotonic
    curve, linearly between its points, with flat steps merged at their middle D. Requests the
    curve can't reach get the closest map value: D = 100 above its top, D = 0 below its bottom
    (blur under BokehNet's own softness).
    """
    r, D = inverse_knots(curve)
    return np.interp(np.asarray(r_star, float), r, D, left=0.0, right=MAX_D)


def filter_readings(df, conf_min=0.7, energy_min=0.0, tiled=True):
    """Keep measured readings above the confidence and texture-energy thresholds.

    tiled=None keeps both tiled and untiled runs.
    """
    m = (df["status"] == "ok") & (df["confidence"] >= conf_min) & (df["texture_energy"] >= energy_min)
    if tiled is not None:
        m &= df["tiled"].astype(bool) == tiled
    return df[m]


def average_seeds(df):
    """One row per measured region of one map: D, mean and std of r over seeds, n_seeds."""
    g = df.groupby(SEED_GROUP, dropna=False)
    out = g.agg(D=("D", "first"), r_mean=("r", "mean"), r_std=("r", "std"), n_seeds=("r", "size"))
    return out.reset_index()
