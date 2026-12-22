"""Corrections that turn a desired blur map into the defocus map BokehNet gets.

Every method takes r_star (desired blur diameter, px) and returns D (float32, 0-100), so they can
be swapped in the closed loop. Correction B (Phase 4) also looks at the image.
"""

import numpy as np

from bokehfid.maps import naive_defocus
from bokehfid.response import ResponseCurve, invert_response


def correct_none(r_star) -> np.ndarray:
    """No correction: trust the map's units (the baseline)."""
    return naive_defocus(r_star)


def correct_A(r_star, curve: ResponseCurve) -> np.ndarray:
    """Correction A: ask for the D whose measured response is r_star.

    ``curve`` is option c of the texture curve (Phase 3 Step 1), measured with the same tiling as
    the run it corrects: response_texture_untiled_c.json for untiled runs.
    """
    return invert_response(curve, r_star).astype(np.float32)


def correct_B(model, r_star, aif, curve: ResponseCurve, r_max: float) -> np.ndarray:
    """Correction B (Phase 4): the map a trained network asks for, from r_star and the image.

    ``model`` is a CorrectionNet in eval mode (``correction_net.load_checkpoint``), ``aif`` the
    sRGB image in [0, 1], HxWx3, the same size as ``r_star`` (1024). Same steps as in training:
    r_star is averaged onto the patch grid and enlarged to 256x256 (``to_grid_and_back``), the
    image is shrunk to 256x256 by averaging, the network answers at 256x256, and its map is
    enlarged to the full size. Where r_star is above ``r_max``, the largest blur B was trained on,
    the network knows nothing, so those pixels get Correction A with ``curve``.

    Runs on the CPU: 256x256 is small, and the GPU belongs to BokehNet.
    """
    import torch

    from bokehfid import correction_data as cd

    r_star = np.asarray(r_star, dtype=np.float32)
    small_r = cd.to_grid_and_back(r_star)[None, None]
    small_aif = cd.area_average(aif).transpose(2, 0, 1)[None]
    with torch.no_grad():
        small_D = model(torch.from_numpy(small_r), torch.from_numpy(small_aif))
        # Area-averaging 4x4 blocks down and bilinear up (not aligned at the corners) match.
        D = torch.nn.functional.interpolate(small_D, size=r_star.shape, mode="bilinear",
                                            align_corners=False)[0, 0].numpy()
    D = np.clip(D, 0.0, 100.0).astype(np.float32)
    return np.where(r_star > r_max, correct_A(r_star, curve), D).astype(np.float32)


def correct_B_forward(model, r_star, aif, curve: ResponseCurve, r_max: float = np.inf, **options):
    """Correction B, second form (Phase 4): invert a forward model of BokehNet.

    ``model`` is a ForwardNet (``forward_net.load_checkpoint``) built on ``curve``; a tiled one
    reads the tiles' lowest D of every map it tries. Returns (D float32, info): A's map plus a
    smooth, capped correction; see ``forward_net.invert``. Runs on the CPU.
    """
    from bokehfid.forward_net import invert

    return invert(model, r_star, aif, curve, r_max, **options)


# --- tiled mode (Phase 3 Step 7) -------------------------------------------------------------------
# Tiled BokehNet blurs a region as asked only if its 512 px tile also holds something sharp (the
# tile rule). Two answers, both built, both benchmarked in Phase 5:
#   * anchor A: card-curve A, plus a small D = 0 window in every tile, so the rule's condition holds;
#   * tile-aware A: a model of the blur from D and the tile's lowest D, inverted tile by tile.

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from bokehfid import tiles
from bokehfid.response import MAX_D, inverse_knots

Q_CENTRES = (0.15, 0.5, 0.9)   # bands of q = lowest D in the tile / own D: <0.3, 0.3-0.7, 0.7-1.1
Q_EDGES = (-0.1, 0.3, 0.7, 1.1)
Q_MAX = 1.1


def correct_A_anchor(r_star, curve: ResponseCurve, size_px: int):
    """Anchor A: card-curve A with a sharp window in each of the nine tiles.

    ``curve`` is the tiled card curve (response_texture_c.json). Each window sits where r_star is
    lowest in its tile, so it hides on something that is nearly in focus anyway. Returns
    (D float32, info) with info = {"spots": [(y, x)], "size_px", "mask": bool HxW}.
    """
    r_star = np.asarray(r_star)
    D = correct_A(r_star, curve)
    spots = tiles.place_anchors(r_star, size_px)
    D, mask = tiles.apply_anchors(D, spots, size_px)
    return D, {"spots": spots, "size_px": int(size_px), "mask": mask}


@dataclass
class TileModel:
    """Blur from D and the tile's lowest D: one monotone curve per band of q, mixed in q.

    ``curves[k]`` is the response curve of the patches whose q = lowest D / own D falls in band k
    (centres ``Q_CENTRES``). Each curve is used as Step 1 chose to invert it: straight lines
    through the middles of its flat steps, so every band is strictly increasing in D. Between band
    centres the predicted blur is linear in q; outside, it is the nearest band's.
    """
    curves: list[ResponseCurve]
    centres: tuple[float, ...] = Q_CENTRES
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        if len(self.curves) != len(self.centres):
            raise ValueError("one curve per band centre")
        self._knots = []
        for curve in self.curves:
            r, D = inverse_knots(curve)
            self._knots.append((D, r))

    def band(self, k: int, D) -> np.ndarray:
        """Predicted r for band k, strictly increasing in D (flat outside the curve's data)."""
        D_k, r_k = self._knots[k]
        return np.interp(np.asarray(D, float), D_k, r_k)

    def _mix(self, values, q) -> np.ndarray:
        c = self.centres
        q = np.clip(np.asarray(q, float), c[0], c[-1])
        out = values[0] + 0.0 * q
        for k in range(len(c) - 1):
            part = (q >= c[k]) & (q <= c[k + 1])
            t = (q - c[k]) / (c[k + 1] - c[k])
            out = np.where(part, values[k] + (values[k + 1] - values[k]) * t, out)
        return out

    def predict(self, D, q) -> np.ndarray:
        """Blur diameter (px) BokehNet draws for a request D in a tile with ratio q."""
        D, q = np.broadcast_arrays(np.asarray(D, float), np.asarray(q, float))
        return self._mix([self.band(k, D) for k in range(len(self.curves))], q)

    def invert(self, r_star, q, steps: int = 32) -> np.ndarray:
        """The D with predict(D, q) = r_star, found by bisection (predict rises with D).

        Unreachable requests get the nearest value, as in invert_response: 0 below the blur at
        D = 0, 100 above the blur at D = 100.
        """
        r_star, q = np.broadcast_arrays(np.asarray(r_star, float), np.asarray(q, float))
        low, high = np.zeros(r_star.shape), np.full(r_star.shape, MAX_D)
        for _ in range(steps):
            mid = (low + high) / 2
            below = self.predict(mid, q) < r_star
            low, high = np.where(below, mid, low), np.where(below, high, mid)
        D = (low + high) / 2
        D = np.where(r_star <= self.predict(0.0, q), 0.0, D)
        return np.where(r_star >= self.predict(MAX_D, q), MAX_D, D)

    def invert_with_lowest(self, r_star, lowest, steps: int = 32) -> np.ndarray:
        """The D with predict(D, lowest / D) = r_star, where ``lowest`` is the tile's lowest D.

        Unlike :meth:`invert`, the pixel's own D sits inside q. That matters when the request is
        itself what makes the tile "sharp or not" (a pixel with a large D next to a small lowest D
        has a small q). Bisection on D, per pixel.
        """
        r_star, lowest = np.broadcast_arrays(np.asarray(r_star, float), np.asarray(lowest, float))

        def blur(D):
            return self.predict(D, np.clip(lowest / np.maximum(D, 1e-3), 0.0, Q_MAX))

        low, high = np.zeros(r_star.shape), np.full(r_star.shape, MAX_D)
        for _ in range(steps):
            mid = (low + high) / 2
            below = blur(mid) < r_star
            low, high = np.where(below, mid, low), np.where(below, high, mid)
        D = (low + high) / 2
        D = np.where(r_star <= blur(np.zeros(r_star.shape)), 0.0, D)
        return np.where(r_star >= blur(np.full(r_star.shape, MAX_D)), MAX_D, D)

    def solve_table(self, r_max: float = 300.0, dr: float = 0.25, dL: float = 0.5):
        """D(r_star, lowest) on a grid, from :meth:`invert_with_lowest`. Built once, then reused.

        The solve depends on two numbers per pixel only, so a map of a million pixels is answered
        by interpolating this table (:meth:`solve`) instead of bisecting a million times.
        """
        key = (r_max, dr, dL)
        if getattr(self, "_table_key", None) != key:
            r = np.arange(0.0, r_max + dr, dr)
            L = np.arange(0.0, MAX_D + dL, dL)
            self._table = self.invert_with_lowest(r[:, None], L[None, :])
            self._table_axes, self._table_key = (r, L), key
        return self._table_axes[0], self._table_axes[1], self._table

    def solve(self, r_star, lowest) -> np.ndarray:
        """:meth:`invert_with_lowest` by table lookup (bilinear). About 0.05 D away from exact."""
        from scipy.ndimage import map_coordinates

        r, L, table = self.solve_table()
        r_star, lowest = np.broadcast_arrays(np.asarray(r_star, float), np.asarray(lowest, float))
        rows = np.clip(r_star, 0, r[-1]) / (r[1] - r[0])
        cols = np.clip(lowest, 0, L[-1]) / (L[1] - L[0])
        return map_coordinates(table, [rows.ravel(), cols.ravel()], order=1).reshape(r_star.shape)

    def to_dict(self) -> dict:
        """Plain values only (lists, floats, strings), so it can go in a JSON or a checkpoint."""
        return {"centres": list(self.centres), "meta": self.meta,
                "curves": [{**asdict(c), "p_blur": list(c.p_blur) if c.p_blur else None}
                           for c in self.curves]}

    @classmethod
    def from_dict(cls, data: dict):
        curves = []
        for d in data["curves"]:
            d = dict(d)
            if d.get("p_blur") is not None:
                d["p_blur"] = tuple(d["p_blur"])
            curves.append(ResponseCurve(**d))
        return cls(curves, tuple(data["centres"]), data.get("meta", {}))

    def to_json(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def from_json(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text()))


def tile_ratio(D) -> np.ndarray:
    """q per pixel: the tiles' lowest D over the pixel (blended) divided by the pixel's own D."""
    D = np.asarray(D, dtype=np.float64)
    return np.clip(tiles.tile_lowest(D) / np.maximum(D, 1e-3), 0.0, Q_MAX)


def correct_A_tile_aware(r_star, model: TileModel, start: ResponseCurve, iters: int = 30,
                         tol: float = 0.05):
    """Tile-aware A: ask for the D that gives r_star in the tile the request itself creates.

    Raising D in a whole tile also raises the tile's lowest D, so the answer is found by iterating
    on the tiles' lowest D: start from the card-curve A (``start``), take each tile's lowest D
    (blended per pixel as BokehNet blends tiles), solve every pixel's D for it with
    :meth:`TileModel.solve`, and repeat until no pixel's D moves by more than ``tol``
    (Genfocus units), at most ``iters`` times. The change shrinks by about a quarter per round on
    a stress case, so this takes about 12 rounds. Returns (D float32, info) with
    info = {"change": [largest change in D per iteration], "iters": rounds used, "settled": bool};
    a record that does not shrink means the iteration did not settle.
    """
    D = correct_A(r_star, start).astype(np.float64)
    change = []
    for _ in range(iters):
        new = model.solve(r_star, tiles.tile_lowest(D))
        change.append(float(np.abs(new - D).max()))
        D = new
        if change[-1] < tol:
            break
    return D.astype(np.float32), {"change": change, "iters": len(change),
                                  "settled": change[-1] < tol}
