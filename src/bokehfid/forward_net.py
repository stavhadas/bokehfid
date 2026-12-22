"""Correction B, second form: a forward model of BokehNet, inverted at use time. Phase 4.

The first B (correction_net.py) learned the inverse direction: from a *measured* blur back to the
map that caused it. Measured blur is noisy, so that regression shrinks towards the middle, and in
the closed loop, fed the clean wanted blur, it asked for 1-1.6 D too little at D 16-33.

This one learns the direction BokehNet itself goes: the blur it draws for a map D on this image,
``r_hat = F(D, image [, tiles' lowest D]) = g(D) + delta(D, image, ...)``. The noise of the
measurement is now in the target, so the regression estimates the mean blur for a given D, which
is exactly what a closed loop needs. ``g`` is the response curve that Correction A inverts, so an
untrained network predicts what A assumes, and inverting it gives A back.

At use time :func:`invert` looks for the map whose predicted blur is what A promises. It only adds
a smooth correction to A's full-size map, so depth edges stay as sharp as A's, and the correction
is capped (students' decision: at most 25% of A's D, at least 1 unit).

Tiled mode (students, 2026-12-22): B starts from the tile-aware A, with the tile model fitted in
Phase 3 on the calibration scenes (no refit). Then the baseline of F is the tile model's prediction
for D, given the tiles' lowest D (the network's extra input), instead of g(D), which ignores the
tile rule, and the inversion starts from the tile-aware A's map. A new network still inverts to
exactly A.
"""

import numpy as np
import torch
from torch import nn

from bokehfid import correction_data as cd
from bokehfid.correction import Q_MAX, TileModel, correct_A_tile_aware
from bokehfid.correction_net import UNetSmall
from bokehfid.response import MAX_D, ResponseCurve, inverse_knots, invert_response

R_REF = 16.0  # px. Above it the loss counts relative errors (students' decision; 16 px ~ D = 8)
SLOPE_MIN = 0.5  # px per unit of D: the inversion never divides by a flatter slope than this
CAP_SHARE, CAP_MIN = 0.25, 1.0  # B may move A's map by max(CAP_MIN, CAP_SHARE * D_A) (students)


def g_knots(curve: ResponseCurve) -> tuple[np.ndarray, np.ndarray]:
    """(D, r) points of the curve exactly as Correction A inverts it, D and r strictly increasing.

    Flat steps are merged at their middle D (``inverse_knots``), so ``g(correct_A(r)) = r``
    wherever A can reach r.
    """
    r, D = inverse_knots(curve)
    return D, r


def g_numpy(curve: ResponseCurve, D) -> np.ndarray:
    """The blur A assumes for a map D: linear between the knots, flat outside."""
    D_k, r_k = g_knots(curve)
    return np.interp(np.asarray(D, float), D_k, r_k)


def g_slope(curve: ResponseCurve, D, floor: float = SLOPE_MIN) -> np.ndarray:
    """dr/dD of g at D (px per unit), at least ``floor``."""
    D_k, r_k = g_knots(curve)
    slopes = np.diff(r_k) / np.diff(D_k)
    segment = np.clip(np.searchsorted(D_k, np.asarray(D, float), side="right") - 1, 0,
                      len(slopes) - 1)
    return np.maximum(slopes[segment], floor)


def _interp(x, xs, ys):
    """np.interp in torch, flat outside the knots, differentiable in x."""
    inside = x.clamp(xs[0], xs[-1])
    right = torch.searchsorted(xs, inside.detach().contiguous()).clamp(1, len(xs) - 1)
    share = (inside - xs[right - 1]) / (xs[right] - xs[right - 1])
    return ys[right - 1] + share * (ys[right] - ys[right - 1])


class ForwardNet(nn.Module):
    """r_hat = baseline + scale * UNet(D / 100, image [, tiles' lowest D / 100]), in px, at 256x256.

    The baseline is g(D), what Correction A assumes. A tiled network may take a ``tile_model``
    (correction.TileModel) instead: then the baseline is the tile model's prediction from D and
    q = tiles' lowest D / D, which is what the tile-aware A assumes. ``curve`` is the response
    curve A starts from (the tiled card curve in tiled mode).
    """

    def __init__(self, curve: ResponseCurve, tiled: bool = False, base: int = 32, depth: int = 4,
                 tile_model: TileModel | None = None):
        super().__init__()
        if tile_model is not None and not tiled:
            raise ValueError("a tile model needs a tiled ForwardNet")
        D, r = g_knots(curve)
        self.register_buffer("D_knots", torch.tensor(D, dtype=torch.float32))
        self.register_buffer("r_knots", torch.tensor(r, dtype=torch.float32))
        self.tile_model = tile_model
        if tile_model is not None:
            for k, (D_k, r_k) in enumerate(tile_model._knots):
                self.register_buffer(f"band_D{k}", torch.tensor(D_k, dtype=torch.float32))
                self.register_buffer(f"band_r{k}", torch.tensor(r_k, dtype=torch.float32))
            self.register_buffer("centres", torch.tensor(tile_model.centres, dtype=torch.float32))
        self.tiled = bool(tiled)
        self.unet = UNetSmall(in_ch=5 if tiled else 4, base=base, depth=depth)
        # Start equal to g (what A assumes): the last layer outputs 0. Same start as the first B.
        nn.init.zeros_(self.unet.out.weight)
        nn.init.zeros_(self.unet.out.bias)
        self.scale = nn.Parameter(torch.tensor(1.0))

    def g(self, D):
        return _interp(D, self.D_knots, self.r_knots)

    def tile_baseline(self, D, tile):
        """``TileModel.predict`` in torch: one curve of D per band of q, mixed linearly in q."""
        c = self.centres
        q = (tile / D.clamp(min=1e-3)).clamp(0.0, Q_MAX).clamp(c[0], c[-1])
        values = [_interp(D, getattr(self, f"band_D{k}"), getattr(self, f"band_r{k}"))
                  for k in range(len(c))]
        out = values[0] + 0.0 * q
        for k in range(len(c) - 1):
            part = (q >= c[k]) & (q <= c[k + 1])
            share = (q - c[k]) / (c[k + 1] - c[k])
            out = torch.where(part, values[k] + (values[k + 1] - values[k]) * share, out)
        return out

    def baseline(self, D, tile=None):
        """What Correction A assumes: g(D), or with a tile model its prediction from D and the tile."""
        return self.g(D) if self.tile_model is None else self.tile_baseline(D, tile)

    def forward(self, D_256, aif_256, tile_256=None):
        """Predicted blur (N, 1, H, W) in px. ``tile_256`` is needed exactly when ``tiled``."""
        if self.tiled != (tile_256 is not None):
            raise ValueError("a tiled ForwardNet needs the tiles' lowest D, an untiled one must not "
                             "get it")
        parts = [D_256 / MAX_D, aif_256] + ([tile_256 / MAX_D] if self.tiled else [])
        raw = self.baseline(D_256, tile_256) + self.scale * self.unet(torch.cat(parts, dim=1))
        # No negative blur, but keep the gradient (as in CorrectionNet).
        return raw + (raw.clamp(min=0) - raw).detach()


def weighted_error(r_hat, r):
    """|r_hat - r| * R_REF / max(r, R_REF): plain px up to 16 px, relative above."""
    return (r_hat - r).abs() * R_REF / r.clamp(min=R_REF)


def forward_loss(r_hat, r, mask):
    """Mean :func:`weighted_error` over the pixels where ``mask`` is True (middles of valid
    patches). No smoothness term: the map is the input here, not the output."""
    mask = mask.to(r_hat.dtype)
    return (weighted_error(r_hat, r) * mask).sum() / mask.sum().clamp(min=1)


# --- use: invert the forward model -------------------------------------------------------------

def _smooth_256(m) -> np.ndarray:
    """The 64 px patch grid at 256 px (16 px patches every 8 px) and back: what a measurement sees."""
    return cd.to_grid_and_back(m, patch=16, stride=8)


def _up(c, shape) -> np.ndarray:
    small = torch.from_numpy(np.ascontiguousarray(c, dtype=np.float32))[None, None]
    return torch.nn.functional.interpolate(small, size=shape, mode="bilinear",
                                           align_corners=False)[0, 0].numpy()


def invert(model: ForwardNet, r_star, aif, curve: ResponseCurve, r_max: float = np.inf,
           iters: int = 60, damping: float = 0.5, cap: float = CAP_SHARE, cap_min: float = CAP_MIN,
           tol: float = 0.05):
    """The map to ask for: A's map plus the smooth correction that makes F predict A's promise.

    ``r_star`` (px) and ``aif`` (sRGB in [0, 1], HxWx3) are full size (1024). ``curve`` must be
    the curve the model was built on. Steps:

    1. D_A = Correction A of r_star (full size): the card-curve A, or with a tile model the
       tile-aware A. A promises the blur the model's baseline gives for D_A.
    2. Keep a correction c at 256 px, start 0. The map is D = D_A + c (enlarged, capped per pixel
       at max(cap_min, cap * D_A), and 0 where r_star > ``r_max``, beyond the blur B was trained
       on), clipped to 0-100.
    3. Each round: predict the blur of D with F (tiled: also from the tiles' lowest D of this D),
       compare it with A's promise, both seen through the patch grid as a measurement would, and
       move c by ``damping`` times the difference divided by g's slope (one damped Newton step).
       Stop when c moves by less than ``tol`` anywhere.

    An untrained F predicts A's baseline, so it returns A exactly. Returns (D float32, info) with
    info: rounds, settled, change (largest move of c per round), at_cap (share of the pixels that
    may move where the correction is at its cap), D_A (A's full-size map) and A_info (the
    tile-aware A's iteration record, None untiled).
    """
    from bokehfid import tiles

    r_star = np.asarray(r_star, dtype=np.float32)
    if model.tile_model is None:
        D_A, a_info = invert_response(curve, r_star).astype(np.float32), None
    else:
        D_A, a_info = correct_A_tile_aware(r_star, model.tile_model, curve)
    limit = np.maximum(cap_min, cap * D_A)
    limit[r_star > r_max] = 0.0
    limit_256 = cd.area_average(limit)
    aif_256 = torch.from_numpy(cd.area_average(aif).transpose(2, 0, 1)[None].copy())

    def tile_channel(D):
        return (torch.from_numpy(cd.area_average(tiles.tile_lowest(D)))[None, None]
                if model.tiled else None)

    def baseline(D_256, tile):
        with torch.no_grad():
            return model.baseline(torch.from_numpy(D_256)[None, None], tile)[0, 0].numpy()

    def slope(D_256, tile, h=0.25):
        """d(baseline)/dD at fixed tile, at least SLOPE_MIN (the tile model can fall with D)."""
        if model.tile_model is None:
            return g_slope(curve, D_256)
        low = np.maximum(D_256 - h, 0.0)
        return np.maximum((baseline(D_256 + h, tile) - baseline(low, tile)) / (D_256 + h - low),
                          SLOPE_MIN)

    D_A_256 = cd.area_average(D_A)
    target = _smooth_256(baseline(D_A_256, tile_channel(D_A)))

    def full_map(c):
        return np.clip(D_A + np.clip(_up(c, r_star.shape), -limit, limit), 0.0, MAX_D)

    c, change = np.zeros_like(D_A_256), []
    model.eval()
    for _ in range(iters):
        D = full_map(c)
        D_256 = cd.area_average(D)
        tile = tile_channel(D)
        with torch.no_grad():
            r_hat = model(torch.from_numpy(D_256)[None, None], aif_256, tile)[0, 0].numpy()
        step = damping * (target - _smooth_256(r_hat)) / slope(D_256, tile)
        new = np.clip(c + step, -limit_256, limit_256)
        change.append(float(np.abs(new - c).max()))
        c = new
        if change[-1] < tol:
            break
    D = full_map(c).astype(np.float32)
    moved = np.abs(_up(c, r_star.shape))
    free = limit > 0
    at_cap = float((moved[free] >= limit[free] - 1e-4).mean()) if free.any() else 0.0
    return D, {"rounds": len(change), "settled": bool(change[-1] < tol), "change": change,
               "at_cap": at_cap, "D_A": D_A, "A_info": a_info}


# --- checkpoints -------------------------------------------------------------------------------

def save_checkpoint(path, model: ForwardNet, curve: ResponseCurve, **info):
    tile_model = None if model.tile_model is None else model.tile_model.to_dict()
    torch.save({"state": model.state_dict(), "curve": vars(curve).copy(), "kind": "forward",
                "tiled": model.tiled, "tile_model": tile_model, **info}, path)


def load_checkpoint(path, device="cpu") -> tuple[ForwardNet, dict]:
    """(network ready for use, the saved dict). Needs ``base`` and ``depth`` in the saved info."""
    saved = torch.load(path, map_location=device, weights_only=True)
    if saved.get("kind") != "forward":
        raise ValueError(f"{path} is not a forward model (kind {saved.get('kind')!r})")
    tile_model = TileModel.from_dict(saved["tile_model"]) if saved.get("tile_model") else None
    model = ForwardNet(ResponseCurve(**saved["curve"]), saved["tiled"], saved["base"],
                       saved["depth"], tile_model)
    model.load_state_dict(saved["state"])
    return model.to(device).eval(), saved
