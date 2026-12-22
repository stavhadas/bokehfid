"""Where Genfocus's tiles are, and what the tile rule needs from them (Phase 3 Step 7). No torch.

With tiled denoising (the upstream default at 1024 px) BokehNet cuts the image into overlapping
tiles of 512 px and blends their predictions. A region blurs as asked only if its tile also holds
something nearly sharp (reports/experiments/tiled_correction_analysis.md). This module rebuilds
the tiles, the lowest D of each one, and the "anchor" windows of the anchor correction.

Geometry from third_party/Genfocus/Genfocus/pipeline/flux.py: tokens of 16 px, tiles of 32 tokens,
stride 28 tokens, plus a last tile flush with the edge: starts 0, 448 and 512 px, nine tiles.
Blending weight of a tile at a pixel: exp(-(t_x^2 + t_y^2)), t from -2 to 2 across the tile.
"""
from __future__ import annotations

import numpy as np

TOKEN_PX = 16
TILE_TOKENS = 32
TILE_PX = TILE_TOKENS * TOKEN_PX      # 512
CELL_PX = 8                           # D is reduced to cells of this size before the percentile
LOWEST_PERCENTILE = 2.0               # "lowest D in a tile": its 2nd percentile


def tile_starts(size: int = 1024) -> tuple[int, ...]:
    """Tile start (px) along one axis, as Genfocus computes it."""
    if size % TOKEN_PX:
        raise ValueError(f"size must be a multiple of {TOKEN_PX}, got {size}")
    tokens = size // TOKEN_PX
    overlap = TILE_TOKENS // 8
    starts = list(np.arange(0, max(1, tokens - TILE_TOKENS + 1), TILE_TOKENS - overlap))
    if starts[-1] + TILE_TOKENS < tokens:
        starts.append(tokens - TILE_TOKENS)
    return tuple(int(s) * TOKEN_PX for s in starts)


def axis_weights(coords, starts) -> np.ndarray:
    """Blending weight exp(-t^2) of every tile along one axis. Shape (len(starts), len(coords)).

    ``coords`` are pixel positions; a tile weighs 0 outside its 512 px.
    """
    coords = np.atleast_1d(np.asarray(coords, dtype=np.float64))
    t_axis = np.linspace(-2.0, 2.0, TILE_TOKENS)
    out = np.zeros((len(starts), len(coords)))
    for k, start in enumerate(starts):
        inside = (coords - start >= 0) & (coords - start < TILE_PX)
        t = np.interp((coords[inside] - start) / TOKEN_PX - 0.5, np.arange(TILE_TOKENS), t_axis)
        out[k, inside] = np.exp(-t**2)
    return out


def cell_means(D, cell: int = CELL_PX) -> np.ndarray:
    """D (HxW, H and W multiples of ``cell``) averaged over cells."""
    D = np.asarray(D, dtype=np.float64)
    h, w = D.shape
    if h % cell or w % cell:
        raise ValueError(f"shape {D.shape} is not a multiple of the cell size {cell}")
    return D.reshape(h // cell, cell, w // cell, cell).mean((1, 3))


def lowest_per_tile(D, cell: int = CELL_PX, percentile: float = LOWEST_PERCENTILE) -> np.ndarray:
    """The lowest D of every tile, shape (tiles_y, tiles_x).

    ``D`` is a full-size map (H = W, a multiple of ``cell``). It is averaged over cells first, as
    the analysis of the tile rule did, then each tile's percentile is taken over its cells.
    """
    cells = cell_means(D, cell)
    size = cells.shape[0] * cell
    starts = tile_starts(size)
    size_cells = TILE_PX // cell
    return np.array([[np.percentile(cells[top // cell:top // cell + size_cells,
                                         left // cell:left // cell + size_cells], percentile)
                      for left in starts] for top in starts])


def blend(lowest, xs, ys, size: int = 1024) -> np.ndarray:
    """The tiles' lowest D, blended with Genfocus's weights, at pixel positions.

    ``xs`` and ``ys`` are arrays of the same shape (or scalars): one value per queried pixel.
    """
    starts = tile_starts(size)
    xs, ys = np.broadcast_arrays(np.asarray(xs, float), np.asarray(ys, float))
    wx, wy = axis_weights(xs.ravel(), starts), axis_weights(ys.ravel(), starts)
    total = np.zeros(xs.size)
    weight = np.zeros(xs.size)
    for j in range(len(starts)):          # rows: tops
        for i in range(len(starts)):      # columns: lefts
            w = wy[j] * wx[i]
            total += w * lowest[j, i]
            weight += w
    return (total / weight).reshape(xs.shape)


def tile_lowest(D, cell: int = CELL_PX, percentile: float = LOWEST_PERCENTILE) -> np.ndarray:
    """For every pixel of a full-size map D: the lowest D of the tiles over it (blended). HxW."""
    D = np.asarray(D)
    size = D.shape[0]
    if D.shape != (size, size):
        raise ValueError(f"expected a square map, got {D.shape}")
    lowest = lowest_per_tile(D, cell, percentile)
    axis = np.arange(size, dtype=np.float64)
    starts = tile_starts(size)
    along = axis_weights(axis, starts)      # the same weights down the rows and along the columns
    out = np.zeros((size, size))
    weight = np.zeros((size, size))
    for j in range(len(starts)):            # tile row
        for i in range(len(starts)):        # tile column
            w = along[j][:, None] * along[i][None, :]
            out += w * lowest[j, i]
            weight += w
    return out / weight


# --- anchors ------------------------------------------------------------------------------------

def place_anchors(r_star, size_px: int) -> list[tuple[int, int]]:
    """One window of ``size_px`` per tile, where the wanted blur is lowest.

    Returns the (y, x) of each window's top-left corner, tile by tile (rows first); windows chosen
    by overlapping tiles may coincide. The window lies fully inside its tile. Ties (a flat r*)
    go to the window nearest the tile's centre. Step 8 px, which is the cell size.
    """
    r_star = np.nan_to_num(np.asarray(r_star, dtype=np.float64), nan=0.0, posinf=1e9)
    size = r_star.shape[0]
    if size_px % CELL_PX or not CELL_PX <= size_px <= TILE_PX:
        raise ValueError(f"size_px must be a multiple of {CELL_PX} up to {TILE_PX}, got {size_px}")
    sums = np.pad(r_star.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    spots = []
    for top in tile_starts(size):
        for left in tile_starts(size):
            ys = np.arange(top, top + TILE_PX - size_px + 1, CELL_PX)
            xs = np.arange(left, left + TILE_PX - size_px + 1, CELL_PX)
            y, x = ys[:, None], xs[None, :]
            mean = (sums[y + size_px, x + size_px] - sums[y, x + size_px]
                    - sums[y + size_px, x] + sums[y, x]) / size_px**2
            centre = (np.abs(y + size_px / 2 - (top + TILE_PX / 2))
                      + np.abs(x + size_px / 2 - (left + TILE_PX / 2)))
            j, i = np.unravel_index(np.argmin(mean + 1e-9 * centre), mean.shape)
            spots.append((int(ys[j]), int(xs[i])))
    return spots


def apply_anchors(D, spots, size_px: int) -> tuple[np.ndarray, np.ndarray]:
    """D with D = 0 inside every window, and the boolean mask of the windows."""
    D = np.array(D, dtype=np.float32, copy=True)
    mask = np.zeros(D.shape, dtype=bool)
    for y, x in spots:
        mask[y:y + size_px, x:x + size_px] = True
    D[mask] = 0.0
    return D, mask
