"""Show a rendered scene: the AIF, the depth and the ground-truth renders in one grid.

The test scenes are locked until Phase 5: showing one needs ``unlock_test=True``.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from PIL import Image

from bokehfid.io import load_depth
from bokehfid.validation import LOCKED_TEST_DIR


def check_allowed(path, unlock_test: bool = False) -> Path:
    """The resolved path, unless it is inside the locked test folder."""
    path = Path(path).resolve()
    if not unlock_test and (path == LOCKED_TEST_DIR or LOCKED_TEST_DIR in path.parents):
        raise ValueError(
            f"{path}: the test scenes are locked until Phase 5. Pass UNLOCK_TEST=True only to "
            "check once that they rendered."
        )
    return path


def list_scenes(root, unlock_test: bool = False) -> list[Path]:
    """Folders under ``root`` with a finished scene (one with meta.json)."""
    root = check_allowed(root, unlock_test)
    return sorted(meta.parent for meta in root.glob("*/meta.json"))


def load_scene(scene_dir, unlock_test: bool = False) -> dict:
    """{"name", "aif", "depth", "renders": {config name: image}}. Images are the sRGB PNGs."""
    scene_dir = check_allowed(scene_dir, unlock_test)
    meta = json.loads((scene_dir / "meta.json").read_text(encoding="utf-8"))

    def png(name):
        return np.asarray(Image.open(scene_dir / f"{name}.png").convert("RGB"))

    return {
        "name": scene_dir.name,
        "aif": png("aif"),
        "depth": load_depth(scene_dir),
        "renders": {config["name"]: png(f"gt_{config['name']}") for config in meta["configs"]},
    }


def _depth_panel(figure, axis, depth):
    """Depth on a log colour scale with a colorbar in metres; no-hit pixels in black.

    A constant depth (a card) gets a range of ±10% around it, so the colorbar still shows the
    value.
    """
    depth = np.ma.masked_invalid(depth)
    low, high = float(depth.min()), float(depth.max())
    if high <= low * 1.01:
        low, high = low / 1.1, high * 1.1
    colors = plt.get_cmap("viridis").with_extremes(bad="black")
    shown = axis.imshow(depth, cmap=colors, norm=LogNorm(low, high))
    axis.axis("off")
    axis.set_title("depth (m)")
    bar = figure.colorbar(shown, ax=axis, fraction=0.046)
    ticks = [t for t in (0.5, 1, 1.5, 2, 4, 8, 16) if low <= t <= high]
    bar.set_ticks(ticks, labels=[f"{t:g}" for t in ticks])
    bar.minorticks_off()


def _aif_depth_figure(scene: dict):
    figure, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    axes[0].imshow(scene["aif"])
    axes[0].axis("off")
    axes[0].set_title("all in focus")
    _depth_panel(figure, axes[1], scene["depth"])
    figure.suptitle(scene["name"])
    figure.tight_layout()
    return figure


def scene_figure(scene: dict):
    """AIF and depth in the first column, one column of renders per f-number.

    Rows are the focus distances. Pixels that hit nothing are black in the depth panel. A
    scene without renders (a Phase 2 card) shows the AIF and the depth side by side.
    """
    names = list(scene["renders"])
    focuses = list(dict.fromkeys(name.split("_")[0] for name in names))
    if not names:
        return _aif_depth_figure(scene)
    columns = 1 + max(sum(n.split("_")[0] == f for n in names) for f in focuses)
    rows = max(2, len(focuses))
    figure, axes = plt.subplots(rows, columns, figsize=(3.6 * columns, 3.7 * rows), squeeze=False)
    for panel in axes.flat:
        panel.axis("off")

    axes[0, 0].imshow(scene["aif"])
    axes[0, 0].set_title("all in focus")
    _depth_panel(figure, axes[1, 0], scene["depth"])

    for row, focus in enumerate(focuses):
        for column, name in enumerate((n for n in names if n.split("_")[0] == focus), 1):
            axes[row, column].imshow(scene["renders"][name])
            _, fstop = name.split("_")
            axes[row, column].set_title(f"focus {focus[1:]} m, f/{fstop[1:]}")

    figure.suptitle(scene["name"])
    figure.tight_layout()
    return figure


def sample_grid_figures(scene_dirs, seed: int = 0, n: int = 4, unlock_test: bool = False) -> tuple:
    """Up to n x n random scenes: one figure with their AIFs and one with their depths.

    Both show the same scenes in the same places. The depths share one colour scale.
    """
    dirs = list(scene_dirs)
    picked = np.random.default_rng(seed).permutation(len(dirs))[:n * n]
    scenes = [load_scene(dirs[i], unlock_test) for i in sorted(picked)]
    colors = plt.get_cmap("viridis").with_extremes(bad="black")
    figures = []
    for title in ("all in focus", "depth (m)"):
        figure, axes = plt.subplots(n, n, figsize=(3 * n, 3.2 * n), squeeze=False,
                                    layout="constrained")
        for panel in axes.flat:
            panel.axis("off")
        shown = None
        for panel, scene in zip(axes.flat, scenes):
            panel.set_title(scene["name"], fontsize=9)
            if title == "all in focus":
                panel.imshow(scene["aif"])
            else:
                shown = panel.imshow(np.ma.masked_invalid(scene["depth"]), cmap=colors,
                                     norm=LogNorm(0.4, 25))
        if shown is not None:
            bar = figure.colorbar(shown, ax=axes, fraction=0.03)
            ticks = [0.5, 1, 2, 4, 8, 16]
            bar.set_ticks(ticks, labels=[f"{t:g}" for t in ticks])
            bar.minorticks_off()
        figure.suptitle(title)
        figures.append(figure)
    return tuple(figures)


def save_sheet(scene_dir, out_path, unlock_test: bool = False) -> Path:
    """Save the scene's grid as a PNG."""
    figure = scene_figure(load_scene(scene_dir, unlock_test))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out_path, dpi=100)
    plt.close(figure)
    return out_path
