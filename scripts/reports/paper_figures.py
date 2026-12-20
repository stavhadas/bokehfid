"""New figures of reports/paper.md. No GPU and no BokehNet runs: reads saved runs and scene PNGs.

Run from the repo root: python scripts/reports/paper_figures.py [name ...]
Writes reports/figures/paper/<name>.png. Without names, draws them all.
"""
import ast
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from bokehfid.io import linear_to_srgb, load_image_float, srgb_to_linear  # noqa: E402
from bokehfid.measure import DEFAULT_D_GRID, disc_blur, measure_effective_blur  # noqa: E402
from bokehfid.optics import Camera, coc_diameter_px  # noqa: E402
from bokehfid.response import ResponseCurve, invert_response  # noqa: E402

OUT = ROOT / "reports/figures/paper"
CALIB = ROOT / "data/scenes/calib"
ONCE = ROOT / "runs/phase3/once"
SWEEP = ROOT / "runs/phase2/sweep"
BLUE, ORANGE, GREEN, GREY = "#2a7de1", "#f07030", "#00a080", "#777777"
INK = "#222222"
PALE = {BLUE: "#e3eefb", ORANGE: "#fdebe2", GREEN: "#dff3ee", GREY: "#f0f0f0"}
TILE_STARTS, TILE = (0, 448, 512), 512

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": False, "axes.axisbelow": True, "grid.color": "0.9"})


# --- small drawing helpers ---------------------------------------------------------------------

def canvas(width, height):
    """A blank axis in inches, for diagrams."""
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, width), ylim=(0, height))
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, text, color=GREY, size=11, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08",
                                fc=PALE[color], ec=color, lw=1.6))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK,
            fontweight="bold" if bold else "normal", linespacing=1.35)


def arrow(ax, start, end, color="#444444", dashed=False, bend=0.0):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=15, lw=1.6,
                                 color=color, linestyle="--" if dashed else "-",
                                 connectionstyle=f"arc3,rad={bend}", shrinkA=2, shrinkB=2))


def picture(ax, image, title="", size=11, **kwargs):
    ax.imshow(image, **kwargs)
    ax.set_title(title, fontsize=size)
    ax.set(xticks=[], yticks=[])
    for side in ax.spines.values():
        side.set_visible(False)


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=130, facecolor="white")
    plt.close(fig)


def once(suffix=""):
    run = ONCE / f"texture_00_f1.5_N1.8_s0{suffix}"
    readings = pd.read_csv(run / "readings.csv")
    readings["box"] = readings.box.apply(ast.literal_eval)
    with np.load(run / "maps.npz") as maps:
        maps = {key: maps[key] for key in maps}
    return run, pd.read_csv(run / "table.csv"), readings, maps


def plane_crop(readings, plane, side=180):
    boxes = np.array(list(readings[readings.plane == plane].box))
    x = int((boxes[:, 0].min() + boxes[:, 2].max() - side) // 2)
    y = int((boxes[:, 1].min() + boxes[:, 3].max() - side) // 2)
    return slice(y, y + side), slice(x, x + side)


# --- figures -----------------------------------------------------------------------------------

def system():
    fig, ax = canvas(12, 4.3)
    box(ax, 0.2, 2.75, 1.9, 1.0, "Blender scene\nexact geometry", GREY)
    box(ax, 2.75, 2.75, 1.9, 1.0, "depth + lens\n→ wanted blur r*", GREY)
    box(ax, 5.3, 2.75, 2.1, 1.0, "Correction A or B\n(our module)", ORANGE, bold=True)
    box(ax, 8.35, 2.0, 1.6, 1.75, "BokehNet\nFLUX + LoRA\n(frozen)", BLUE, bold=True)
    box(ax, 10.5, 2.4, 1.3, 1.0, "blurred\nimage", GREY)
    box(ax, 3.3, 1.5, 1.35, 0.8, "sharp image", GREY)
    box(ax, 8.35, 0.35, 3.45, 0.9, "the ruler: measures the blur r\nthat was really drawn", GREEN, bold=True)
    box(ax, 2.75, 0.35, 3.6, 0.8, "is r close to r*?", GREEN)
    arrow(ax, (2.1, 3.25), (2.75, 3.25))
    arrow(ax, (1.15, 2.75), (3.3, 1.9), bend=0.25)
    arrow(ax, (4.65, 3.25), (5.3, 3.25))
    arrow(ax, (7.4, 3.25), (8.35, 3.25))
    ax.text(7.87, 3.4, "map D", ha="center", fontsize=10.5)
    arrow(ax, (4.65, 1.95), (8.35, 2.3), bend=0.0)
    arrow(ax, (4.65, 2.1), (6.0, 2.75), bend=0.15)
    ax.text(5.95, 2.42, "B only", fontsize=10, ha="left")
    arrow(ax, (9.95, 2.9), (10.5, 2.9))
    arrow(ax, (11.15, 2.4), (11.15, 1.25))
    arrow(ax, (8.35, 0.78), (6.35, 0.78))
    arrow(ax, (3.0, 2.75), (3.0, 1.15), dashed=True)
    save(fig, "system")


def question():
    run, table, readings, _ = once()
    row = table.set_index("plane").loc[4]
    crop = plane_crop(readings, 4)
    images = [load_image_float(CALIB / "texture_00/aif.png"),
              load_image_float(CALIB / "texture_00/gt_f1.5_N1.8.png"),
              load_image_float(run / "out_none.png")]
    titles = ["sharp input", f"what a lens does: {row.r_GT:.1f} px of blur",
              f"what BokehNet drew: {row.r_none:.1f} px"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.85), layout="constrained")
    for ax, image, title in zip(axes, images, titles):
        picture(ax, image[crop], title, 12)
    save(fig, "question")


def lens():
    fig, axes = plt.subplots(3, 1, figsize=(10, 6.6), sharex=True, layout="constrained")
    f, focus, aperture = 1.0, 3.0, 0.8
    sensor = 1 / (1 / f - 1 / focus)
    cases = [(focus, GREEN, "in focus: the rays meet on the sensor, a point stays a point"),
             (8.0, BLUE, "behind the focus plane: the rays meet before the sensor, then spread again"),
             (1.9, ORANGE, "in front of the focus plane: the rays have not met yet")]
    for ax, (depth, color, text) in zip(axes, cases):
        meet = 1 / (1 / f - 1 / depth)
        for side in (-1, 1):
            at_sensor = side * aperture * (1 - sensor / meet)
            ax.plot([-depth, 0, sensor], [0, side * aperture, at_sensor], color=color, lw=1.8)
        radius = aperture * abs(1 - sensor / meet)
        ax.plot([0, 0], [-1, 1], color="0.55", lw=5, solid_capstyle="round")
        ax.plot([sensor, sensor], [-1, 1], color=INK, lw=2.5)
        ax.plot([-focus, -focus], [-1, 1], color="0.6", ls=":", lw=1.4)
        ax.plot([-depth], [0], "o", color=color, ms=9)
        if radius > 0.01:
            ax.annotate("", (sensor + 0.22, -radius), (sensor + 0.22, radius),
                        arrowprops=dict(arrowstyle="<->", color=INK, lw=1.5))
            ax.text(sensor + 0.4, 0, "blur disc,\ndiameter r*", va="center", fontsize=11)
        ax.set_title(text, loc="left", fontsize=11.5)
        ax.set(xlim=(-8.5, 3.4), ylim=(-1.15, 1.15))
        ax.axis("off")
    axes[0].text(-focus, -1.12, "focus plane", ha="center", va="top", fontsize=10.5, color="0.35")
    axes[0].text(0, -1.12, "lens", ha="center", va="top", fontsize=10.5, color="0.35")
    axes[0].text(sensor, -1.12, "sensor", ha="center", va="top", fontsize=10.5, color="0.35")
    axes[0].set_ylim(-1.5, 1.15)
    save(fig, "lens")


def blur_vs_depth():
    cam = Camera()
    depth = np.geomspace(0.5, 20, 600)
    disparity = np.linspace(0, 2, 400)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), sharey=True, layout="constrained")
    for N, color in ((1.8, BLUE), (2.8, ORANGE), (4.0, GREEN)):
        axes[0].plot(depth, coc_diameter_px(depth, 1.5, N, cam), color=color, lw=2)
        far = float(coc_diameter_px(np.inf, 1.5, N, cam))
        axes[0].text(20.6, far * 13.5 / 20 + far * 0.24, f"f/{N:g}", va="center", color=INK)
        with np.errstate(divide="ignore"):
            axes[1].plot(disparity, coc_diameter_px(1 / disparity, 1.5, N, cam), color=color, lw=2,
                         label=f"f/{N:g}")
        axes[1].plot([0], [far], "o", color=color, ms=7, clip_on=False)
    far = float(coc_diameter_px(np.inf, 1.5, 1.8, cam))
    axes[0].axhline(far, color="0.5", ls=":", lw=1.2)
    axes[0].text(3.2, far + 1, f"limit at f/1.8: {far:.1f} px", fontsize=10, color="0.35")
    axes[0].set(xscale="log", xlabel="object distance (m)", ylabel="wanted blur r* (px)",
                title="against depth: a curve", xlim=(0.5, 20), ylim=(0, 55))
    axes[0].set_xticks([0.5, 1, 1.5, 3, 5, 10, 20], ["0.5", "1", "1.5", "3", "5", "10", "20"])
    axes[0].minorticks_off()
    axes[1].set(xlabel="1 / distance (1/m);  0 = infinitely far", xlim=(0, 2),
                title="against 1/depth: straight lines")
    axes[1].legend(frameon=False, title="aperture")
    for ax in axes:
        ax.grid()
    save(fig, "blur_vs_depth")


def bokehnet():
    run, _, _, maps = once("_untiled")
    fig, ax = canvas(12, 4.6)
    for x, y, image, label, kw in (
            (0.2, 2.45, load_image_float(CALIB / "texture_00/aif.png"), "sharp image", {}),
            (0.2, 0.15, maps["D_none"], "defocus map D", dict(cmap="viridis")),
            (9.35, 1.1, load_image_float(run / "out_none.png"), "generated image", {})):
        side = 1.8 if x < 1 else 2.45
        inset = ax.inset_axes([x, y, side, side], transform=ax.transData)
        picture(inset, image, "", **kw)
        ax.text(x + side / 2, y + side + 0.08, label, ha="center", fontsize=10.5)
    box(ax, 2.75, 1.65, 1.35, 1.5, "VAE encoder\nimages →\ntokens", GREY)
    box(ax, 4.75, 1.2, 2.35, 2.4, "FLUX.1-dev\ntransformer (12B)\n+ BokehNet LoRA\n\n28 steps:\nnoise → image", BLUE, bold=True)
    box(ax, 7.65, 1.65, 1.2, 1.5, "VAE decoder\ntokens →\nimage", GREY)
    box(ax, 4.75, 4.0, 2.35, 0.45, "random noise (seed)", GREY, 10.5)
    box(ax, 4.75, 0.3, 2.35, 0.45, "fixed text prompt", GREY, 10.5)
    arrow(ax, (2.0, 3.3), (2.75, 2.7))
    arrow(ax, (2.0, 1.1), (2.75, 2.1))
    arrow(ax, (4.1, 2.4), (4.75, 2.4))
    arrow(ax, (7.1, 2.4), (7.65, 2.4))
    arrow(ax, (8.85, 2.4), (9.35, 2.4))
    arrow(ax, (5.92, 4.0), (5.92, 3.6))
    arrow(ax, (5.92, 0.75), (5.92, 1.2))
    save(fig, "bokehnet")


def tiles():
    _, table, _, maps = once()
    D = maps["D_none"]
    show = dict(cmap="viridis", vmin=0, vmax=float(D.max()))
    fig = plt.figure(figsize=(11.5, 5.4), layout="constrained")
    left, right = fig.subfigures(1, 2, width_ratios=(1, 1))
    ax = left.subplots()
    picture(ax, D, "the whole map D, with the tile edges", **show)
    for start in TILE_STARTS:
        for edge in (start, start + TILE):
            if 0 < edge < 1024:
                ax.axvline(edge, color="white", ls="--", lw=1.3)
                ax.axhline(edge, color="white", ls="--", lw=1.3)
    for line in table.itertuples():
        ys, xs = np.nonzero(np.abs(D - line.D_none) < 0.01)
        ax.text(np.median(xs), np.median(ys), f"plane {line.plane}\nD = {line.D_none:.1f}",
                ha="center", va="center", color="white" if line.D_none < 14 else "black")
    grid = right.subplots(3, 3)
    for row, y in zip(grid, TILE_STARTS):
        for small, x in zip(row, TILE_STARTS):
            part = D[y:y + TILE, x:x + TILE]
            picture(small, part, f"lowest D {part.min():.1f}", 10, **show)
    right.suptitle("what each of the 9 tiles sees", fontsize=11)
    save(fig, "tiles")


def predistortion():
    curve = ResponseCurve.from_json(ROOT / "reports/response/response_texture_c.json")
    wanted, naive = 20.0, 10.0
    asked = float(np.atleast_1d(invert_response(curve, np.array([wanted])))[0])
    got = float(np.atleast_1d(curve.predict(np.array([naive])))[0])
    D = np.linspace(8, 20, 200)
    fig, ax = plt.subplots(figsize=(8.6, 5), layout="constrained")
    ax.plot([10, 20], [20, 40], ":", color=GREY, lw=1.8)
    ax.plot(D, curve.predict(D), color=BLUE, lw=2.4)
    ax.text(17.3, 36.2, "the request as meant: r = 2D", color=INK, ha="right")
    ax.text(14.6, 22.8, "what BokehNet draws: g(D)", color=INK)
    ax.plot([naive, naive, 5], [12, got, got], color=GREY, lw=1.6)
    ax.plot([5, asked, asked], [wanted, wanted, 12], color=ORANGE, lw=2)
    ax.plot([naive], [got], "o", color=GREY, ms=8)
    ax.plot([asked], [wanted], "o", color=ORANGE, ms=8)
    ax.text(5.15, got - 0.35, f"without correction we get {got:.1f} px", va="top", fontsize=10)
    ax.text(5.15, wanted + 0.35, "we want 20 px", va="bottom", fontsize=10)
    ax.text(naive - 0.12, 12.3, "ask D = 10", ha="right", fontsize=10)
    ax.text(asked + 0.12, 12.3, f"Correction A: ask D = {asked:.1f}", fontsize=10)
    ax.set(xlim=(5, 20), ylim=(12, 40), xlabel="requested D (Genfocus units)",
           ylabel="blur (px)", title="Predistortion: read the measured curve backwards (tiled curve)")
    ax.grid()
    save(fig, "predistortion")


def data():
    fig = plt.figure(figsize=(11.5, 6.4), layout="constrained")
    top, bottom = fig.subfigures(2, 1)
    top.suptitle("Calibration: simple scenes for measuring (Phases 1 to 3)", fontsize=12)
    items = [("points_00/aif.png", "point lights, sharp"),
             ("points_00/gt_f1.5_N1.8.png", "point lights, Blender's lens"),
             ("texture_00/aif.png", "textured planes"), ("card_00/aif.png", "texture card (bark)"),
             ("card_01/aif.png", "texture card (brick)")]
    for ax, (name, title) in zip(top.subplots(1, 5), items):
        image = load_image_float(CALIB / name)
        if name.startswith("points"):  # tiny dots vanish when the picture is shrunk
            size = 256
            image = image.reshape(size, 4, size, 4, 3).max((1, 3))
        picture(ax, image, title, 10)
    bottom.suptitle("Training: random scenes for Correction B (Phase 4)", fontsize=12)
    for i, ax in enumerate(bottom.subplots(1, 5)):
        sheet = load_image_float(ROOT / f"runs/phase4/browse/train_{i:04d}.png")
        picture(ax, sheet[66:405, 52:391], f"train_{i:04d}", 10)
    save(fig, "data")


def ruler():
    folder = SWEEP / "card_00_grid_sh0_s0"
    rows = pd.read_csv(folder / "samples.csv").set_index("region")
    row = rows.loc["cell_12"]
    sharp = srgb_to_linear(load_image_float(CALIB / "card_00/aif.png"))
    output = srgb_to_linear(load_image_float(folder / "output.png"))
    x0, y0 = int(row.x - 50), int(row.y - 50)
    window = (slice(y0, y0 + 101), slice(x0, x0 + 101))
    result = measure_effective_blur(sharp, output, (x0, y0, x0 + 101, y0 + 101))
    best = result["d_eff"]
    fig = plt.figure(figsize=(11.5, 6.2), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=(1, 1.15))
    shown = [(sharp[window], "sharp input"), (disc_blur(sharp, 6.0)[window], "trial: 6 px"),
             (disc_blur(sharp, best)[window], f"best trial: {best:.1f} px"),
             (disc_blur(sharp, 40.0)[window], "trial: 40 px"),
             (output[window], "BokehNet's output")]
    for ax, (image, title) in zip(top.subplots(1, 5), shown):
        picture(ax, np.clip(linear_to_srgb(np.clip(image, 0, 1)), 0, 1), title, 11)
    ax = bottom.subplots()
    errors = result["err_curve"] / np.median(result["err_curve"])
    ax.plot(DEFAULT_D_GRID, errors, color=BLUE, lw=2)
    ax.plot([best], [np.interp(best, DEFAULT_D_GRID, errors)], "o", color=ORANGE, ms=9)
    ax.annotate(f"r = {best:.1f} px\nconfidence {result['confidence']:.2f}",
                (best, np.interp(best, DEFAULT_D_GRID, errors)), (28, 0.22), va="center",
                arrowprops=dict(arrowstyle="-", color="0.5"))
    ax.set(xlabel="trial blur diameter (px)", ylabel="error\n(1 = median over all trials)",
           xlim=(0, 120), ylim=(0, None))
    ax.grid()
    print(f"  ruler: r {best:.2f} (saved {row.r:.2f}), confidence {result['confidence']:.3f}")
    save(fig, "ruler")


def learn_inverse():
    fig, ax = canvas(12, 5.2)
    for y, title in ((3.95, "1. Collect\n(BokehNet runs)"), (2.25, "2. Train\n(no BokehNet)"),
                     (0.5, "3. Use")):
        ax.text(0.15, y + 0.4, title, fontsize=11.5, fontweight="bold", va="center")
    box(ax, 2.3, 3.95, 2.2, 0.8, "map we ask for: D\n+ image", GREY)
    box(ax, 5.3, 3.95, 1.9, 0.8, "BokehNet", BLUE, bold=True)
    box(ax, 8.0, 3.95, 1.3, 0.8, "the ruler", GREEN)
    box(ax, 10.0, 3.95, 1.8, 0.8, "blur we got: r", GREY)
    box(ax, 2.3, 2.25, 2.2, 0.8, "blur we got: r\n+ image", GREY)
    box(ax, 5.3, 2.25, 1.9, 0.8, "network C", ORANGE, bold=True)
    box(ax, 8.0, 2.25, 1.3, 0.8, "guess: $\\hat{D}$", GREY)
    box(ax, 10.0, 2.25, 1.8, 0.8, "loss: how far is\n$\\hat{D}$ from D?", GREY)
    box(ax, 2.3, 0.5, 2.2, 0.8, "blur we want: r*\n+ image", GREY)
    box(ax, 5.3, 0.5, 1.9, 0.8, "network C\n(trained)", ORANGE, bold=True)
    box(ax, 8.0, 0.5, 1.3, 0.8, "map to\nask for: $\\hat{D}$", GREY)
    box(ax, 10.0, 0.5, 1.8, 0.8, "BokehNet", BLUE, bold=True)
    for y in (4.35, 2.65, 0.9):
        for a, b in ((4.5, 5.3), (7.2, 8.0), (9.3, 10.0)):
            arrow(ax, (a, y), (b, y))
    arrow(ax, (10.9, 2.25), (6.25, 2.25), color=ORANGE, dashed=True, bend=-0.16)
    ax.text(8.6, 1.6, "update the weights", ha="center", fontsize=10.5)
    save(fig, "learn_inverse")


def unet():
    fig, ax = canvas(12, 5.6)
    sizes, channels = (256, 128, 64, 32), (32, 64, 128, 256)
    heights, widths = (1.05, 0.85, 0.65, 0.5), (0.35, 0.5, 0.7, 1.0)
    down_x, up_x, ys = (2.35, 3.2, 4.2), (8.15, 7.1, 5.95), (3.95, 2.75, 1.75)
    box(ax, 0.15, 3.85, 1.65, 1.25, "input, 256×256\nblur map r\n+ RGB image", GREY)
    for i in range(3):
        for x in (down_x[i], up_x[i]):
            ax.add_patch(Rectangle((x, ys[i]), widths[i], heights[i], fc=PALE[ORANGE], ec=ORANGE, lw=1.6))
            ax.text(x + widths[i] / 2, ys[i] - 0.07, f"{channels[i]} ch", ha="center", va="top", fontsize=9.5)
        mid = ys[i] + heights[i] / 2
        arrow(ax, (down_x[i] + widths[i], mid), (up_x[i], mid), color=GREY, dashed=True)
        ax.text((down_x[i] + widths[i] + up_x[i]) / 2, mid + 0.06, f"skip, {sizes[i]}×{sizes[i]}",
                ha="center", va="bottom", fontsize=9.5)
    ax.add_patch(Rectangle((4.95, 0.75), widths[3], heights[3], fc=PALE[ORANGE], ec=ORANGE, lw=1.6))
    ax.text(5.45, 1.0, "32×32", ha="center", va="center", fontsize=9.5)
    ax.text(5.45, 0.68, "256 ch", ha="center", va="top", fontsize=9.5)
    arrow(ax, (1.8, 4.47), (down_x[0], 4.47))
    for i in range(2):
        arrow(ax, (down_x[i] + widths[i], ys[i] + 0.15), (down_x[i + 1], ys[i + 1] + heights[i + 1] - 0.1), ORANGE)
        arrow(ax, (up_x[i + 1] + widths[i + 1], ys[i + 1] + heights[i + 1] - 0.1), (up_x[i], ys[i] + 0.15), ORANGE)
    arrow(ax, (down_x[2] + widths[2] / 2, ys[2] - 0.25), (4.95, 1.0), ORANGE)
    arrow(ax, (5.95, 1.0), (up_x[2] + widths[2] / 2, ys[2] - 0.25), ORANGE)
    box(ax, 9.0, 4.12, 1.15, 0.7, "× scale\n(learned)", GREY, 10)
    arrow(ax, (8.5, 4.47), (9.0, 4.47))
    ax.text(10.62, 4.47, "+", ha="center", va="center", fontsize=20,
            bbox=dict(boxstyle="circle,pad=0.12", fc="white", ec=INK, lw=1.6))
    arrow(ax, (10.15, 4.47), (10.36, 4.47))
    box(ax, 11.05, 4.12, 0.8, 0.7, "map\n$\\hat{D}$", GREY)
    arrow(ax, (10.88, 4.47), (11.05, 4.47))
    box(ax, 4.4, 5.05, 2.1, 0.45, "Correction A: g⁻¹(r), frozen", BLUE, 10)
    ax.patches[-1].set_width(2.5)
    ax.texts[-1].set_x(5.65)
    arrow(ax, (0.97, 5.1), (4.4, 5.28), BLUE, bend=-0.08)
    arrow(ax, (6.9, 5.28), (10.62, 4.75), BLUE, bend=-0.2)
    ax.text(0.15, 0.35, "orange: learned, about 1.9M parameters\nblue: the residual path, fixed",
            fontsize=10.5, va="bottom")
    save(fig, "unet")


def texture_strip():
    sharp = load_image_float(CALIB / "card_00/aif.png")
    samples = pd.read_csv(ROOT / "runs/phase2/samples.csv")
    window = (slice(382, 642), slice(382, 642))
    levels = (10, 30, 50, 65, 80, 100)
    fig, axes = plt.subplots(1, 7, figsize=(13, 2.5), layout="constrained")
    picture(axes[0], sharp[window], "sharp input\n", 11)
    for ax, level in zip(axes[1:], levels):
        name = f"card_00_const_L{level}_s0"
        part = samples[(samples.run_id == name) & (samples.region == "cell_11")].r.iloc[0]
        got = "too flat to measure" if np.isnan(part) else f"{part:.0f} px"
        picture(ax, load_image_float(SWEEP / name / "output.png")[window],
                f"wanted {2 * level} px\n{got}" if np.isnan(part) else f"wanted {2 * level} px\ngot {got}", 11)
    save(fig, "texture_strip")


def closed_loop_errors():
    tables = {"tiled": once()[1], "untiled": once("_untiled")[1]}
    styles = [("tiled", "none", "tiled, no correction", "o", "white", BLUE),
              ("tiled", "A", "tiled, Correction A", "o", BLUE, BLUE),
              ("untiled", "none", "untiled, no correction", "s", "white", ORANGE),
              ("untiled", "A", "untiled, A (made from the tiled curve)", "s", ORANGE, ORANGE)]
    fig, ax = plt.subplots(figsize=(10.5, 4.7), layout="constrained")
    order = tables["tiled"].sort_values("r_star").reset_index(drop=True)
    for k, (mode, method, label, marker, face, color) in enumerate(styles):
        table = tables[mode].set_index("plane").loc[order.plane]
        error = (table[f"r_{method}"] - table.r_star).to_numpy()
        y = np.arange(5) + (1.5 - k) * 0.17
        ax.hlines(y, 0, error, color=color, lw=1.4, alpha=0.6)
        ax.plot(error, y, marker, mfc=face, mec=color, mew=1.8, ms=8, label=label)
        print(f"  {label}: mean |error| {np.abs(error).mean():.2f}, median "
              f"{np.median(np.abs(error)):.2f}, bias {error.mean():+.2f}")
    ax.axvline(0, color=INK, lw=1.2)
    ax.set_yticks(range(5), [f"plane {r.plane}: r* = {r.r_star:.0f} px" for r in order.itertuples()])
    ax.set_xlabel("error r − r* (px):   left = too little blur,   right = too much")
    ax.grid(axis="x")
    ax.legend(frameon=False, loc="upper left")
    save(fig, "closed_loop_errors")


def timeline():
    steps = [("Phase 0", "BokehNet accepts\nour own maps", GREY),
             ("Phase 1", "the ruler works:\n0.1% on texture", GREEN),
             ("Phase 2", "point lights are\nnever blurred\n→ texture only", ORANGE),
             ("Phase 2", "response curve:\nabout 15% too\nlittle blur (tiled)", GREEN),
             ("Phase 3", "closed loop fails\nwith tiles\n→ go untiled", ORANGE),
             ("Phase 3", "without tiles: 1 px\noff. A fixes the\nbias", GREEN),
             ("Phase 4", "240 new runs:\nuntiled blurs too\nmuch → fix both", ORANGE),
             ("Phases 4, 5", "train B, then\nthe locked test", BLUE)]
    fig, ax = canvas(14.9, 2.5)
    for i, (phase, text, color) in enumerate(steps):
        x = 0.15 + i * 1.84
        box(ax, x, 0.6, 1.66, 1.1, text, color, 10)
        ax.text(x + 0.83, 1.82, phase, ha="center", fontsize=10.5, fontweight="bold")
        if i:
            arrow(ax, (x - 0.2, 1.15), (x + 0.02, 1.15))
    ax.text(0.15, 0.2, "green: result     orange: a result that changed the plan     blue: next",
            fontsize=10.5)
    save(fig, "timeline")


def one_scene():
    shutil.copyfile(ROOT / "runs/phase4/one_scene/train_0000_0.png", OUT / "one_scene.png")


FIGURES = [system, question, lens, blur_vs_depth, bokehnet, tiles, predistortion, data, ruler,
           learn_inverse, unet, texture_strip, closed_loop_errors, timeline, one_scene]


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    wanted = sys.argv[1:]
    for figure in FIGURES:
        if not wanted or figure.__name__ in wanted:
            print(figure.__name__)
            figure()
