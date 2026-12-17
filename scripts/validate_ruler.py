"""Phase 1 Step 6: measure every calibration scene and compare with the blur formula.

Run (no GPU needed):
    python scripts/validate_ruler.py                      # every scene in data/scenes/calib
    python scripts/validate_ruler.py --scenes points_00   # one scene first
Writes runs/phase1/ruler.csv and reports/figures/phase1_ruler.png and prints the error table.
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from bokehfid.validation import (  # noqa: E402
    COLUMNS,
    MIN_CONFIDENCE,
    SMALL_PX,
    format_summary,
    relative_error,
    summarise,
    validate_scene,
)

KIND_COLORS = {"points": "#257de0", "texture": "#f47230"}
SIDE_MARKERS = {"behind": "o", "front": "^"}
ERROR_LIMIT = 50  # percent; points beyond it are drawn on the edge
GRID, MUTED = "#e4e4e4", "#8a8a8a"


def plot(rows, path: Path):
    """Left: measured against expected. Right: signed relative error against expected."""
    used = [r for r in rows if r["used"] and r["expected"] > 0]
    figure, (scatter, errors) = plt.subplots(1, 2, figsize=(13, 5.6))
    off_scale = 0
    for kind, color in KIND_COLORS.items():
        for side, marker in SIDE_MARKERS.items():
            group = [r for r in used if r["kind"] == kind and r["side"] == side]
            if not group:
                continue
            expected = [r["expected"] for r in group]
            percent = [100 * relative_error(r) for r in group]
            off_scale += sum(abs(p) > ERROR_LIMIT for p in percent)
            style = {"marker": marker, "s": 26, "c": color, "alpha": 0.6, "linewidths": 0}
            scatter.scatter(expected, [r["measured"] for r in group], **style)
            errors.scatter(expected, [max(-ERROR_LIMIT, min(ERROR_LIMIT, p)) for p in percent],
                           **style)

    top = 1.05 * max([max(r["expected"], r["measured"]) for r in used], default=1.0)
    scatter.plot([0, top], [0, top], color=MUTED, linewidth=1, zorder=0)
    scatter.set(xlim=(0, top), ylim=(0, top), aspect="equal", xlabel="expected diameter (px)",
                ylabel="measured diameter (px)", title="Measured against expected (line: y = x)")

    errors.axhline(0, color=MUTED, linewidth=1, zorder=0)
    for level in (-5, 5):
        errors.axhline(level, color=MUTED, linewidth=1, linestyle="--", zorder=0)
    errors.axvline(SMALL_PX, color=MUTED, linewidth=1, linestyle=":", zorder=0)
    title = "Relative error (dashed: ±5%, dotted: 4 px)"
    if off_scale:
        title += f"\n{off_scale} points beyond ±{ERROR_LIMIT}% drawn on the edge"
    errors.set(xlim=(0, top), ylim=(-ERROR_LIMIT * 1.08, ERROR_LIMIT * 1.08),
               xlabel="expected diameter (px)", ylabel="(measured − expected) / expected (%)",
               title=title)

    for axes in (scatter, errors):
        axes.grid(color=GRID, linewidth=0.8)
        axes.set_axisbelow(True)
        axes.spines[["top", "right"]].set_visible(False)

    handles = [Line2D([], [], linestyle="", marker="s", color=color, label=kind)
               for kind, color in KIND_COLORS.items()]
    handles += [Line2D([], [], linestyle="", marker=marker, color=MUTED,
                       label=f"{side} focus") for side, marker in SIDE_MARKERS.items()]
    figure.legend(handles=handles, loc="lower center", ncols=4, frameon=False)
    dropped = sum(r["measured"] is not None and not r["used"] for r in rows)
    failed = sum(r["measured"] is None for r in rows)
    figure.suptitle(f"Ruler on Blender renders: {len(used)} measurements "
                    f"({dropped} patches under confidence {MIN_CONFIDENCE} and {failed} failed "
                    "discs not shown)")
    figure.tight_layout(rect=(0, 0.06, 1, 0.95))
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scenes", nargs="+", help="scene folder names (default: all)")
    parser.add_argument("--root", type=Path, default=REPO_ROOT / "data" / "scenes" / "calib")
    parser.add_argument("--csv", type=Path, default=REPO_ROOT / "runs" / "phase1" / "ruler.csv")
    parser.add_argument("--figure", type=Path,
                        default=REPO_ROOT / "reports" / "figures" / "phase1_ruler.png")
    args = parser.parse_args()

    if args.scenes:
        scenes = [args.root / name for name in args.scenes]
    else:
        # Cards and probe boards (Phase 2) have no ground-truth renders, so there is nothing to
        # validate on them.
        scenes = sorted(meta.parent for meta in args.root.glob("*/meta.json")
                        if json.loads(meta.read_text(encoding="utf-8"))["configs"])
    if not scenes:
        sys.exit(f"no rendered scenes in {args.root}")

    rows = []
    for scene in scenes:
        start = time.perf_counter()
        print(f"{scene.name} ...", flush=True)
        scene_rows = validate_scene(scene)
        print(f"{scene.name}: {len(scene_rows)} measurements in "
              f"{time.perf_counter() - start:.0f} s")
        rows += scene_rows

    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    plot(rows, args.figure)
    print()
    print(format_summary(summarise(rows)))
    print(f"\nwrote {args.csv}\nwrote {args.figure}")


if __name__ == "__main__":
    main()
