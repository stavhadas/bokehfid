"""The overfit test (Phase 4 Step 5): error of D and roughness of the map, per epoch.

No GPU. Run from the repo root, with the folders that train_correction.py wrote:
    python scripts/reports/phase4_overfit_figure.py runs/phase4/train/overfit4_tv0_s0 \\
        [runs/phase4/train/overfit4_tv0.1_s0]
Writes reports/figures/phase4_overfit.png.
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
COLORS = ("#2a78d6", "#eb6834")
GREY = "#6b6a66"


def read(folder: Path) -> tuple[float, dict]:
    """(lambda, the columns of log.csv as lists of floats)."""
    lam = json.loads((folder / "run.json").read_text(encoding="utf-8"))["lam_tv"]
    with (folder / "log.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return lam, {key: [float(row[key]) for row in rows] for key in rows[0]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, default=ROOT / "reports/figures/phase4_overfit.png")
    args = parser.parse_args(argv)
    if len(args.folders) > len(COLORS):
        parser.error(f"at most {len(COLORS)} folders")
    runs = [read(folder) for folder in args.folders]

    figure, (error, rough) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for (lam, log), color in zip(runs, COLORS):
        error.plot(log["epoch"], log["mae_B"], color=color, lw=2, label=f"B, λ = {lam:g}")
        rough.plot(log["epoch"], log["val_tv"], color=color, lw=2, label=f"B, λ = {lam:g}")
        error.annotate(f"{log['mae_B'][-1]:.2f}", (log["epoch"][-1], log["mae_B"][-1]),
                       xytext=(0, 6), textcoords="offset points", ha="right", color="#333333")
    error.plot(runs[0][1]["epoch"], runs[0][1]["mae_A"], color=GREY, lw=1.5, ls="--",
               label="A with the old tiled curve")
    error.set(title="Error of D on the 4 training runs", ylabel="mean error (Genfocus units)")
    rough.set(title="Roughness of the predicted map",
              ylabel="mean jump between pixels (Genfocus units)")
    for axis in (error, rough):
        axis.set(xlabel="epoch", xlim=(0, None), ylim=(0, None))
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", color="#e6e5e1", lw=0.8)
        axis.set_axisbelow(True)
        axis.legend(frameon=False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.out, dpi=130)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
