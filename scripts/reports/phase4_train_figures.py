"""Phase 4 Step 6: the training curves and the validation samples of one trained B. No GPU.

Run from the repo root, with the folder that train_correction.py wrote (the chosen lambda):
    python scripts/reports/phase4_train_figures.py runs/phase4/train/tv0_s0
Writes reports/figures/phase4_train_curves.png and reports/figures/phase4_val_samples.png, and prints
where A's error comes from (a constant offset per run, or local detail) and how much of it B removes.

The samples are evenly spaced in the list of validation runs, not picked by how they look. All
D maps are drawn only where the loss counts (the middles of valid patches); the map B added is drawn
everywhere, with the valid area outlined.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from bokehfid.correction_data import CorrectionDataset  # noqa: E402
from bokehfid.correction_net import load_checkpoint  # noqa: E402

BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#6b6a66"
BANDS = ((0, 8), (8, 33))
SAMPLES = 4


def read_log(folder: Path) -> dict:
    with (folder / "log.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return {key: np.array([float(row[key]) for row in rows]) for key in rows[0]}


def curves(folder: Path, best_epoch: int, out: Path):
    log, epoch = read_log(folder), None
    epoch = log["epoch"]
    figure, (weighted, plain) = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    weighted.plot(epoch, log["train_l1"], color=GREY, label="B, training scenes")
    weighted.plot(epoch, log["err_B"], color=BLUE, label="B, validation scenes")
    weighted.plot(epoch, log["err_A"], color=ORANGE, linestyle="--", label="A, validation scenes")
    weighted.set(xlabel="epoch", ylabel="weighted error of D (the loss)", title="The loss")
    for low, high in BANDS:
        plain.plot(epoch, log[f"mae_B_{low}_{high}"], label=f"B, D = {low}-{high}")
        plain.plot(epoch, log[f"mae_A_{low}_{high}"], linestyle="--", label=f"A, D = {low}-{high}")
    plain.set(xlabel="epoch", ylabel="plain error of D (validation)",
              title="Validation error by range of D")
    for axis in (weighted, plain):
        axis.axvline(best_epoch, color=GREY, linewidth=0.8, linestyle=":")
        axis.legend(frameon=False, fontsize=8)
        axis.spines[["top", "right"]].set_visible(False)
    weighted.text(best_epoch, weighted.get_ylim()[1], " saved epoch", fontsize=7, va="top",
                  color=GREY)
    figure.savefig(out, dpi=130)
    plt.close(figure)


def decompose(error, mask):
    """(mean square, share of it that is a constant offset per run), over the masked pixels."""
    total = float(error[mask].pow(2).mean())
    count = mask.flatten(1).sum(1).float()
    offsets = (error * mask).flatten(1).sum(1) / count.clamp(min=1)
    constant = float((count * offsets**2).sum() / count.sum())
    return total, constant / total


def samples(folder: Path, data_folder: Path, out: Path):
    model, info = load_checkpoint(folder / "best.pt")
    val = CorrectionDataset(data_folder, "val")
    r, aif, D, mask = (torch.stack(t) for t in zip(*(val[i] for i in range(len(val)))))
    with torch.no_grad():
        B = torch.cat([model(r[i:i + 12], aif[i:i + 12]) for i in range(0, len(val), 12)])
        A = model.g_inv(r)
    print(f"{folder.name}: epoch {info['epoch']}, {len(val)} validation runs, "
          f"{int(mask.sum())} masked pixels")

    for name, guess in (("A", A), ("B", B)):
        total, constant = decompose(guess - D, mask)
        print(f"  {name}: mean square error of D {total:.3f}; {constant:.0%} of it is a constant "
              f"offset per run, {1 - constant:.0%} varies inside the runs")
    added = (B - A)
    closer = ((B - D).abs() < (A - D).abs())[mask].float().mean()
    print(f"  what B added, in the valid area: mean {float(added[mask].mean()):+.2f}, std "
          f"{float(added[mask].std()):.2f}, B closer to the truth than A at {float(closer):.0%} "
          f"of the pixels")
    for index, name in enumerate(val.names):
        run = mask[index]
        if run.any():
            offset = float((added[index][run]).mean())
            print(f"    {name}: A's error {float((A[index] - D[index])[run].mean()):+.2f}, B added "
                  f"{offset:+.2f} on average", end="; " if (index + 1) % 3 else "\n")
    print()

    picks = np.linspace(0, len(val) - 1, SAMPLES).round().astype(int)
    figure, axes = plt.subplots(SAMPLES, 5, figsize=(14, 2.9 * SAMPLES), layout="constrained")
    for row, index in enumerate(picks):
        m = mask[index, 0].numpy()
        top = float(D[index][mask[index]].max())
        panels = [
            ("image", None, None, None),
            ("A: g_inv(r)", A[index, 0], "viridis", (0, top)),
            ("B", B[index, 0], "viridis", (0, top)),
            ("true D", D[index, 0], "viridis", (0, top)),
            ("B - A (what the network added)", added[index, 0], "RdBu_r", (-2, 2)),
        ]
        for axis, (title, values, cmap, limits) in zip(axes[row], panels):
            if values is None:
                axis.imshow(aif[index].permute(1, 2, 0).clamp(0, 1).numpy())
            else:
                shown = values.numpy()
                if title != panels[-1][0]:
                    shown = np.ma.masked_where(~m, shown)
                image = axis.imshow(shown, cmap=cmap, vmin=limits[0], vmax=limits[1])
                axis.set_facecolor("#cfcfcf")
                figure.colorbar(image, ax=axis, shrink=0.8)
                if title == panels[-1][0]:
                    axis.contour(m, levels=[0.5], colors="k", linewidths=0.5)
            axis.set_xticks([])
            axis.set_yticks([])
            axis.set_title(title + (f"   {val.names[index]}" if axis is axes[row][0] else ""),
                           fontsize=8, loc="left")
    figure.savefig(out, dpi=110)
    plt.close(figure)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "collect_wide")
    parser.add_argument("--out", type=Path, default=ROOT / "reports" / "figures")
    args = parser.parse_args(argv)
    best = json.loads((args.folder / "run.json").read_text(encoding="utf-8"))["best"]["epoch"]
    args.out.mkdir(parents=True, exist_ok=True)
    curves(args.folder, int(best), args.out / "phase4_train_curves.png")
    samples(args.folder, args.data, args.out / "phase4_val_samples.png")
    print(f"wrote {args.out / 'phase4_train_curves.png'} and {args.out / 'phase4_val_samples.png'}")


if __name__ == "__main__":
    main()
