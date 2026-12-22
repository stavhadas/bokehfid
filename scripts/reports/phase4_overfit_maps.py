"""The overfit test (Phase 4 Step 5), the maps: does B fix whole patches, or only dots?

No GPU. Run from the repo root, with folders written by train_correction.py --overfit-n:
    python scripts/reports/phase4_overfit_maps.py runs/phase4/train/overfit4_e1000_lr3 \\
        runs/phase4/train/overfit4_e1000_lr3_tv01
Per run folder it loads best.pt, rebuilds the same N runs, and shows two of them: the true D, what A
asks for, what B asks for, and |B - D|, all only where the loss counts (the middles of valid
patches, in grey elsewhere). It prints the share of those pixels that B gets within 0.5, per run
and per range of D. Writes reports/figures/phase4_overfit_maps.png.
"""
import argparse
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

TOLERANCE = 0.5  # Genfocus units: the pass rule of the overfit test
SHOWN = (0, 2)  # which of the N runs to draw


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "collect_wide")
    parser.add_argument("--out", type=Path, default=ROOT / "reports/figures/phase4_overfit_maps.png")
    args = parser.parse_args(argv)

    data = CorrectionDataset(args.data, "train")
    figure, axes = plt.subplots(len(args.folders) * len(SHOWN), 4, squeeze=False,
                                figsize=(13, 3.2 * len(args.folders) * len(SHOWN)),
                                layout="constrained")
    row = 0
    for folder in args.folders:
        settings = json.loads((folder / "run.json").read_text(encoding="utf-8"))
        n = settings["overfit_n"]
        model, info = load_checkpoint(folder / "best.pt")
        r, aif, D, mask = (torch.stack(t) for t in zip(*(data[i] for i in range(n))))
        with torch.no_grad():
            B, A = model(r, aif), model.g_inv(r)
        error = (B - D).abs()
        label = f"lr {settings['lr']:g}, lambda {settings['lam_tv']:g}, epoch {info['epoch']}"
        for name, low, high in (("all", 0, 1e9), ("D 0-8", 0, 8), ("D 8-33", 8, 1e9)):
            area = mask & (D >= low) & (D < high)
            print(f"{folder.name} ({label}) {name}: {int(area.sum())} pixels, "
                  f"|B-D| mean {error[area].mean():.3f}, within {TOLERANCE}: "
                  f"{(error[area] < TOLERANCE).float().mean():.1%}, worst {error[area].max():.2f}")
        for index in SHOWN:
            m = mask[index, 0].numpy()
            top = float(D[index][mask[index]].max())
            panels = [("true D", D[index, 0], "viridis", top), ("A asks for", A[index, 0],
                      "viridis", top), ("B asks for", B[index, 0], "viridis", top),
                      ("|B - D|", error[index, 0], "magma", 2.0)]
            for axis, (title, values, cmap, high) in zip(axes[row], panels):
                shown = np.ma.masked_where(~m, values.numpy())
                image = axis.imshow(shown, cmap=cmap, vmin=0, vmax=high)
                axis.set_facecolor("#cfcfcf")
                axis.set_xticks([])
                axis.set_yticks([])
                axis.set_title(f"{title}" + (f"  ({label}, {data.names[index]})" if axis is axes[row][0]
                                             else ""), fontsize=8, loc="left")
                figure.colorbar(image, ax=axis, shrink=0.8)
            row += 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.out, dpi=120)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
