"""Phase 4: train Correction B on the collected runs (from collect_train.py).

Run from the repo root, in a GPU job:
    python scripts/train_correction.py --overfit-n 4 --epochs 300 --lam-tv 0   # Step 5, a test
    python scripts/train_correction.py --lam-tv 0.01                           # Step 6
Writes runs/phase4/train/<name>/:
    log.csv    per epoch: losses, and the validation error of D for B and for A on the same valid
               patches. err_*: weighted as in the loss. mae_*: plain, in Genfocus units, over
               everything and per range of D (mae_B_8_33 is D from 8 to 33)
    best.pt    the network with the lowest err_B on the validation scenes. Its r_max is the
               largest blur it was trained on
    run.json   settings and the best epoch
--overfit-n N trains and evaluates on the same N runs, without flips: mae_B must get close to 0, or
something is wrong. It covers the whole middle of each patch, not only its centre.

Training needs the untiled curve. The overfit test only checks the code, so it accepts any curve.
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from bokehfid.correction_data import CorrectionDataset  # noqa: E402
from bokehfid.correction_net import (  # noqa: E402
    CorrectionNet, correction_loss, count_parameters, save_checkpoint, weighted_error,
)
from bokehfid.io import save_run_meta  # noqa: E402
from bokehfid.response import ResponseCurve  # noqa: E402

# The curve refitted on the train scenes (Phase 3, Step 6): the A that B has to beat.
UNTILED_CURVE = REPO_ROOT / "reports/response/response_texture_untiled_train_c.json"
BANDS = ((0, 8), (8, 33))  # ranges of D, reported one by one. B stops at D = 33 (Phase 6 goes above)
COLUMNS = ("epoch", "train_loss", "train_l1", "train_tv", "val_loss", "val_tv", "err_B", "err_A",
           "mae_B", "mae_A", *(f"mae_{method}_{low}_{high}" for low, high in BANDS
                               for method in "BA"),
           "scale", "seconds")


def random_flips(batch, generator):
    """Mirror a whole batch left-right and up-down, each half of the time.

    All maps flip together, so every blur value stays on its own piece of the image.
    """
    for axis in (-1, -2):
        if torch.rand((), generator=generator) < 0.5:
            batch = [t.flip(axis) for t in batch]
    return batch


def train_epoch(model, loader, optimizer, scheduler, lam_tv, device, flips) -> dict:
    """Mean loss, l1 and tv over the epoch's batches."""
    model.train()
    sums = torch.zeros(3, device=device)
    for batch in loader:
        batch = [t.to(device) for t in batch]
        if flips is not None:
            batch = random_flips(batch, flips)
        r, aif, D, mask = batch
        losses = correction_loss(model(r, aif), D, mask, lam_tv)
        optimizer.zero_grad()
        losses[0].backward()
        optimizer.step()
        scheduler.step()
        sums += torch.stack([loss.detach() for loss in losses])
    return dict(zip(("train_loss", "train_l1", "train_tv"), (sums / len(loader)).tolist()))


@torch.no_grad()
def evaluate(model, loader, lam_tv, device) -> dict:
    """Error of D for B and for A, as a mean over all valid patches of all runs.

    A range of D without a valid patch gives nan.
    """
    model.eval()
    tv_sum, runs = 0.0, 0
    # Rows: the weighted error, the plain one, then the plain one per band. Columns: B and A.
    sums = torch.zeros(2 + len(BANDS), 2, device=device)
    pixels = torch.zeros(2 + len(BANDS), 1, device=device)
    for batch in loader:
        r, aif, D, mask = (t.to(device) for t in batch)
        D_hat = model(r, aif)
        # The last band includes its upper end, D = 33.
        bands = [mask & (D >= low) & ((D < high) | (high == BANDS[-1][1])) for low, high in BANDS]
        areas = [mask, mask, *bands]
        for column, guess in enumerate((D_hat, model.g_inv(r))):
            plain = (guess - D).abs()
            errors = [weighted_error(guess, D)] + [plain] * (1 + len(BANDS))
            sums[:, column] += torch.stack([(e * area).sum() for e, area in zip(errors, areas)])
        pixels[:, 0] += torch.stack([area.sum() for area in areas])
        tv_sum += float(correction_loss(D_hat, D, mask, 0.0)[2]) * len(r)
        runs += len(r)
    names = ["err_{}", "mae_{}", *(f"mae_{{}}_{low}_{high}" for low, high in BANDS)]
    result = {name.format(method): value for name, pair in zip(names, (sums / pixels).tolist())
              for method, value in zip("BA", pair)}
    tv = tv_sum / runs
    return {"val_loss": result["err_B"] + lam_tv * tv, "val_tv": tv, **result}


def band_report(row: dict) -> str:
    """One line per range of D: the plain validation error for B and for A."""
    return "\n".join(f"  D = {low}-{high}: B {row[f'mae_B_{low}_{high}']:.2f}, "
                     f"A {row[f'mae_A_{low}_{high}']:.2f}" for low, high in BANDS)


def load_curve(path: Path, any_curve: bool) -> ResponseCurve:
    if not path.is_file():
        sys.exit(f"missing {path}: the untiled curve comes from scripts/refit_untiled_A.py")
    curve = ResponseCurve.from_json(path)
    if not any_curve and (curve.option != "c" or curve.meta.get("tiled") is not False):
        sys.exit(f"{path}: training needs option c of the untiled curve")
    return curve


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lam-tv", type=float, default=0.01)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--base", type=int, default=32, help="channels of the first level")
    parser.add_argument("--depth", type=int, default=4, help="number of resolutions")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--overfit-n", type=int, default=0, help="test on this many runs")
    parser.add_argument("--data", type=Path, default=REPO_ROOT / "data" / "collect_wide")
    parser.add_argument("--curve", type=Path, default=UNTILED_CURVE)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "runs" / "phase4" / "train")
    parser.add_argument("--name", help="folder name (default: from the settings)")
    parser.add_argument("--wandb", action="store_true", help="also log to Weights & Biases")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    curve = load_curve(args.curve, any_curve=bool(args.overfit_n))

    train = CorrectionDataset(args.data, "train")
    r_max = train.r_max
    if args.overfit_n:
        if len(train) < args.overfit_n:
            sys.exit(f"only {len(train)} training runs in {args.data}, need {args.overfit_n}")
        names = train.names[:args.overfit_n]
        train = val = Subset(train, range(args.overfit_n))
        print(f"overfit test on {', '.join(names)}")
    else:
        val = CorrectionDataset(args.data, "val")
        if not len(train) or not len(val):
            sys.exit(f"need training and validation runs in {args.data}, "
                     f"found {len(train)} and {len(val)}")
        # The split is by scene. Check it, because an overlap would make validation look too good.
        scenes = [{name.rsplit("_", 1)[0] for name in side.names} for side in (train, val)]
        assert not scenes[0] & scenes[1], "a scene is in both train and val"
        for side, data in (("train", train), ("val", val)):
            print(f"{side}: {len(data)} runs, {data.n_valid} valid patches, blur up to "
                  f"{data.r_max:.0f} px"
                  + (f", without a valid patch: {', '.join(data.skipped)}" if data.skipped else ""))


    model = CorrectionNet(curve, args.base, args.depth).to(device)
    print(f"{count_parameters(model):,} parameters, on {device}")
    order = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(train, batch_size=args.batch, shuffle=True, generator=order)
    val_loader = DataLoader(val, batch_size=args.batch)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs * len(loader))
    flips = None if args.overfit_n else torch.Generator().manual_seed(args.seed + 1)

    name = args.name or (f"overfit{args.overfit_n}_" if args.overfit_n else "") + (
        f"tv{args.lam_tv:g}_s{args.seed}")
    folder = args.out / name
    folder.mkdir(parents=True, exist_ok=True)
    settings = {key: value for key, value in vars(args).items()}
    tracker = None
    if args.wandb:
        import wandb

        tracker = wandb.init(project="bokehfid", name=name,
                             config={key: str(value) for key, value in settings.items()})

    best = {"err_B": float("inf")}
    start = time.perf_counter()
    with (folder / "log.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        for epoch in range(1, args.epochs + 1):
            row = {"epoch": epoch,
                   **train_epoch(model, loader, optimizer, scheduler, args.lam_tv, device, flips),
                   **evaluate(model, val_loader, args.lam_tv, device),
                   "scale": model.scale.item(), "seconds": time.perf_counter() - start}
            writer.writerow(row)
            handle.flush()
            if tracker:
                tracker.log(row)
            if row["err_B"] < best["err_B"]:
                best = row
                save_checkpoint(folder / "best.pt", model, curve, base=args.base,
                                depth=args.depth, epoch=epoch, lam_tv=args.lam_tv, r_max=r_max)
            if epoch == 1 or epoch % max(args.epochs // 20, 1) == 0:
                print(f"epoch {epoch}: train l1 {row['train_l1']:.3f}, tv {row['train_tv']:.3f}; "
                      f"weighted error: B {row['err_B']:.3f}, A {row['err_A']:.3f}; plain: B "
                      f"{row['mae_B']:.3f}, A {row['mae_A']:.3f}", flush=True)
    if tracker:
        tracker.finish()
    save_run_meta(folder / "run.json", {
        **settings, "parameters": count_parameters(model), "device": device,
        "train_runs": len(train), "val_runs": len(val), "best": best, "last": row})
    print(f"best epoch {best['epoch']}: weighted error {best['err_B']:.3f} for B, "
          f"{best['err_A']:.3f} for A. Plain error of D (Genfocus units):\n{band_report(best)}\n"
          f"wrote {folder}")


if __name__ == "__main__":
    main()
