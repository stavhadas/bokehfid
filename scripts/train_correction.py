"""Phase 4: train Correction B on the collected runs (from collect_train.py).

Run from the repo root, in a GPU job:
    python scripts/train_correction.py --overfit-n 4 --epochs 300 --lam-tv 0   # Step 5, a test
    python scripts/train_correction.py --lam-tv 0.01                           # Step 6
    python scripts/train_correction.py --kind forward                          # B, second form
    python scripts/train_correction.py --kind forward --data data/collect_tiled   # tiled
Two kinds of B:
    inverse  (the first B, correction_net.py) map from blur: D = g_inv(r) + delta(r, image)
    forward  (forward_net.py) blur from map: r = g(D) + delta(D, image [, tiles' lowest D]),
             inverted at use time. No smoothness term (--lam-tv is ignored). Tiled runs use the
             Phase 3 tile model as the baseline (--tile-model), so "A" is the tile-aware A
Writes runs/phase4/train/<name>/:
    log.csv    per epoch: losses, and the validation error of B and of A's curve alone on the same
               valid patches. err_*: weighted as in the loss. mae_*: plain, over everything and per
               band. inverse: error of D (Genfocus units), bands of D (mae_B_8_33 is D from 8 to
               33). forward: error of the predicted blur r (px), bands of r as in the closed loop
               (mae_B_13_30 is r from 13 to 30 px); "A" there is g(D), what Correction A assumes (tiled: the
               tile model's prediction from D and the tiles' lowest D)
    best.pt    the network with the lowest err_B on the validation scenes. Its r_max is the
               largest blur it was trained on
    run.json   settings and the best epoch
--overfit-n N trains and evaluates on the same N runs, without flips: mae_B must get close to 0, or
something is wrong. It covers the whole middle of each patch, not only its centre.

Tiled and untiled runs never mix. The data folder says which, and the curve must match: untiled
runs need the untiled curve refitted on the train scenes, tiled runs the tiled card curve (which
the tile-aware A starts from) and the tile model of Phase 3, fitted on the calibration scenes. The
overfit test only checks the code, so it accepts any curve. The inverse kind is untiled only.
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

from bokehfid import correction_net as inverse_net  # noqa: E402
from bokehfid import forward_net  # noqa: E402
from bokehfid.correction import TileModel  # noqa: E402
from bokehfid.correction_data import CorrectionDataset  # noqa: E402
from bokehfid.io import save_run_meta  # noqa: E402
from bokehfid.response import ResponseCurve  # noqa: E402

# The curve refitted on the train scenes (Phase 3, Step 6): the A that untiled B has to beat.
UNTILED_CURVE = REPO_ROOT / "reports/response/response_texture_untiled_train_c.json"
TILED_CURVE = REPO_ROOT / "reports/response/response_texture_c.json"  # the tiled card curve
TILE_MODEL = REPO_ROOT / "reports/response/tile_model.json"  # Phase 3 Step 7, tiled B's base
# Bands reported one by one. inverse: of D (B stops at D = 33; Phase 6 goes above).
# forward: of r in px, the closed loop's bands up to 56 px.
BANDS = {"inverse": ((0, 8), (8, 33)), "forward": ((2, 13), (13, 30), (30, 56))}
UNIT = {"inverse": "D (Genfocus units)", "forward": "r (px)"}


def columns(kind: str) -> tuple:
    return ("epoch", "train_loss", "train_l1", "train_tv", "val_loss", "val_tv", "err_B", "err_A",
            "mae_B", "mae_A", *(f"mae_{method}_{low}_{high}" for low, high in BANDS[kind]
                                for method in "BA"),
            "scale", "seconds")


COLUMNS = columns("inverse")


def random_flips(batch, generator):
    """Mirror a whole batch left-right and up-down, each half of the time.

    All maps flip together, so every blur value stays on its own piece of the image.
    """
    for axis in (-1, -2):
        if torch.rand((), generator=generator) < 0.5:
            batch = [t.flip(axis) for t in batch]
    return batch


def outputs(model, batch, kind: str):
    """(B's answer, A's answer, the measured truth, mask) for one batch.

    inverse: answers are maps D, the truth is the D that was asked. forward: answers are blurs r,
    the truth is the measured r, and A's answer is the blur Correction A assumes: g(D), or for a
    tiled model the tile model's prediction from D and the tiles' lowest D.
    """
    r, aif, D, mask, *tile = batch
    if kind == "inverse":
        return model(r, aif), model.g_inv(r), D, mask
    return model(D, aif, *tile), model.baseline(D, *tile), r, mask


def losses(model, batch, kind: str, lam_tv: float):
    """(total, l1, tv) of one batch."""
    guess, _, truth, mask = outputs(model, batch, kind)
    if kind == "inverse":
        return inverse_net.correction_loss(guess, truth, mask, lam_tv)
    l1 = forward_net.forward_loss(guess, truth, mask)
    return l1, l1, torch.zeros_like(l1)


def train_epoch(model, loader, optimizer, scheduler, lam_tv, device, flips,
                kind: str = "inverse") -> dict:
    """Mean loss, l1 and tv over the epoch's batches."""
    model.train()
    sums = torch.zeros(3, device=device)
    for batch in loader:
        batch = [t.to(device) for t in batch]
        if flips is not None:
            batch = random_flips(batch, flips)
        parts = losses(model, batch, kind, lam_tv)
        optimizer.zero_grad()
        parts[0].backward()
        optimizer.step()
        scheduler.step()
        sums += torch.stack([part.detach() for part in parts])
    return dict(zip(("train_loss", "train_l1", "train_tv"), (sums / len(loader)).tolist()))


@torch.no_grad()
def evaluate(model, loader, lam_tv, device, kind: str = "inverse") -> dict:
    """Error of B and of A, as a mean over all valid patches of all runs.

    A band without a valid patch gives nan.
    """
    model.eval()
    bands_of = BANDS[kind]
    weighted = inverse_net.weighted_error if kind == "inverse" else forward_net.weighted_error
    tv_sum, runs = 0.0, 0
    # Rows: the weighted error, the plain one, then the plain one per band. Columns: B and A.
    sums = torch.zeros(2 + len(bands_of), 2, device=device)
    pixels = torch.zeros(2 + len(bands_of), 1, device=device)
    for batch in loader:
        batch = [t.to(device) for t in batch]
        guess, base, truth, mask = outputs(model, batch, kind)
        # The last band includes its upper end (D = 33, r = 56).
        bands = [mask & (truth >= low) & ((truth < high) | ((truth == high) & (high == bands_of[-1][1])))
                 for low, high in bands_of]
        areas = [mask, mask, *bands]
        for column, answer in enumerate((guess, base)):
            plain = (answer - truth).abs()
            errors = [weighted(answer, truth)] + [plain] * (1 + len(bands_of))
            sums[:, column] += torch.stack([(e * area).sum() for e, area in zip(errors, areas)])
        pixels[:, 0] += torch.stack([area.sum() for area in areas])
        if kind == "inverse":
            tv_sum += float(inverse_net.correction_loss(guess, truth, mask, 0.0)[2]) * len(guess)
        runs += len(guess)
    names = ["err_{}", "mae_{}", *(f"mae_{{}}_{low}_{high}" for low, high in bands_of)]
    result = {name.format(method): value for name, pair in zip(names, (sums / pixels).tolist())
              for method, value in zip("BA", pair)}
    tv = tv_sum / runs
    return {"val_loss": result["err_B"] + lam_tv * tv, "val_tv": tv, **result}


def band_report(row: dict, kind: str = "inverse") -> str:
    """One line per band: the plain validation error for B and for A."""
    letter = "D" if kind == "inverse" else "r"
    return "\n".join(f"  {letter} = {low}-{high}: B {row[f'mae_B_{low}_{high}']:.2f}, "
                     f"A {row[f'mae_A_{low}_{high}']:.2f}" for low, high in BANDS[kind])


def load_curve(path: Path, any_curve: bool, tiled: bool = False) -> ResponseCurve:
    if not path.is_file():
        sys.exit(f"missing {path}: the untiled curve comes from scripts/refit_untiled_A.py")
    curve = ResponseCurve.from_json(path)
    mode = "tiled" if tiled else "untiled"
    if not any_curve and (curve.option != "c" or curve.meta.get("tiled") is not tiled):
        sys.exit(f"{path}: training on {mode} runs needs option c of the {mode} curve")
    return curve


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--kind", choices=sorted(BANDS), default="inverse",
                        help="inverse: the first B; forward: B, second form")
    parser.add_argument("--lam-tv", type=float, default=0.01)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--base", type=int, default=32, help="channels of the first level")
    parser.add_argument("--depth", type=int, default=4, help="number of resolutions")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--overfit-n", type=int, default=0, help="test on this many runs")
    parser.add_argument("--data", type=Path, default=REPO_ROOT / "data" / "collect_wide")
    parser.add_argument("--curve", type=Path,
                        help="default: the untiled train curve, or for tiled runs the tiled card curve")
    parser.add_argument("--tile-model", type=Path, default=TILE_MODEL,
                        help="tiled runs: the tile model that is the baseline (default: Phase 3's)")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "runs" / "phase4" / "train")
    parser.add_argument("--name", help="folder name (default: from the settings)")
    parser.add_argument("--wandb", action="store_true", help="also log to Weights & Biases")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.kind == "forward":
        args.lam_tv = 0.0

    train = CorrectionDataset(args.data, "train")
    tiled, r_max = train.tiled, train.r_max
    if tiled and args.kind == "inverse":
        sys.exit("the inverse B is untiled only; use --kind forward for tiled runs")
    curve_path = args.curve or (TILED_CURVE if tiled else UNTILED_CURVE)
    curve = load_curve(curve_path, any_curve=bool(args.overfit_n), tiled=tiled)
    print(f"{'tiled' if tiled else 'untiled'} runs in {args.data}; curve {curve_path}")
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

    tile_model = None
    if tiled:
        if not args.tile_model.is_file():
            sys.exit(f"missing {args.tile_model}: tiled B starts from the tile model of Phase 3 "
                     "(scripts/fit_tile_model.py)")
        tile_model = TileModel.from_json(args.tile_model)
        print(f"tile model {args.tile_model}")
    if args.kind == "inverse":
        model, saver = inverse_net.CorrectionNet(curve, args.base, args.depth), inverse_net
    else:
        model = forward_net.ForwardNet(curve, tiled, args.base, args.depth, tile_model)
        saver = forward_net
    model = model.to(device)
    print(f"{args.kind} B, {inverse_net.count_parameters(model):,} parameters, on {device}")
    order = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(train, batch_size=args.batch, shuffle=True, generator=order)
    val_loader = DataLoader(val, batch_size=args.batch)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs * len(loader))
    flips = None if args.overfit_n else torch.Generator().manual_seed(args.seed + 1)

    prefix = (f"overfit{args.overfit_n}_" if args.overfit_n else "")
    name = args.name or prefix + (f"fwd{'_tiled' if tiled else ''}_s{args.seed}"
                                  if args.kind == "forward" else f"tv{args.lam_tv:g}_s{args.seed}")
    folder = args.out / name
    folder.mkdir(parents=True, exist_ok=True)
    settings = {**vars(args), "curve": curve_path, "tiled": tiled,
                "tile_model": args.tile_model if tiled else None}
    tracker = None
    if args.wandb:
        import wandb

        tracker = wandb.init(project="bokehfid", name=name,
                             config={key: str(value) for key, value in settings.items()})

    best = {"err_B": float("inf")}
    start = time.perf_counter()
    with (folder / "log.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns(args.kind))
        writer.writeheader()
        for epoch in range(1, args.epochs + 1):
            row = {"epoch": epoch,
                   **train_epoch(model, loader, optimizer, scheduler, args.lam_tv, device, flips,
                                 args.kind),
                   **evaluate(model, val_loader, args.lam_tv, device, args.kind),
                   "scale": model.scale.item(), "seconds": time.perf_counter() - start}
            writer.writerow(row)
            handle.flush()
            if tracker:
                tracker.log(row)
            if row["err_B"] < best["err_B"]:
                best = row
                saver.save_checkpoint(folder / "best.pt", model, curve, base=args.base,
                                      depth=args.depth, epoch=epoch, lam_tv=args.lam_tv,
                                      r_max=r_max)
            if epoch == 1 or epoch % max(args.epochs // 20, 1) == 0:
                print(f"epoch {epoch}: train l1 {row['train_l1']:.3f}, tv {row['train_tv']:.3f}; "
                      f"weighted error: B {row['err_B']:.3f}, A {row['err_A']:.3f}; plain: B "
                      f"{row['mae_B']:.3f}, A {row['mae_A']:.3f}", flush=True)
    if tracker:
        tracker.finish()
    save_run_meta(folder / "run.json", {
        **settings, "parameters": inverse_net.count_parameters(model), "device": device,
        "train_runs": len(train), "val_runs": len(val), "best": best, "last": row})
    print(f"best epoch {best['epoch']}: weighted error {best['err_B']:.3f} for B, "
          f"{best['err_A']:.3f} for A. Plain error of {UNIT[args.kind]}:\n"
          f"{band_report(best, args.kind)}\nwrote {folder}")


if __name__ == "__main__":
    main()
