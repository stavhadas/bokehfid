import csv
import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from bokehfid.correction import correct_A, correct_B  # noqa: E402
from bokehfid.correction_data import CorrectionDataset, grid_to_map  # noqa: E402
from bokehfid.correction_net import (  # noqa: E402
    CorrectionNet, UNetSmall, correction_loss, count_parameters, load_checkpoint, save_checkpoint,
    weighted_error,
)
from bokehfid.response import ResponseCurve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CURVE_PATH = ROOT / "reports/response/response_texture_c.json"
CURVE = ResponseCurve.from_json(CURVE_PATH)


def inputs(n=2, size=64):
    torch.manual_seed(0)
    return torch.rand(n, 1, size, size) * 60, torch.rand(n, 3, size, size)


def test_size_and_shapes():
    assert 1e6 < count_parameters(UNetSmall()) < 2e6
    r, aif = inputs(size=256)
    assert CorrectionNet(CURVE)(r, aif).shape == (2, 1, 256, 256)


def test_g_inv_is_correction_A():
    r = np.concatenate([np.linspace(0, 200, 5000), CURVE.iso_y, [CURVE.r_sharp]])
    ours = CorrectionNet(CURVE, base=4).g_inv(torch.tensor(r, dtype=torch.float32))
    # Not right at the ends, where float32 and float64 may round to different sides.
    inner = np.abs(r - CURVE.r_sharp) > 1e-3
    assert ours.numpy()[inner] == pytest.approx(correct_A(r, CURVE)[inner], abs=1e-3)


def test_without_delta_B_equals_A():
    r, aif = inputs()
    model = CorrectionNet(CURVE, base=4)  # a new network starts out equal to A
    assert torch.equal(model(r, aif), model.g_inv(r))


def test_a_new_network_learns_a_content_dependent_offset_quickly():
    """The overfit test failed when delta started small and noisy: it learned far too slowly.

    Two 64 px samples where A is off by +6 on one image and by -4 on the other, over a full mask.
    The network has to see the image to know which. A alone is off by 5 on average. After 300 steps
    this tiny network, with the new start, is at about 0.65; with the old start (scale 0.1, random
    last layer) it was still at 2.6.
    """
    torch.manual_seed(0)
    r = torch.full((2, 1, 64, 64), 40.0)
    aif = torch.stack([torch.full((3, 64, 64), 0.8), torch.full((3, 64, 64), 0.2)])
    model = CorrectionNet(CURVE, base=8, depth=2)
    with torch.no_grad():
        D = model.g_inv(r) + torch.tensor([6.0, -4.0]).view(2, 1, 1, 1)
    mask = torch.ones_like(D, dtype=torch.bool)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for _ in range(300):
        optimizer.zero_grad()
        correction_loss(model(r, aif), D, mask, 0.0)[0].backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        assert (model(r, aif) - D).abs().mean() < 1.0


def test_output_stays_in_range_but_still_learns_there():
    """At r = 0 A asks for D = 0. A negative delta is clipped, yet must get a gradient."""
    model = CorrectionNet(CURVE, base=4)
    torch.nn.init.zeros_(model.unet.out.weight)
    torch.nn.init.constant_(model.unet.out.bias, -5.0)
    _, aif = inputs()
    D_hat = model(torch.zeros(2, 1, 64, 64), aif)
    assert (D_hat == 0).all()
    mask = torch.ones_like(D_hat, dtype=torch.bool)
    correction_loss(D_hat, torch.full_like(D_hat, 4.0), mask, 0.0)[0].backward()
    assert model.unet.out.bias.grad.item() < 0  # a step of the optimizer raises delta
    assert (model(torch.full((2, 1, 64, 64), 1000.0), aif) <= 100).all()


def smooth_r_star(size=512):
    """A wanted-blur ramp from 5 to 45 px, and a random image of the same size."""
    ramp = np.linspace(5, 45, size, dtype=np.float32)
    rng = np.random.default_rng(0)
    return np.tile(ramp, (size, 1)), rng.random((size, size, 3), dtype=np.float32)


def test_correct_B_is_a_valid_map_and_starts_out_equal_to_A():
    r_star, aif = smooth_r_star()
    model = CorrectionNet(CURVE, base=4, depth=2).eval()  # a new network is Correction A
    D = correct_B(model, r_star, aif, CURVE, r_max=300.0)
    assert D.dtype == np.float32 and D.shape == r_star.shape
    assert D.min() >= 0 and D.max() <= 100
    # B sees r* only on the 64 px patch grid, so it is A of the smoothed map: close on a ramp.
    assert np.abs(D - correct_A(r_star, CURVE)).mean() < 0.3


def test_correct_B_uses_A_above_the_largest_blur_it_was_trained_on():
    r_star, aif = smooth_r_star()
    model = CorrectionNet(CURVE, base=4, depth=2).eval()
    torch.nn.init.constant_(model.unet.out.bias, 7.0)  # make B clearly different from A
    D = correct_B(model, r_star, aif, CURVE, r_max=20.0)
    above = r_star > 20.0
    assert above.any() and (~above).any()
    assert np.array_equal(D[above], correct_A(r_star, CURVE)[above])
    assert np.abs(D[~above] - correct_A(r_star, CURVE)[~above]).mean() > 3  # B is in effect


def test_loss():
    target = torch.zeros(1, 1, 4, 4)
    mask = torch.zeros_like(target, dtype=torch.bool)
    mask[..., :2] = True
    assert [t.item() for t in correction_loss(target, target, mask, 0.5)] == [0, 0, 0]
    guess = target.clone()
    guess[..., 0] = 3.0  # half of the valid pixels are off by 3
    guess[..., 3] = 9.0  # not valid, so not in l1
    total, l1, tv = correction_loss(guess, target, mask, 0.5)
    assert l1.item() == pytest.approx(1.5)
    assert tv.item() == pytest.approx((3 + 0 + 9) / 3)  # the mean jump across; none down
    assert total.item() == pytest.approx(l1.item() + 0.5 * tv.item())
    assert correction_loss(guess, target, mask & False, 0.0)[0].item() == 0  # no valid patch


def test_loss_counts_percentages_above_8():
    target = torch.tensor([2.0, 8.0, 10.0, 50.0, 100.0])
    assert weighted_error(1.1 * target, target).tolist() == pytest.approx([0.2, 0.8, 0.8, 0.8, 0.8])


def test_checkpoint_round_trip(tmp_path):
    r, aif = inputs()
    model = CorrectionNet(CURVE, base=4, depth=3).eval()
    save_checkpoint(tmp_path / "net.pt", model, CURVE, base=4, depth=3, epoch=7)
    again, info = load_checkpoint(tmp_path / "net.pt")
    assert info["epoch"] == 7 and torch.equal(again(r, aif), model(r, aif))


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    """Runs whose blur depends on the image: green images blur 20% more than g says, others less.

    A can't know that, so only a network that looks at the image can get below A's error.
    """
    folder, rng = tmp_path_factory.mktemp("collect"), np.random.default_rng(0)
    runs = [(f"train_{i:04d}_0", "val" if i % 4 == 3 else "train") for i in range(16)]
    for i, (name, split) in enumerate(runs):
        green = (i // 2) % 2 == 0
        D = np.kron(rng.uniform(8, 33, (4, 4)), np.ones((8, 8)))[:31, :31].astype(np.float32)
        r = CURVE.predict(D) * (1.2 if green else 0.8)
        aif = np.full((3, 256, 256), 0.3, np.float32)
        aif[1 if green else 0] = 0.8
        one = np.ones((31, 31), np.float32)
        # A constant signed map: here every patch counts, whatever its neighbours ask for.
        np.savez(folder / f"{name}.npz", aif_256=aif, r_grid=r, conf_grid=one, tex_grid=one,
                 D_256=grid_to_map(D), D_signed_256=np.zeros((256, 256), np.float32),
                 D_mean_grid=D, D_std_grid=0 * one)
        (folder / f"{name}.json").write_text(json.dumps({
            "split": split, "image_px": 1024, "patch": 64, "stride": 32, "r_limit": 140.0}))
    return folder


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("train", ROOT / "scripts/train_correction.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rows(path):
    with path.open(newline="") as handle:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(handle)]


def test_a_large_D_run_in_the_folder_is_not_read_by_default(data, tmp_path):
    folder = tmp_path / "collect"
    shutil.copytree(data, folder)
    for suffix in (".npz", ".json"):  # camera 2 is Phase 6 data: B stops at D = 33
        shutil.copyfile(folder / f"train_0000_0{suffix}", folder / f"train_0000_2{suffix}")
    assert len(CorrectionDataset(folder, "train")) == len(CorrectionDataset(data, "train"))
    assert "train_0000_2" not in CorrectionDataset(folder, "train").names
    assert "train_0000_2" in CorrectionDataset(folder, "train", cameras=(0, 1, 2)).names


def test_flips_move_all_maps_together(script, data):
    batch = [t[None] for t in CorrectionDataset(data, "train")[0]]
    marker = torch.arange(256 * 256.0).reshape(1, 1, 256, 256)
    generator = torch.Generator().manual_seed(0)
    seen = set()
    for _ in range(40):
        *flipped, where = script.random_flips([*batch, marker], generator)
        index = where.long().flatten()
        for before, after in zip(batch, flipped):
            assert torch.equal(before.flatten(2)[..., index], after.flatten(2))
        seen.add(int(index[0]))
    assert len(seen) == 4


def test_training_beats_A_when_the_image_matters(script, data, tmp_path):
    curve = json.loads(CURVE_PATH.read_text())
    curve["meta"]["tiled"] = False
    (tmp_path / "curve.json").write_text(json.dumps(curve))
    script.main(["--data", str(data), "--curve", str(tmp_path / "curve.json"), "--out",
                 str(tmp_path), "--name", "run", "--epochs", "25", "--batch", "4", "--base", "8",
                 "--depth", "3", "--lr", "0.01", "--lam-tv", "0"])
    log = rows(tmp_path / "run" / "log.csv")
    best = min(log, key=lambda row: row["err_B"])
    assert len({row["mae_A"] for row in log}) == 1  # A does not change
    assert best["mae_B"] < 0.6 * best["mae_A"] and best["err_B"] < 0.6 * best["err_A"]
    assert best["mae_B_8_33"] == pytest.approx(best["mae_B"], rel=1e-4)  # all D are in 8-33
    assert np.isnan(best["mae_B_0_8"])  # no valid patch below D = 8
    run = json.loads((tmp_path / "run" / "run.json").read_text())
    assert run["best"]["epoch"] == best["epoch"] and run["val_runs"] == 4

    # The saved network is the best one, and reproduces its logged error.
    model, info = load_checkpoint(tmp_path / "run" / "best.pt")
    assert info["epoch"] == best["epoch"]
    assert info["r_max"] == pytest.approx(CorrectionDataset(data, "train").r_max)
    loader = torch.utils.data.DataLoader(CorrectionDataset(data, "val"), batch_size=4)
    assert script.evaluate(model, loader, 0.0, "cpu")["mae_B"] == pytest.approx(best["mae_B"],
                                                                              rel=1e-3)


def test_only_the_overfit_test_accepts_the_tiled_curve(script, data, tmp_path):
    common = ["--data", str(data), "--curve", str(CURVE_PATH), "--out", str(tmp_path), "--base",
              "4", "--depth", "2", "--epochs", "1"]
    with pytest.raises(SystemExit, match="untiled"):
        script.main(common)
    script.main([*common, "--overfit-n", "2"])
    assert (tmp_path / "overfit2_tv0.01_s0" / "best.pt").is_file()
    with pytest.raises(SystemExit, match="need 99"):
        script.main([*common, "--overfit-n", "99"])


# --- B, second form: the forward model ---------------------------------------------------------

def test_forward_training_beats_g_when_the_image_matters(script, data, tmp_path):
    """The same runs: the blur is 1.2 or 0.8 times g by the image's colour. Only a forward model
    that looks at the image can predict it; g alone (what A assumes) is off by about 20%."""
    curve = json.loads(CURVE_PATH.read_text())
    curve["meta"]["tiled"] = False
    (tmp_path / "curve.json").write_text(json.dumps(curve))
    script.main(["--kind", "forward", "--data", str(data), "--curve", str(tmp_path / "curve.json"),
                 "--out", str(tmp_path), "--name", "fwd", "--epochs", "25", "--batch", "4",
                 "--base", "8", "--depth", "3", "--lr", "0.01"])
    log = rows(tmp_path / "fwd" / "log.csv")
    assert "mae_B_13_30" in log[0] and "mae_B_0_8" not in log[0]
    best = min(log, key=lambda row: row["err_B"])
    assert len({row["mae_A"] for row in log}) == 1  # g does not change
    assert best["mae_B"] < 0.5 * best["mae_A"] and best["err_B"] < 0.5 * best["err_A"]
    assert all(row["train_tv"] == 0 for row in log)

    from bokehfid import forward_net

    model, info = forward_net.load_checkpoint(tmp_path / "fwd" / "best.pt")
    assert info["epoch"] == best["epoch"] and not info["tiled"]
    loader = torch.utils.data.DataLoader(CorrectionDataset(data, "val"), batch_size=4)
    again = script.evaluate(model, loader, 0.0, "cpu", "forward")
    assert again["mae_B"] == pytest.approx(best["mae_B"], rel=1e-3)


def tiled_copy(data, folder):
    """The runs of ``data``, marked tiled, with a tiles' lowest D map."""
    shutil.copytree(data, folder)
    for path in folder.glob("*.json"):
        meta = json.loads(path.read_text())
        path.write_text(json.dumps({**meta, "tiled": True}))
        arrays = dict(np.load(folder / f"{path.stem}.npz"))
        arrays["D_tile_low_256"] = np.full((256, 256), 2.0, np.float32)
        np.savez(folder / f"{path.stem}.npz", **arrays)
    return folder


def test_tiled_runs_carry_the_tile_channel_and_never_mix(data, tmp_path):
    tiled = tiled_copy(data, tmp_path / "tiled")
    dataset = CorrectionDataset(tiled, "train")
    assert dataset.tiled and len(dataset[0]) == 5 and dataset[0][4].shape == (1, 256, 256)
    assert not CorrectionDataset(data, "train").tiled and len(CorrectionDataset(data, "train")[0]) == 4
    for suffix in (".npz", ".json"):
        shutil.copyfile(data / f"train_0000_0{suffix}", tiled / f"train_0000_0{suffix}")
    with pytest.raises(ValueError, match="mixes tiled and untiled"):
        CorrectionDataset(tiled, "train")


def test_tiled_training_needs_the_forward_kind_and_the_tiled_curve(script, data, tmp_path):
    tiled = tiled_copy(data, tmp_path / "tiled")
    untiled_curve = json.loads(CURVE_PATH.read_text())
    untiled_curve["meta"]["tiled"] = False
    (tmp_path / "untiled.json").write_text(json.dumps(untiled_curve))
    common = ["--data", str(tiled), "--out", str(tmp_path), "--base", "4", "--depth", "2",
              "--epochs", "1"]
    with pytest.raises(SystemExit, match="untiled only"):
        script.main(common + ["--curve", str(CURVE_PATH)])
    with pytest.raises(SystemExit, match="tiled curve"):
        script.main(common + ["--kind", "forward", "--curve", str(tmp_path / "untiled.json")])
    script.main(common + ["--kind", "forward", "--curve", str(CURVE_PATH), "--name", "t"])
    from bokehfid import forward_net

    model, info = forward_net.load_checkpoint(tmp_path / "t" / "best.pt")
    assert model.tiled and info["tiled"] and model.tile_model is not None  # Phase 3's tile model
    run = json.loads((tmp_path / "t" / "run.json").read_text())
    assert run["tiled"] is True and run["tile_model"].endswith("tile_model.json")
    with pytest.raises(SystemExit, match="missing .*nothing.json"):
        script.main(common + ["--kind", "forward", "--curve", str(CURVE_PATH), "--tile-model",
                              str(tmp_path / "nothing.json")])
