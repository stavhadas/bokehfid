"""Correction B, second form: the forward model of BokehNet and its inversion."""

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from bokehfid import correction_data as cd  # noqa: E402
from bokehfid import correction_net, tiles  # noqa: E402
from bokehfid.correction import correct_A, correct_B_forward  # noqa: E402
from bokehfid.forward_net import (  # noqa: E402
    ForwardNet, forward_loss, g_numpy, g_slope, invert, load_checkpoint, save_checkpoint,
    weighted_error,
)
from bokehfid.response import ResponseCurve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CURVE = ResponseCurve.from_json(ROOT / "reports/response/response_texture_c.json")


def ramp(low=10.0, high=50.0, size=512):
    """A wanted-blur ramp in px, and a random image of the same size."""
    r_star = np.tile(np.linspace(low, high, size, dtype=np.float32), (size, 1))
    return r_star, np.random.default_rng(0).random((size, size, 3), dtype=np.float32)


class Biased(ForwardNet):
    """A known BokehNet: it blurs ``factor`` times what g says, whatever the image."""

    def __init__(self, factor, tiled=False):
        super().__init__(CURVE, tiled=tiled, base=4, depth=2)
        self.factor = factor

    def forward(self, D_256, aif_256, tile_256=None):
        return self.factor * self.g(D_256)


def test_g_is_what_A_inverts():
    r = np.linspace(CURVE.r_sharp + 0.01, max(CURVE.iso_y) - 0.01, 2000)
    assert g_numpy(CURVE, correct_A(r, CURVE)) == pytest.approx(r, abs=1e-3)
    D = np.linspace(0, 100, 3001)
    ours = ForwardNet(CURVE, base=4, depth=2).g(torch.tensor(D, dtype=torch.float32)).numpy()
    assert ours == pytest.approx(g_numpy(CURVE, D), abs=1e-3)


def test_g_slope():
    D = np.linspace(0.3, 60, 200)
    numeric = (g_numpy(CURVE, D + 1e-4) - g_numpy(CURVE, D - 1e-4)) / 2e-4
    away = np.abs(numeric - g_slope(CURVE, D, floor=0)) < 1e-2  # all but right at the knots
    assert away.mean() > 0.95
    assert (g_slope(CURVE, D) >= 0.5).all()


def test_a_new_network_predicts_g():
    D = torch.rand(2, 1, 64, 64) * 40
    aif = torch.rand(2, 3, 64, 64)
    model = ForwardNet(CURVE, base=4, depth=2)
    assert torch.equal(model(D, aif), model.g(D))
    with pytest.raises(ValueError, match="tiled"):
        model(D, aif, D)
    tiled = ForwardNet(CURVE, tiled=True, base=4, depth=2)
    assert tiled(D, aif, D / 2).shape == (2, 1, 64, 64)
    with pytest.raises(ValueError, match="tiled"):
        tiled(D, aif)


def test_loss_counts_percentages_above_16_px():
    r = torch.tensor([4.0, 16.0, 20.0, 100.0])
    assert weighted_error(1.1 * r, r).tolist() == pytest.approx([0.4, 1.6, 1.6, 1.6])
    mask = torch.tensor([True, True, False, False])
    assert forward_loss(r, r, mask).item() == 0
    assert forward_loss(1.1 * r, r, mask).item() == pytest.approx(1.0)


def test_inverting_a_new_network_gives_A():
    r_star, aif = ramp()
    D, info = correct_B_forward(ForwardNet(CURVE, base=4, depth=2), r_star, aif, CURVE)
    assert D.dtype == np.float32 and D.shape == r_star.shape
    assert np.abs(D - correct_A(r_star, CURVE)).max() < 1e-4
    assert info["settled"] and info["rounds"] == 1


def test_it_finds_the_map_a_known_bokehnet_needs():
    """BokehNet blurs 20% more than g: B must ask for the D with 1.2 g(D) = r*."""
    r_star, aif = ramp()
    D, info = invert(Biased(1.2), r_star, aif, CURVE)
    assert info["settled"] and info["at_cap"] < 0.01
    inner = (slice(None), slice(64, -64))  # the patch grid flattens the ramp's ends
    want = correct_A(r_star / 1.2, CURVE)
    assert np.abs(D - want)[inner].mean() < 0.1
    assert np.abs(D - correct_A(r_star, CURVE))[inner].mean() > 1  # it did move


def test_the_correction_never_passes_its_cap():
    r_star, aif = ramp()
    D, info = invert(Biased(2.0), r_star, aif, CURVE)  # needs about -50%: more than the cap
    D_A = correct_A(r_star, CURVE)
    limit = np.maximum(1.0, 0.25 * D_A)
    assert (np.abs(D - D_A) <= limit + 1e-4).all()
    assert info["at_cap"] > 0.9


def test_above_r_max_it_is_A():
    r_star, aif = ramp()
    D, _ = invert(Biased(1.2), r_star, aif, CURVE, r_max=30.0)
    above = r_star > 30.0
    assert np.array_equal(D[above], correct_A(r_star, CURVE)[above])
    assert np.abs(D - correct_A(r_star, CURVE))[~above].mean() > 0.5


def test_tiled_inversion_reads_the_tiles():
    r_star, aif = ramp(size=1024)
    D, info = invert(ForwardNet(CURVE, tiled=True, base=4, depth=2), r_star, aif, CURVE)
    assert np.abs(D - correct_A(r_star, CURVE)).max() < 1e-4

    seen = []

    class Spy(Biased):
        def forward(self, D_256, aif_256, tile_256=None):
            seen.append(tile_256)
            return super().forward(D_256, aif_256, tile_256)

    D, _ = invert(Spy(1.1, tiled=True), r_star, aif, CURVE)
    assert seen[0].shape == (1, 1, 256, 256)
    # The first round sees the tiles of A's own map.
    want = cd.area_average(tiles.tile_lowest(correct_A(r_star, CURVE)))
    assert seen[0][0, 0].numpy() == pytest.approx(want, abs=1e-4)


def test_checkpoint_round_trip(tmp_path):
    model = ForwardNet(CURVE, tiled=True, base=4, depth=2).eval()
    torch.nn.init.constant_(model.unet.out.bias, 3.0)
    save_checkpoint(tmp_path / "f.pt", model, CURVE, base=4, depth=2, epoch=5, r_max=99.0)
    again, info = load_checkpoint(tmp_path / "f.pt")
    D, aif = torch.rand(1, 1, 32, 32) * 30, torch.rand(1, 3, 32, 32)
    assert info["epoch"] == 5 and again.tiled
    assert torch.equal(again(D, aif, D), model(D, aif, D))
    correction_net.save_checkpoint(tmp_path / "inverse.pt", correction_net.CorrectionNet(CURVE, 4, 2),
                                   CURVE, base=4, depth=2)
    with pytest.raises(ValueError, match="not a forward model"):
        load_checkpoint(tmp_path / "inverse.pt")


# --- tiled, on the Phase 3 tile model ----------------------------------------------------------

from bokehfid.correction import TileModel, correct_A_tile_aware  # noqa: E402

TILE_MODEL = TileModel.from_json(ROOT / "reports/response/tile_model.json")


def tile_net(**kw):
    return ForwardNet(CURVE, tiled=True, base=4, depth=2, tile_model=TILE_MODEL, **kw)


def test_the_torch_baseline_is_the_tile_model():
    rng = np.random.default_rng(0)
    D = rng.uniform(0, 60, (1, 1, 64, 64)).astype(np.float32)
    low = (D * rng.uniform(0, 1.3, D.shape)).astype(np.float32)  # q from 0 to 1.3: all bands
    ours = tile_net().baseline(torch.from_numpy(D), torch.from_numpy(low)).numpy()
    q = np.clip(low / np.maximum(D, 1e-3), 0, 1.1)
    assert ours == pytest.approx(TILE_MODEL.predict(D, q), abs=2e-3)
    net = tile_net()
    assert torch.equal(net(torch.from_numpy(D), torch.zeros(1, 3, 64, 64), torch.from_numpy(low)),
                       net.baseline(torch.from_numpy(D), torch.from_numpy(low)).clamp(min=0))
    with pytest.raises(ValueError, match="tiled"):
        ForwardNet(CURVE, tiled=False, base=4, depth=2, tile_model=TILE_MODEL)


def test_a_new_tiled_network_inverts_to_the_tile_aware_A():
    r_star = np.zeros((1024, 1024), np.float32)  # two planes, so q differs between them
    r_star[:, :512], r_star[:, 512:] = 12.0, 34.0
    r_star[:128, 600:700] = 4.0  # something nearly sharp in one tile
    aif = np.random.default_rng(0).random((1024, 1024, 3), dtype=np.float32)
    D, info = invert(tile_net(), r_star, aif, CURVE)
    want, _ = correct_A_tile_aware(r_star, TILE_MODEL, CURVE)
    assert np.array_equal(D, want) and info["rounds"] == 1 and info["settled"]
    assert np.array_equal(info["D_A"], want) and info["A_info"]["settled"]
    assert np.abs(want - correct_A(r_star, CURVE)).max() > 1  # it is not the card-curve A


def test_a_tiled_network_that_blurs_too_little_asks_for_more():
    class Weak(ForwardNet):
        def forward(self, D_256, aif_256, tile_256=None):
            return 0.85 * self.baseline(D_256, tile_256)

    net = Weak(CURVE, tiled=True, base=4, depth=2, tile_model=TILE_MODEL)
    r_star = np.full((1024, 1024), 20.0, np.float32)
    r_star[:, :200] = 3.0
    aif = np.random.default_rng(0).random((1024, 1024, 3), dtype=np.float32)
    D, info = invert(net, r_star, aif, CURVE)
    D_A = info["D_A"]
    inside = (slice(None), slice(300, -100))
    assert (D - D_A)[inside].mean() > 0.5  # it asked for more
    assert (np.abs(D - D_A) <= np.maximum(1.0, 0.25 * D_A) + 1e-4).all()


def test_a_tiled_checkpoint_carries_its_tile_model(tmp_path):
    net = tile_net().eval()
    save_checkpoint(tmp_path / "t.pt", net, CURVE, base=4, depth=2, epoch=1, r_max=99.0)
    again, info = load_checkpoint(tmp_path / "t.pt")
    assert info["tile_model"] == TILE_MODEL.to_dict() and again.tile_model is not None
    D, aif = torch.rand(1, 1, 32, 32) * 30, torch.rand(1, 3, 32, 32)
    assert torch.equal(again(D, aif, D / 2), net(D, aif, D / 2))
    assert load_checkpoint(tmp_path / "t.pt")[0].tile_model.centres == TILE_MODEL.centres
