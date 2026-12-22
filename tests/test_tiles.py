"""Tile geometry, anchors, the tile model and the two tiled corrections (Phase 3 Step 7)."""

import numpy as np
import pytest

from bokehfid import tiles
from bokehfid.correction import (
    TileModel, correct_A, correct_A_anchor, correct_A_tile_aware, tile_ratio,
)
from bokehfid.response import ResponseCurve, invert_response

SLOPES = (2.0, 1.0, 0.4)   # blur per unit of D in the three bands: sharp in the tile ... none sharp


def linear_curve(slope, top=100.0):
    x = np.linspace(0.0, top, 51)
    return ResponseCurve(x.tolist(), (slope * x).tolist(), slope, 0.0, slope * top, 1.0,
                         "texture", "b", None, {"tiled": True})


def model():
    return TileModel([linear_curve(s) for s in SLOPES])


def tiled_card_curve():
    """A stand-in for the tiled card curve: option c, r = 2 D from D = 2."""
    x = np.linspace(2.0, 100.0, 50)
    return ResponseCurve(x.tolist(), (2.0 * x).tolist(), 2.0, 0.0, 200.0, 1.0, "texture", "c",
                         None, {"tiled": True}, 2.0)


def test_tile_starts_match_genfocus():
    assert tiles.tile_starts(1024) == (0, 448, 512)
    assert tiles.tile_starts(512) == (0,)


def test_weights_are_a_gaussian_over_each_tile():
    w = tiles.axis_weights([0, 255, 256, 511, 512], (0, 448))
    assert w[0, 4] == 0 and w[1, 0] == 0          # outside the tile: no weight
    np.testing.assert_allclose(w[0, 1], w[0, 2], rtol=0.05)   # symmetric about the centre
    assert w[0, 1] > 0.95 and w[0, 0] < 0.05 and w[0, 3] < 0.05


def test_tile_lowest_follows_a_sharp_square_only_in_the_tiles_over_it():
    D = np.full((1024, 1024), 20.0)
    D[16:208, 16:208] = 0.0                    # 192 px square: 9% of tile (0, 0), lowers its 2nd percentile
    lowest = tiles.lowest_per_tile(D)
    assert lowest[0, 0] == 0.0
    assert lowest[2, 2] == 20.0 and lowest[0, 2] == 20.0 and lowest[2, 0] == 20.0
    full = tiles.tile_lowest(D)
    assert full[100, 100] < 2.0                # only tile (0, 0) covers this pixel with weight
    assert full[900, 900] == pytest.approx(20.0)
    assert full[100, 100] < full[480, 480] < 20.0   # where four tiles overlap, the others' weights count


def test_blend_equals_tile_lowest_at_a_pixel():
    rng = np.random.default_rng(0)
    D = np.kron(rng.uniform(0, 30, (16, 16)), np.ones((64, 64)))
    full = tiles.tile_lowest(D)
    ys, xs = rng.integers(0, 1024, 20), rng.integers(0, 1024, 20)
    got = tiles.blend(tiles.lowest_per_tile(D), xs, ys)
    np.testing.assert_allclose(got, full[ys, xs], rtol=1e-9)


def test_anchor_windows_sit_inside_their_tile_on_the_lowest_r_star():
    r = np.full((1024, 1024), 30.0)
    r[600:664, 600:664] = 1.0                       # a sharp-looking part in the three tiles on the lower right
    spots = tiles.place_anchors(r, 32)
    assert len(spots) == 9
    starts = tiles.tile_starts(1024)
    for n, (y, x) in enumerate(spots):
        top, left = starts[n // 3], starts[n % 3]
        assert top <= y and y + 32 <= top + 512 and left <= x and x + 32 <= left + 512
    assert (600 <= spots[8][0] <= 632) and (600 <= spots[8][1] <= 632)   # tile (512, 512) finds it
    assert spots[0] == (240, 240)                    # flat r*: the tile's centre


def test_apply_anchors_zeroes_the_windows_only():
    D = np.full((1024, 1024), 12.0, dtype=np.float32)
    D2, mask = tiles.apply_anchors(D, [(0, 0), (100, 200)], 16)
    assert mask.sum() == 2 * 16 * 16 and (D2[mask] == 0).all() and (D2[~mask] == 12).all()
    assert (D == 12).all()                           # input untouched


def test_correct_A_anchor_is_card_A_with_windows():
    r = np.full((1024, 1024), 24.0, dtype=np.float32)
    curve = tiled_card_curve()
    D, info = correct_A_anchor(r, curve, 32)
    plain = correct_A(r, curve)
    assert (D[~info["mask"]] == plain[~info["mask"]]).all() and (D[info["mask"]] == 0).all()
    assert info["size_px"] == 32 and len(info["spots"]) == 9


def test_tile_model_predict_and_invert_are_partners_everywhere():
    m = model()
    D = np.linspace(1, 90, 40)
    for q in (0.0, 0.15, 0.3, 0.5, 0.7, 0.9, 1.1):
        r = m.predict(D, q)
        np.testing.assert_allclose(m.invert(r, q), D, atol=1e-3)
    # between bands the blur is linear in q
    assert m.predict(10.0, 0.325) == pytest.approx(0.5 * (m.predict(10, 0.15) + m.predict(10, 0.5)))
    # at a band centre it is that band's curve, inverted as Step 1 chose
    assert m.invert(30.0, 0.5) == pytest.approx(float(invert_response(m.curves[1], 30.0)), abs=1e-3)


def test_tile_model_unreachable_requests_are_clipped():
    m = model()
    assert m.invert(0.0, 0.9) == 0.0
    assert m.invert(500.0, 0.9) == 100.0


def test_tile_model_json_round_trip(tmp_path):
    m = model()
    m.meta = {"note": "x"}
    m.to_json(tmp_path / "m.json")
    back = TileModel.from_json(tmp_path / "m.json")
    np.testing.assert_allclose(back.predict([5, 20, 60], 0.4), m.predict([5, 20, 60], 0.4))
    assert back.meta == {"note": "x"} and back.centres == m.centres


def test_tile_ratio_is_low_in_a_tile_with_something_sharp():
    D = np.full((1024, 1024), 20.0)
    D[16:208, 16:208] = 0.0
    q = tile_ratio(D)
    assert q[100, 100] == 0.0 or q[100, 100] < 0.1
    assert q[900, 900] == pytest.approx(1.0)
    assert q.max() <= 1.1


def fake_bokehnet(D, truth):
    """What a BokehNet that follows ``truth`` (a TileModel) would draw for the map D."""
    return truth.predict(D, tile_ratio(D))


def test_tile_aware_A_hits_the_wanted_blur_in_a_fake_loop_and_settles():
    truth = model()
    yy, xx = np.mgrid[0:1024, 0:1024]
    r_star = (6.0 + 18.0 * (xx / 1023.0) + 6.0 * (yy > 700)).astype(np.float32)   # 6 to 30 px
    start = tiled_card_curve()
    D, info = correct_A_tile_aware(r_star, truth, start)
    assert D.dtype == np.float32
    r = fake_bokehnet(D.astype(np.float64), truth)
    assert np.median(np.abs(r - r_star)) < 0.2
    assert np.abs(r - r_star).max() < 0.5
    assert info["settled"] and info["iters"] <= 30 and info["change"][-1] < 0.05
    assert info["change"][-1] < info["change"][3]          # it shrinks
    # the card-curve A alone would be far off in tiles that hold nothing sharp
    plain = fake_bokehnet(correct_A(r_star, start).astype(np.float64), truth)
    assert np.median(np.abs(plain - r_star)) > 3 * np.median(np.abs(r - r_star))


def test_invert_with_lowest_is_a_partner_of_predict_at_its_own_q():
    m = model()
    D = np.linspace(2, 80, 30)
    lowest = 5.0
    r = m.predict(D, np.clip(lowest / D, 0, 1.1))
    np.testing.assert_allclose(m.invert_with_lowest(r, lowest), D, atol=1e-2)


def test_solve_table_agrees_with_the_exact_solve():
    m = model()
    rng = np.random.default_rng(1)
    r, L = rng.uniform(0, 60, 500), rng.uniform(0, 100, 500)
    np.testing.assert_allclose(m.solve(r, L), m.invert_with_lowest(r, L), atol=0.3)
