import numpy as np
import pandas as pd
import pytest

from bokehfid.response import (
    BLUR_FLOOR_PX, ResponseCurve, average_seeds, filter_readings, fit_parametric,
    fit_response, invert_response,
)


def _curve(**kw):
    base = dict(iso_x=[0.0, 10.0, 20.0], iso_y=[2.0, 20.0, 30.0], a=1.0, b=2.0, s=30.0,
                r2=0.9, kind="texture")
    base.update(kw)
    return ResponseCurve(**base)


def test_predict_interpolates_and_is_flat_outside():
    c = _curve()
    assert c.predict(5.0) == pytest.approx(11.0)
    assert c.predict(-3.0) == pytest.approx(2.0)
    assert c.predict(50.0) == pytest.approx(30.0)
    np.testing.assert_allclose(c.predict([10.0, 15.0]), [20.0, 25.0])


def test_predict_parametric_saturates():
    c = _curve()
    np.testing.assert_allclose(c.predict_parametric([0, 10, 100]), [2.0, 12.0, 30.0])


def test_json_round_trip(tmp_path):
    c = _curve(option="c", p_blur=(-4.0, 0.8), meta={"conf_min": 0.7})
    c.to_json(tmp_path / "sub" / "c.json")
    back = ResponseCurve.from_json(tmp_path / "sub" / "c.json")
    assert back == c
    assert back.p_blurred(5.0) == pytest.approx(0.5)


def test_p_blurred_is_one_without_logistic():
    np.testing.assert_allclose(_curve().p_blurred([0, 50]), [1.0, 1.0])


def test_isotonic_fit_is_monotone():
    rng = np.random.default_rng(0)
    D = np.repeat(np.arange(0, 101, 5.0), 4)
    r = 1.8 * D + rng.normal(0, 8, D.size)
    c = fit_response(D, r, kind="texture")
    assert np.all(np.diff(c.iso_y) >= -1e-9)
    assert c.iso_x == sorted(set(D.tolist()))
    assert c.kind == "texture" and c.option == "b"


def test_fit_parametric_recovers_saturating_line():
    D = np.linspace(0, 100, 41)
    r = np.minimum(1.7 * D + 3.0, 120.0)
    a, b, s, r2 = fit_parametric(D, r)
    assert (a, b, s) == pytest.approx((1.7, 3.0, 120.0), abs=1e-3)
    assert r2 == pytest.approx(1.0)


def test_fit_parametric_pure_line_puts_s_at_data_end():
    D = np.linspace(0, 100, 21)
    r = 1.9 * D + 1.0 + np.random.default_rng(1).normal(0, 0.5, D.size)
    a, b, s, r2 = fit_parametric(D, r)
    assert a == pytest.approx(1.9, abs=0.02)
    assert s == pytest.approx(a * 100 + b, rel=1e-6)
    assert r2 > 0.999


def _dead_zone_data():
    D = np.repeat([0.0, 2, 4, 6, 8, 12, 20, 30], 6)
    r = 2.0 * D
    sharp = (D < 8) & (np.arange(D.size) % 2 == 0)
    r[sharp] = 2.0
    r[D == 0] = 2.0
    return D, r


def test_option_a_drops_dead_zone():
    D, r = _dead_zone_data()
    c = fit_response(D, r, option="a")
    assert min(c.iso_x) == 8.0
    assert c.meta["n_cells"] == int((D >= 8).sum())


def test_option_c_logistic_rises_and_size_curve_ignores_sharp_cells():
    D, r = _dead_zone_data()
    c = fit_response(D, r, option="c")
    assert c.p_blur is not None and c.p_blur[1] > 0
    assert c.p_blurred(2.0) < c.p_blurred(6.0) < c.p_blurred(20.0)
    assert c.meta["n_cells"] == int((r > BLUR_FLOOR_PX).sum())
    assert c.predict(4.0) == pytest.approx(8.0)   # 2D on the blurred cells only
    assert fit_response(D, r, option="b").predict(4.0) < 8.0


def test_bad_option_rejected():
    with pytest.raises(ValueError):
        fit_response([1, 2], [1, 2], option="z")


def test_filter_and_average_seeds():
    rows = []
    for seed, r in enumerate([10.0, 12.0, 14.0]):
        rows.append(dict(scene="card_00", map_type="grid", shuffle=0, level=np.nan, region="cell_00",
                         seed=seed, tiled=True, D=6.0, r=r, confidence=0.9, texture_energy=0.001,
                         status="ok"))
    rows.append({**rows[0], "seed": 3, "confidence": 0.3})           # low confidence
    rows.append({**rows[0], "seed": 4, "tiled": False})              # untiled
    rows.append({**rows[0], "seed": 5, "status": "unmeasured: x"})   # unmeasured
    rows.append({**rows[0], "seed": 6, "texture_energy": 0.0001})    # flat
    df = pd.DataFrame(rows)
    kept = filter_readings(df, conf_min=0.7, energy_min=0.0005)
    assert sorted(kept.seed) == [0, 1, 2]
    avg = average_seeds(kept)
    assert len(avg) == 1
    row = avg.iloc[0]
    assert (row.D, row.r_mean, row.r_std, row.n_seeds) == (6.0, 12.0, 2.0, 3)
    assert len(filter_readings(df, conf_min=0.0, tiled=None)) == 6


def test_invert_not_written_yet():
    with pytest.raises(NotImplementedError):
        invert_response(_curve(), 10.0)
