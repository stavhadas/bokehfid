"""The training-scene refit of Correction A (Phase 3 Step 6), on synthetic patches."""

import numpy as np
import pandas as pd
import pytest

from bokehfid import correction_data as cd
from bokehfid import refit
from bokehfid.response import ResponseCurve, invert_response


def card_curve():
    """A card curve like the untiled one: r = 2.2 D, up to D = 80."""
    x = np.arange(2.0, 81.0, 2.0)
    return ResponseCurve(x.tolist(), (2.2 * x).tolist(), 2.2, 0.0, 176.0, 1.0, "texture", "c",
                         (-2.0, 1.5), {"tiled": False}, 2.0)


def synthetic(n_runs=40, seed=0, slope=2.6, top=30.0):
    """Patches whose blur is slope * D plus noise, D up to ``top``; run i is scene i // 2."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_runs):
        n = rng.integers(5, 200)
        D = rng.uniform(1, top, n)
        rows.append(pd.DataFrame({"scene": f"train_{i // 2:04d}", "run": f"train_{i // 2:04d}_{i % 2}",
                                  "camera": i % 2, "split": "train", "D": D,
                                  "r": slope * D + rng.normal(0, 0.5, n)}))
    return pd.concat(rows, ignore_index=True)


def test_run_weights_give_each_run_one_vote_per_bin():
    df = pd.DataFrame({"run": ["a"] * 3 + ["b"], "D": [1.1, 1.5, 2.2, 1.9]})
    w = refit.run_weights(df)
    np.testing.assert_allclose(w, [0.5, 0.5, 1.0, 1.0])
    votes = df.assign(w=w, bin=np.floor(df.D)).groupby(["run", "bin"]).w.sum()
    np.testing.assert_allclose(votes, 1.0)


def test_a_big_wall_does_not_set_the_curve():
    """One run with 10,000 patches that blur twice as much moves the fit only by its one vote."""
    df = synthetic()
    wall = pd.DataFrame({"scene": "train_0999", "run": "train_0999_0", "camera": 0,
                         "split": "train", "D": np.linspace(10, 20, 10_000),
                         "r": 5.2 * np.linspace(10, 20, 10_000)})
    curve = refit.fit_training_curve(pd.concat([df, wall], ignore_index=True), card_curve())
    assert curve.predict(15.0) == pytest.approx(2.6 * 15, rel=0.1)


def test_fit_recovers_a_known_curve_and_joins_the_card_curve():
    curve = refit.fit_training_curve(synthetic(), card_curve())
    D_top = curve.meta["D_top"]
    assert D_top == pytest.approx(30.0)
    for D in (5.0, 15.0, 25.0):
        assert curve.predict(D) == pytest.approx(2.6 * D, rel=0.05)
    # Above the data: the card shape, scaled to meet the fit at D_top.
    scale = curve.meta["card_scale"]
    assert scale == pytest.approx(2.6 / 2.2, rel=0.05)
    assert curve.predict(60.0) == pytest.approx(scale * 2.2 * 60, rel=1e-6)
    # Continuous at the join, monotone everywhere.
    assert curve.predict(D_top + 1e-6) == pytest.approx(curve.predict(D_top - 1e-6), abs=0.05)
    assert np.all(np.diff(curve.iso_y) >= 0)
    assert curve.meta["above"] == "card_scaled" and curve.meta["tiled"] is False


def test_inverse_stays_inside_the_map_range_and_never_jumps_to_100_inside_the_data():
    curve = refit.fit_training_curve(synthetic(), card_curve())
    r_star = np.linspace(0, curve.predict(79.0), 500)
    D = invert_response(curve, r_star)
    assert np.all(np.diff(D) >= -1e-9)
    assert D.max() <= 80.0
    assert invert_response(curve, curve.predict(20.0)) == pytest.approx(20.0, abs=0.5)


def test_top_of_data_needs_enough_runs():
    df = synthetic(n_runs=4, top=30.0)
    with pytest.raises(ValueError):
        refit.top_of_data(df, min_runs=5)
    df = synthetic(n_runs=10, top=30.0)
    lonely = pd.DataFrame({"scene": "train_0500", "run": "train_0500_2", "camera": 2,
                           "split": "train", "D": [50.5], "r": [130.0]})
    assert refit.top_of_data(pd.concat([df, lonely]), min_runs=5) == pytest.approx(30.0)


def test_steps_only_keeps_the_same_curve():
    x = np.arange(10.0)
    y = np.array([1, 1, 1, 2, 3, 3, 3, 3, 4, 4], float)
    sx, sy = refit._steps_only(x, y)
    grid = np.linspace(0, 9, 91)
    np.testing.assert_allclose(np.interp(grid, sx, sy), np.interp(grid, x, y))
    assert len(sx) < len(x)


def test_cross_validated_prediction_leaves_out_its_own_scene():
    df = synthetic(n_runs=60)
    predicted = refit.cross_validated(df, card_curve())
    assert predicted.shape == (len(df),)
    np.testing.assert_allclose(predicted, 2.6 * df.D, rtol=0.1, atol=1.0)


def test_valid_for_all_needs_every_method():
    shape = (2, 2)
    geometry = {"D_mean": np.full(shape, 10.0), "D_std": np.zeros(shape),
                "D_range": np.zeros(shape)}
    good = (np.full(shape, 20.0), np.full(shape, 0.9), np.ones(shape))
    weak = (np.full(shape, 20.0), np.array([[0.9, 0.1], [0.9, 0.9]]), np.ones(shape))
    out = refit.valid_for_all(geometry, {"none": good, "A": weak})
    np.testing.assert_array_equal(out, [[True, False], [True, True]])
    geometry["D_std"][1, 1] = 5.0  # the wanted map varies inside this patch: no method counts it
    assert not refit.valid_for_all(geometry, {"none": good})[1, 1]


def test_camera_maps_are_repeatable():
    depth = np.linspace(1.0, 8.0, 64 * 64).reshape(64, 64)
    cam1, signed1 = cd.camera_maps(depth, "train_0003", 2)
    cam2, signed2 = cd.camera_maps(depth, "train_0003", 2)
    assert cam1 == cam2 and np.array_equal(signed1, signed2)
    assert 33.0 <= np.abs(signed1).max() <= 100.0


def test_patch_weights_follow_the_big_wall_and_bad_weights_are_refused():
    df = synthetic()
    wall = pd.DataFrame({"scene": "train_0999", "run": "train_0999_0", "camera": 0,
                         "split": "train", "D": np.linspace(10, 20, 10_000),
                         "r": 5.2 * np.linspace(10, 20, 10_000)})
    both = pd.concat([df, wall], ignore_index=True)
    curve = refit.fit_training_curve(both, card_curve(), weights="patch")
    assert curve.predict(15.0) > 1.5 * 2.6 * 15 and curve.meta["weights"] == "patch"
    with pytest.raises(ValueError):
        refit.fit_training_curve(df, card_curve(), weights="scene")


def test_band_table_counts_each_run_once():
    df = pd.DataFrame({"run": ["a"] * 100 + ["b"] * 5, "r_star": 20.0,
                       "e": [10.0] * 100 + [2.0] * 5})
    row = refit.band_table(df, ["e"]).query("band == '13-30'").iloc[0]
    assert row.runs == 2 and row.typical == pytest.approx(6.0) and row.bias == pytest.approx(6.0)


def test_patch_median_ignores_a_few_wild_readings_in_each_bin():
    """1a with bin medians: 10% of patches reading 3x too high leave the curve where most patches are."""
    df = synthetic(seed=3)
    rng = np.random.default_rng(4)
    wild = rng.random(len(df)) < 0.10
    df.loc[wild, "r"] *= 3.0
    median = refit.fit_training_curve(df, card_curve(), weights="patch_median")
    plain = refit.fit_training_curve(df, card_curve(), weights="patch")
    assert median.meta["weights"] == "patch_median"
    assert abs(median.predict(15.0) - 2.6 * 15) < 2.0
    assert plain.predict(15.0) - 2.6 * 15 > 3.0
    np.testing.assert_allclose(invert_response(median, median.predict(15.0)), 15.0, atol=1.0)
