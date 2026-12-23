"""summarize_phase5.py on made-up results: the table, the aggregation and the figures."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("summarize_phase5", ROOT / "scripts" / "summarize_phase5.py")
summ = importlib.util.module_from_spec(spec)
spec.loader.exec_module(summ)


def fake_results(tmp_path):
    rng = np.random.default_rng(0)
    rows = []
    errors = {"none": 4.0, "A_card": 3.0, "A_scene": 2.0}
    for scene in range(4):
        for config in ("f1.5_N1.8", "f4.0_N2.8"):
            for seed in (0, 1):
                for method, error in errors.items():
                    run_id = f"s{scene}_{config}_untiled_{method}_s{seed}"
                    rows.append({"run_id": run_id, "scene": f"s{scene}", "config": config, "mode": "untiled",
                                 "method": method, "seed": seed, "all_n": 50,
                                 "all_median_abs_px": error + 0.1 * scene + 0.05 * seed,
                                 "all_median_rel": 0.2, "all_bias_px": 1.0, "front_median_abs_px": error,
                                 "behind_median_abs_px": error / 2, "near_focus_median_abs_px": 1.0,
                                 "far_from_focus_median_abs_px": error, "bands_2-13_median_abs_px": 1.0,
                                 "bands_13-30_median_abs_px": 2.0, "bands_30-56_median_abs_px": 3.0,
                                 "lpips_masked": 0.2, "lpips_full": 0.1, "ssim_masked": 0.8, "ssim_full": 0.9,
                                 "psnr_masked": 25.0, "psnr_full": 27.0, "lights_share_blurred": 0.25})
                    folder = tmp_path / run_id
                    folder.mkdir()
                    r_star = rng.uniform(2, 50, 100)
                    np.savez(folder / "patches.npz", r=r_star * 1.1, r_star=r_star, valid=np.ones(100, bool))
        rows.append({"run_id": "", "scene": f"s{scene}", "config": "f1.5_N1.8", "mode": "gt", "method": "GT",
                     "seed": -1, "all_median_abs_px": 0.3, "lights_share_blurred": 0.5})
    return pd.DataFrame(rows)


def test_change_interval_matches_the_change_of_the_means():
    # tiled B in Phase 5: better in most scenes, +58% in one scene whose baseline is already small.
    base = np.array([5.75, 1.52, 4.52, 1.52, 2.92, 4.31, 4.39, 3.38])
    method = np.array([4.29, 2.41, 2.11, 1.54, 1.64, 2.37, 1.18, 2.46])
    point = 100 * (method.mean() / base.mean() - 1)
    low, high = summ.bootstrap_change(method, base, np.random.default_rng(0))
    assert low < point < high
    assert high < 5  # the mean of per-scene percentages would be pulled up by the small baselines
    per_scene_mean = np.mean(100 * (method / base - 1))
    assert per_scene_mean > point + 5  # the two definitions really differ here
    assert summ.bootstrap_change(method[:1], base[:1], np.random.default_rng(0))[0] != summ.bootstrap_change(
        method[:1], base[:1], np.random.default_rng(0))[0]  # one scene: nan


def test_summary_numbers_and_files(tmp_path):
    data = fake_results(tmp_path)
    df = data[data["mode"] != "gt"]
    summary = summ.summarize(df).set_index("method")
    assert summary.loc["none", "all_median_abs_px"] == pytest.approx(4.0 + 0.15 + 0.025)
    # A_scene is 2 px lower than none in every scene: -2 / 4.175 of the mean
    assert summary.loc["A_scene", "all_median_abs_px_vs_none_pct"] == pytest.approx(-100 * 2 / 4.175)
    assert summary.loc["A_scene", "all_median_abs_px_vs_none_lo"] < summary.loc["A_scene", "all_median_abs_px_vs_none_hi"] < 0
    assert summary.loc["none", "all_median_abs_px_seed_std"] == pytest.approx(0.025)
    text = summ.markdown(summary.reset_index(), data[data["mode"] == "gt"], df)
    assert "| untiled | A_scene |" in text and "Reference row" in text and "-48%" in text
    summ.breakdown_figure(df, tmp_path / "b.png")
    summ.scatter_figure(tmp_path, df, tmp_path / "s.png")
    assert (tmp_path / "b.png").stat().st_size > 1000 and (tmp_path / "s.png").stat().st_size > 1000
