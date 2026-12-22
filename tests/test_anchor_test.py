"""The anchor test (Phase 3 Step 7): the rule that picks the window size, and the script end to end."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from bokehfid import maps
from bokehfid.io import linear_to_srgb, save_png, srgb_to_linear
from bokehfid.measure import disc_blur
from bokehfid.response import ResponseCurve

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("anchor_test", ROOT / "scripts" / "anchor_test.py")
anchor_test = importlib.util.module_from_spec(spec)
spec.loader.exec_module(anchor_test)


def rows(r_values, touches=False, confidence=0.9):
    return [{"y": 0, "x": 0, "r": r, "confidence": confidence, "touches": touches} for r in r_values]


def test_the_rule_wants_90_percent_blurred_and_a_median_near_the_curve():
    good = anchor_test.judge(rows([20.0] * 95 + [2.0] * 5), 20.0)
    assert good["passes"] and good["blurred_share"] == pytest.approx(0.95)
    assert not anchor_test.judge(rows([20.0] * 85 + [2.0] * 15), 20.0)["passes"]   # too many sharp
    assert not anchor_test.judge(rows([14.0] * 100), 20.0)["passes"]               # 30% under the curve
    assert anchor_test.judge(rows([22.9] * 100), 20.0)["passes"]                   # 14.5% over: within


def test_patches_that_touch_a_window_or_read_with_low_confidence_do_not_count():
    mixed = rows([2.0] * 50, touches=True) + rows([2.0] * 50, confidence=0.3) + rows([20.0] * 10)
    stats = anchor_test.judge(mixed, 20.0)
    assert stats["n"] == 10 and stats["passes"]
    assert anchor_test.judge(rows([2.0] * 5, touches=True), 20.0)["n"] == 0


def test_the_smallest_passing_size_is_chosen_and_size_0_is_only_the_reference():
    stats = lambda ok: {"passes": ok}   # noqa: E731
    assert anchor_test.choose_size({"0": stats(True), "16": stats(False), "32": stats(True),
                                    "64": stats(True)})[0] == 32
    size, why = anchor_test.choose_size({"0": stats(False), "16": stats(False)})
    assert size == 128 and "no size passes" in why


def test_windows_sit_at_the_tile_centres_and_the_map_is_zero_there():
    assert anchor_test.windows(0) == []
    spots = anchor_test.windows(64)
    assert len(spots) == 9 and (spots[0] == (224, 224))
    D, mask = anchor_test.build_map(64)
    assert mask.sum() == 9 * 64 * 64 - 0 or mask.sum() < 9 * 64 * 64   # overlapping tiles may share
    assert (D[mask] == 0).all() and (D[~mask] == 12).all()
    D0, mask0 = anchor_test.build_map(0)
    assert not mask0.any() and (D0 == 12).all()


def test_script_end_to_end_with_a_renderer_that_follows_the_curve(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    texture = sum(np.kron(rng.random((1024 // s, 1024 // s, 3)), np.ones((s, s, 1)))
                  for s in (2, 8, 32)) / 3
    scene = tmp_path / "card_x"
    scene.mkdir()
    (scene / "meta.json").write_text(json.dumps({"scene_id": "card_x", "kind": "card", "camera": {
        "f_mm": 50.0, "sensor_mm": 36.0, "width_px": 1024, "height_px": 1024}}))
    save_png(scene / "aif.png", texture)
    curve = ResponseCurve.from_json(anchor_test.CURVE)
    blur = float(curve.predict(anchor_test.LEVEL))

    def make_renderer(steps):
        def render(aif, D):
            lin = srgb_to_linear(aif)
            out = np.where(D[..., None] == 0, lin, disc_blur(lin, blur))
            return np.round(linear_to_srgb(np.clip(out, 0, 1)) * 255) / 255, {"seconds": 0.0}
        return render

    monkeypatch.setattr(anchor_test, "make_renderer", make_renderer)
    out = tmp_path / "out"
    args = ["--scene", str(scene), "--out", str(out), "--size", "0", "--size", "64"]
    anchor_test.main(args)
    assert (out / "size_0" / "run.json").is_file() and (out / "size_64" / "patches.csv").is_file()
    summary = json.loads((out / "summary.json").read_text())
    assert summary["stats"]["64"]["passes"], summary
    assert summary["stats"]["64"]["n"] > 300 and summary["chosen"] == 64
    assert (out / "sheet.png").stat().st_size > 0
    before = (out / "size_64" / "run.json").stat().st_mtime_ns
    anchor_test.main(args)                       # resumes: nothing is rendered again
    assert (out / "size_64" / "run.json").stat().st_mtime_ns == before
