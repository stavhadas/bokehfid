"""The validation closed loop (Phase 3 Step 6) end to end, with a fake BokehNet (r = 1.7 D)."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from bokehfid import correction_data as cd
from bokehfid import maps
from bokehfid.io import linear_to_srgb, save_png, srgb_to_linear
from bokehfid.measure import disc_blur
from bokehfid.response import ResponseCurve

ROOT = Path(__file__).resolve().parents[1]
SIZE = 512
CAMERA = {"f_mm": 50.0, "sensor_mm": 18.0, "width_px": SIZE, "height_px": SIZE}


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fake_renderer(calls):
    def make_renderer(steps, tiled=False):
        def render(aif, D, seed):
            calls.append((seed, float(D.max())))
            lin, out = srgb_to_linear(aif), np.empty_like(aif)
            for level in np.unique(D):
                out = np.where((D == level)[..., None], disc_blur(lin, 1.7 * level), out)
            return np.round(linear_to_srgb(np.clip(out, 0, 1)) * 255) / 255, {"seconds": 0.0}
        return render
    return make_renderer


def curve(slope, path):
    x = np.arange(1.0, 41.0)
    ResponseCurve(x.tolist(), (slope * x).tolist(), slope, 0.0, slope * 40, 1.0, "texture", "c",
                  None, {"tiled": False}, 1.0).to_json(path)
    return path


def test_collect_loop_and_score(tmp_path, monkeypatch, capsys):
    rng = np.random.default_rng(0)
    texture = sum(np.kron(rng.random((SIZE // s, SIZE // s, 3)), np.ones((s, s, 1)))
                  for s in (2, 8, 32)) / 3
    depth = np.full((SIZE, SIZE), 6.0, np.float32)
    depth[:, : SIZE // 2] = 0.8
    folder = tmp_path / "scenes" / "train_0003"
    folder.mkdir(parents=True)
    (folder / "meta.json").write_text(json.dumps({"camera": CAMERA, "split": "val"}))
    save_png(folder / "aif.png", texture)
    monkeypatch.setattr(maps, "load_depth", lambda f: depth)
    monkeypatch.setattr(cd, "TRIAL_BLURS", np.arange(0, 81, 2.0))
    calls = []

    collect = script("collect_train")
    monkeypatch.setattr(collect, "make_renderer", fake_renderer(calls))
    collect.main(["--scene-root", str(tmp_path / "scenes"), "--out", str(tmp_path / "collect")])
    assert len(calls) == 2

    loop = script("closed_loop_val")
    monkeypatch.setattr(loop, "make_renderer", fake_renderer(calls))
    monkeypatch.setattr(loop, "CURVES", {"A_card": curve(2.0, tmp_path / "card.json"),
                                         "A_train": curve(1.7, tmp_path / "train.json")})
    monkeypatch.setattr(loop, "REPO_ROOT", tmp_path)
    args = ["--scene-root", str(tmp_path / "scenes"), "--collected", str(tmp_path / "collect"),
            "--out", str(tmp_path / "loop")]
    loop.main(args + ["--check-none"])
    out = capsys.readouterr().out
    assert "plan 6 runs" in out and "|r difference| median 0.000 px" in out
    assert len(calls) == 2 + 6
    loop.main(args)  # resumable: nothing left
    assert len(calls) == 8

    # Same wanted map and seed for every method; A_train asks 2/1.7 times the uncorrected D.
    none = cd.load_sample(tmp_path / "loop", "train_0003_0_none")
    train = cd.load_sample(tmp_path / "loop", "train_0003_0_A_train")
    collected = cd.load_sample(tmp_path / "collect", "train_0003_0")
    np.testing.assert_allclose(train["D_mean_grid"], collected["D_mean_grid"], atol=1e-4)
    assert train["meta"]["seed"] == collected["meta"]["seed"]
    big = none["D_asked_grid"] > 5
    np.testing.assert_allclose(train["D_asked_grid"][big] / none["D_asked_grid"][big], 2 / 1.7,
                               rtol=0.02)

    analyze = script("analyze_val_loop")
    analyze.main(["--collected", str(tmp_path / "collect"), "--loop", str(tmp_path / "loop"),
                  "--figure", str(tmp_path / "fig.png")])
    out = capsys.readouterr().out
    assert "2 with all methods" in out and "success rule" in out
    assert (tmp_path / "fig.png").is_file()

    # Phase 4 Step 7: method B, from a tiny network that rests on the A_train curve. A new network
    # is A (delta = 0), so on this smooth scene B must score like A_train.
    pytest.importorskip("torch")
    from bokehfid.correction_net import CorrectionNet, save_checkpoint

    train_curve = loop.load_curve(tmp_path / "train.json")
    save_checkpoint(tmp_path / "b.pt", CorrectionNet(train_curve, base=4, depth=2), train_curve,
                    base=4, depth=2, epoch=3, lam_tv=0.0, r_max=300.0)
    b_args = ["--scene-root", str(tmp_path / "scenes"), "--collected", str(tmp_path / "collect"),
              "--out", str(tmp_path / "loop_b"), "--methods", "B", "--b-checkpoint",
              str(tmp_path / "b.pt")]
    loop.main(b_args)
    assert len(calls) == 10  # two more runs, nothing else
    loop.main(b_args)  # resumable
    assert len(calls) == 10
    b = cd.load_sample(tmp_path / "loop_b", "train_0003_0_B")
    assert b["meta"]["B"] == {"epoch": 3, "lam_tv": 0.0, "r_max": 300.0}
    np.testing.assert_allclose(b["D_mean_grid"], collected["D_mean_grid"], atol=1e-4)
    # B sees r* only on the patch grid, so a hard depth step is smoothed over a patch width and the
    # maps differ there; away from the step a new network is A.
    assert b["D_A_256"].shape == (256, 256)
    assert np.median(np.abs(b["D_256"] - b["D_A_256"])) < 0.05

    other = CorrectionNet(loop.load_curve(tmp_path / "card.json"), base=4, depth=2)
    save_checkpoint(tmp_path / "other.pt", other, loop.load_curve(tmp_path / "card.json"),
                    base=4, depth=2, epoch=1, lam_tv=0.0, r_max=300.0)
    with pytest.raises(ValueError, match="another curve than A_train"):
        loop.load_b(tmp_path / "other.pt", train_curve)

    analyze_b = script("analyze_b_loop")
    analyze_b.main(["--collected", str(tmp_path / "collect"), "--loop-a", str(tmp_path / "loop"),
                    "--loop-b", str(tmp_path / "loop_b"), "--figure", str(tmp_path / "fig_b.png")])
    out = capsys.readouterr().out
    assert "2 with all methods" in out and "success rule for B" in out
    assert "how far B moved the map" in out and (tmp_path / "fig_b.png").is_file()

    # B's second form: a new forward model is g, so inverting it asks for exactly A_train's map.
    from bokehfid.forward_net import ForwardNet, save_checkpoint as save_forward

    save_forward(tmp_path / "f.pt", ForwardNet(train_curve, base=4, depth=2), train_curve,
                 base=4, depth=2, epoch=2, lam_tv=0.0, r_max=300.0)
    f_args = ["--scene-root", str(tmp_path / "scenes"), "--collected", str(tmp_path / "collect"),
              "--out", str(tmp_path / "loop_f"), "--methods", "B_fwd", "--b-checkpoint",
              str(tmp_path / "f.pt")]
    loop.main(f_args)
    assert len(calls) == 12
    out = capsys.readouterr().out
    assert "inversion: 1 rounds, settled" in out
    f = cd.load_sample(tmp_path / "loop_f", "train_0003_0_B_fwd")
    assert f["meta"]["B_fwd"]["epoch"] == 2 and f["meta"]["inversion"]["settled"]
    np.testing.assert_allclose(f["D_256"], f["D_A_256"], atol=1e-4)  # edges stay sharp, too
    with pytest.raises(SystemExit, match="separately"):
        loop.main(f_args[:-3] + ["B", "B_fwd", "--out", str(tmp_path / "both")])

    analyze_b.main(["--collected", str(tmp_path / "collect"), "--loop-a", str(tmp_path / "loop"),
                    "--b-method", "B_fwd", "--loop-b", str(tmp_path / "loop_f"),
                    "--figure", str(tmp_path / "fig_f.png")])
    out = capsys.readouterr().out
    assert "forward model" in out and "2 with all methods" in out
    assert (tmp_path / "fig_f.png").is_file()
