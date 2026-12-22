"""Collection on fake scenes, with a fake BokehNet that blurs by a known rule (r = 1.7 D)."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from bokehfid import correction_data as cd
from bokehfid import maps
from bokehfid.io import linear_to_srgb, save_png, srgb_to_linear
from bokehfid.measure import disc_blur

ROOT = Path(__file__).resolve().parents[1]
SIZE = 512
CAMERA = {"f_mm": 50.0, "sensor_mm": 18.0, "width_px": SIZE, "height_px": SIZE}


def script(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def setup(tmp_path, monkeypatch):
    module = script(ROOT / "scripts" / "collect_train.py")
    rng = np.random.default_rng(0)
    texture = sum(np.kron(rng.random((SIZE // s, SIZE // s, 3)), np.ones((s, s, 1)))
                  for s in (2, 8, 32)) / 3
    depth = np.full((SIZE, SIZE), 6.0, np.float32)
    depth[:, : SIZE // 2] = 0.8
    for name, split in (("train_0000", "train"), ("train_0003", "val"), ("train_0007", "train")):
        folder = tmp_path / "scenes" / name
        folder.mkdir(parents=True)
        (folder / "meta.json").write_text(json.dumps({"camera": CAMERA, "split": split}))
        save_png(folder / "aif.png", texture)
    (tmp_path / "scenes" / "train_0001").mkdir()  # not rendered yet
    monkeypatch.setattr(maps, "load_depth", lambda folder: depth)
    monkeypatch.setattr(cd, "TRIAL_BLURS", np.arange(0, 81, 2.0))
    calls, modes = [], []

    def make_renderer(steps, tiled=False):
        def render(aif, D, seed):
            calls.append((seed, float(D.max())))
            modes.append(tiled)
            lin, out = srgb_to_linear(aif), np.empty_like(aif)
            for level in np.unique(D):
                out = np.where((D == level)[..., None], disc_blur(lin, 1.7 * level), out)
            return np.round(linear_to_srgb(np.clip(out, 0, 1)) * 255) / 255, {"seconds": 0.0}
        return render

    monkeypatch.setattr(module, "make_renderer", make_renderer)
    args = ["--scene-root", str(tmp_path / "scenes"), "--out", str(tmp_path / "collect")]
    module.modes = modes
    return module, args, calls, tmp_path


def test_collect_resume_and_figure(setup, capsys):
    module, args, calls, tmp_path = setup
    folder = tmp_path / "collect"
    module.main([*args, "--dry-run"])
    assert calls == [] and not folder.exists()
    module.main([*args, "--limit", "1"])
    assert len(calls) == 1
    module.main([*args, "--first", "0", "--count", "4"])
    assert len(calls) == 4  # two scenes, two cameras each; the first run is not repeated
    assert {p.stem for p in folder.glob("*.json")} == {
        "train_0000_0", "train_0000_1", "train_0003_0", "train_0003_1"}
    assert all(10 <= largest <= 33.001 for _, largest in calls)
    assert len(set(calls)) == 4  # different cameras and seeds

    sample = cd.load_sample(folder, "train_0000_0")
    meta = sample["meta"]
    assert meta["tiled"] is False and meta["split"] == "train" and "git_commit" in meta
    assert sample["aif_256"].shape == (3, 256, 256) and sample["r_grid"].shape == (15, 15)
    assert np.abs(sample["D_signed_256"]) == pytest.approx(sample["D_256"], abs=1e-4)
    _, valid = cd.sample_masks(sample)
    assert valid.sum() >= 100
    assert not valid[:, 7].any()  # straddles the two depths
    # Every valid reading is right. Without the disc rule, some near the depth edge would not be.
    assert sample["r_grid"][valid] == pytest.approx(1.7 * sample["D_mean_grid"][valid], abs=0.8)
    assert "val: 2 runs" in capsys.readouterr().out

    # Collected again from nothing, a run is the same.
    (folder / "train_0000_0.json").unlink()
    module.main([*args, "--count", "1"])
    assert calls[4] == calls[0]

    figure = script(ROOT / "scripts" / "reports" / "phase4_one_scene_figure.py")
    figure.main(["train_0000_0", "--data", str(folder), "--out", str(tmp_path / "figures"),
                 "--curve", str(ROOT / "reports/response/response_texture_c.json")])
    assert (tmp_path / "figures" / "train_0000_0.png").stat().st_size > 0


def test_the_large_D_camera(setup):
    module, args, calls, tmp_path = setup
    module.main([*args, "--count", "4", "--cameras", "2"])
    assert {p.stem for p in (tmp_path / "collect").glob("*.json")} == {"train_0000_2",
                                                                       "train_0003_2"}
    assert all(33 <= largest <= 100.001 for _, largest in calls)


def test_remeasure(setup, monkeypatch):
    module, args, calls, tmp_path = setup
    old, new = tmp_path / "collect", tmp_path / "wide"
    module.main([*args, "--count", "1"])
    before = {p.name: p.read_bytes() for p in old.iterdir()}
    again = [*args[:2], "--remeasure", "--source", str(old), "--out", str(new)]
    module.main(again)
    assert len(calls) == 2  # BokehNet did not run again
    first, second = (cd.load_sample(folder, "train_0000_0") for folder in (old, new))
    assert {p.name for p in new.iterdir()} == set(before)  # only what exists in the source
    for key in first.keys() - {"meta"}:
        assert second[key] == pytest.approx(first[key], rel=1e-3, abs=1e-3), key
    assert second["meta"]["render_git_commit"] == first["meta"]["git_commit"]
    assert second["meta"]["seed"] == first["meta"]["seed"]

    (new / "train_0000_0.json").unlink()
    monkeypatch.setattr(cd, "TRIAL_BLURS", np.arange(0, 121, 2.0))
    module.main(again)
    assert cd.load_sample(new, "train_0000_0")["meta"]["r_limit"] == 120
    assert {p.name: p.read_bytes() for p in old.iterdir()} == before
    with pytest.raises(SystemExit):
        module.main([*args, "--remeasure", "--source", str(old)])  # over its own source


def test_a_failed_run_does_not_stop_the_others(setup, monkeypatch):
    module, args, calls, tmp_path = setup
    good = module.make_renderer(28)

    def sometimes(aif, D, seed):
        if not calls:
            calls.append(None)
            raise RuntimeError("out of memory")
        return good(aif, D, seed)

    monkeypatch.setattr(module, "make_renderer", lambda steps, tiled=False: sometimes)
    with pytest.raises(SystemExit):
        module.main([*args, "--count", "1"])
    assert [p.stem for p in (tmp_path / "collect").glob("*.json")] == ["train_0000_1"]


def test_no_scenes(setup):
    module, args, *_ = setup
    with pytest.raises(SystemExit, match="no rendered scenes"):
        module.main([*args, "--first", "50"])


def test_tiled_collection(setup):
    from bokehfid import tiles

    module, args, calls, tmp_path = setup
    module.main([*args, "--count", "1", "--tiled"])
    assert module.modes == [True, True]  # BokehNet ran tiled
    sample = cd.load_sample(tmp_path / "collect", "train_0000_0")
    assert sample["meta"]["tiled"] is True
    _, signed = cd.camera_maps(maps.load_depth(None), "train_0000", 0)
    want = cd.area_average(tiles.tile_lowest(np.abs(signed)))
    assert sample["D_tile_low_256"] == pytest.approx(want, abs=1e-4)
    assert len(cd.CorrectionDataset(tmp_path / "collect", "train")[0]) == 5

    assert module.output_folder(0, None, tiled=True) == ROOT / "data" / "collect_tiled"
    assert module.output_folder(0, None) == ROOT / "data" / "collect_wide"
    with pytest.raises(SystemExit):
        module.main([*args, "--tiled", "--cameras", "2", "--dry-run"])

    # --remeasure does not cross modes: tiled runs are not measured into an untiled folder.
    new = tmp_path / "again"
    with pytest.raises(SystemExit):
        module.main([*args[:2], "--remeasure", "--source", str(tmp_path / "collect"), "--out",
                     str(new)])
    assert not list(new.glob("*.json"))
