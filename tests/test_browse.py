import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PIL import Image  # noqa: E402

from bokehfid import browse  # noqa: E402

CONFIGS = [f"f{focus}_N{n}" for focus in ("1.5", "4.0") for n in ("1.8", "2.8", "4.0")]


def fake_scene(folder, monkeypatch):
    folder.mkdir(parents=True)
    (folder / "meta.json").write_text(json.dumps({"configs": [{"name": n} for n in CONFIGS]}))
    for name in ["aif", *(f"gt_{n}" for n in CONFIGS)]:
        Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(folder / f"{name}.png")
    depth = np.full((8, 8), 2.0)
    depth[0, 0], depth[1, 1] = 0.7, np.inf
    monkeypatch.setattr(browse, "load_depth", lambda scene_dir: depth)
    return folder


def test_grid_has_every_image(tmp_path, monkeypatch):
    scene = browse.load_scene(fake_scene(tmp_path / "calib" / "points_00", monkeypatch))
    figure = browse.scene_figure(scene)
    titles = [axes.get_title() for axes in figure.axes if axes.get_title()]
    assert len(titles) == 8
    assert "focus 4.0 m, f/2.8" in titles
    plt.close(figure)


def test_save_sheet_and_list(tmp_path, monkeypatch):
    fake_scene(tmp_path / "calib" / "a", monkeypatch)
    (tmp_path / "calib" / "unfinished").mkdir()
    scenes = browse.list_scenes(tmp_path / "calib")
    assert [s.name for s in scenes] == ["a"]
    assert browse.save_sheet(scenes[0], tmp_path / "out" / "a.png").is_file()


def test_test_scenes_stay_locked(tmp_path, monkeypatch):
    locked = (tmp_path / "test").resolve()
    monkeypatch.setattr(browse, "LOCKED_TEST_DIR", locked)
    scene = fake_scene(locked / "desk_with_lamp", monkeypatch)
    for call in (lambda: browse.list_scenes(locked), lambda: browse.load_scene(scene),
                 lambda: browse.save_sheet(scene, tmp_path / "sheet.png"),
                 lambda: browse.load_scene(tmp_path / "calib" / ".." / "test" / scene.name)):
        with pytest.raises(ValueError, match="locked"):
            call()
    assert not (tmp_path / "sheet.png").exists()
    assert browse.load_scene(scene, unlock_test=True)["name"] == "desk_with_lamp"


def test_sample_grid_shows_random_scenes(tmp_path, monkeypatch):
    for i in range(6):
        fake_scene(tmp_path / f"train_{i:04d}", monkeypatch)
    scenes = browse.list_scenes(tmp_path)
    images, depths = browse.sample_grid_figures(scenes, seed=1, n=2)
    titles = [[a.get_title() for a in f.axes if a.get_title()] for f in (images, depths)]
    assert len(titles[0]) == 4 and titles[0] == titles[1]
    plt.close("all")


def test_the_real_test_folder_is_the_locked_one():
    assert browse.LOCKED_TEST_DIR.parts[-3:] == ("data", "scenes", "test")
