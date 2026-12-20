"""The Phase 3 closed loop on a small fake scene, with a fake BokehNet that follows curve c."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from bokehfid import closed_loop as cl
from bokehfid import maps
from bokehfid.io import save_png, srgb_to_linear
from bokehfid.measure import disc_blur
from bokehfid.optics import Camera, coc_diameter_px
from bokehfid.response import ResponseCurve

ROOT = Path(__file__).resolve().parents[1]
CURVE = ResponseCurve.from_json(ROOT / "reports" / "response" / "response_texture_c.json")
CONFIG = {"name": "f1.5_N1.8", "focus_m": 1.5, "N": 1.8}
# Half the sensor on half the pixels: the same pixel size, so the same blur in px as at 1024.
CAM = Camera(50.0, 18.0, 512, 512)
BOXES = [[6, 6, 250, 250], [262, 6, 506, 250], [6, 262, 250, 506], [262, 262, 506, 506]]
DEPTHS = [0.7, 1.25, 4.0, 11.0]  # r* about 30, 5.3, 16.5 and 22.8 px
META = {"scene_id": "texture_fake", "kind": "texture", "z_pass_is_planar": True,
        "camera": {"f_mm": 50.0, "sensor_mm": 18.0, "width_px": 512, "height_px": 512},
        "configs": [CONFIG],
        "planes": [{"id": i, "depth_m": d, "bbox_px": b}
                   for i, (d, b) in enumerate(zip(DEPTHS, BOXES))]}
GRID = np.arange(0, 61, 1.0)


def blur_planes(sharp_lin, diameters):
    out = np.array(sharp_lin, dtype=np.float64)
    for (x0, y0, x1, y1), d in zip(BOXES, diameters):
        out[y0:y1, x0:x1] = disc_blur(sharp_lin, d)[y0:y1, x0:x1]
    return out


@pytest.fixture(scope="module")
def sharp():
    """Texture with detail at several scales, as an 8-bit sRGB image."""
    rng = np.random.default_rng(0)
    img = sum(np.kron(rng.random((512 // s, 512 // s, 3)), np.ones((s, s, 1))) for s in (2, 8, 32))
    return np.round(img / 3 * 255) / 255


@pytest.fixture(scope="module")
def r_true():
    return [float(coc_diameter_px(d, 1.5, 1.8, CAM)) for d in DEPTHS]


def r_star_map(r_true):
    out = np.full((512, 512), 26.3, np.float32)
    for (x0, y0, x1, y1), r in zip(BOXES, r_true):
        out[y0:y1, x0:x1] = r
    return out


def test_table_recovers_known_blur_and_sides(sharp, r_true):
    lin = srgb_to_linear(sharp)
    patches = cl.plane_patches(META)
    assert {p["plane"] for p in patches} == {0, 1, 2, 3}
    readings = cl.measure_planes(lin, {"GT": blur_planes(lin, r_true)}, patches, GRID)
    r_star = r_star_map(r_true)
    rows = cl.plane_table(META, CONFIG, CAM, r_star, {"none": r_star / 2}, readings)
    assert [row["side"] for row in rows] == ["front", "front", "behind", "behind"]
    for row, r in zip(rows, r_true):
        assert row["r_star"] == pytest.approx(r, abs=1e-4)
        assert row["D_none"] == pytest.approx(r / 2, abs=1e-4)
        assert row["r_GT"] == pytest.approx(r, abs=0.5)
        assert row["n_GT"] > 0


def test_unusable_patches_are_dropped(sharp):
    lin = srgb_to_linear(sharp)
    patches = cl.plane_patches(META)[:1]
    flat = np.full_like(lin, lin.mean())
    beyond = disc_blur(lin, 40)  # the trial range below ends at 20
    readings = cl.measure_planes(lin, {"flat": flat, "beyond": beyond}, patches, np.arange(0, 21.0))
    assert [r["used"] for r in readings] == [False, False]


def test_plane_without_usable_patches_has_no_value(r_true):
    readings = [{"plane": 0, "image": "A", "r": 12.0, "used": False},
                {"plane": 1, "image": "A", "r": 3.0, "used": True},
                {"plane": 1, "image": "A", "r": 50.0, "used": False}]
    rows = cl.plane_table(META, CONFIG, CAM, r_star_map(r_true), {}, readings)
    assert (rows[0]["r_A"], rows[0]["n_A"]) == (None, 0)
    assert (rows[1]["r_A"], rows[1]["n_A"]) == (3.0, 1)


def test_map_that_does_not_fit_the_scene_is_refused(r_true):
    with pytest.raises(ValueError, match="plane 0"):
        cl.plane_table(META, CONFIG, CAM, r_star_map(r_true[::-1]), {}, [])


def test_insets_are_three_different_planes():
    def row(plane, depth, side, r):
        return {"plane": plane, "depth": depth, "side": side, "r_star": r}

    rows = [row(0, 0.6, "front", 36), row(1, 1.25, "front", 5), row(2, 2.5, "behind", 11),
            row(3, 12, "behind", 23)]
    assert [(label, r["plane"]) for label, r in cl.pick_insets(rows)] == [
        ("front of focus", 0), ("near focus", 1), ("far behind", 3)]
    assert [label for label, _ in cl.pick_insets(rows[2:])] == ["near focus", "far behind"]


# --- the script ---

@pytest.fixture
def once(tmp_path, monkeypatch, sharp, r_true):
    """The script, a fake scene on disk, and a fake model that blurs by curve c(D)."""
    spec = importlib.util.spec_from_file_location("once", ROOT / "scripts" / "closed_loop_once.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    folder = tmp_path / "texture_fake"
    folder.mkdir()
    (folder / "meta.json").write_text(json.dumps(META))
    save_png(folder / "aif.png", sharp)
    lin = srgb_to_linear(sharp)
    depth = np.full((512, 512), np.inf, np.float32)
    for (x0, y0, x1, y1), d in zip(BOXES, DEPTHS):
        depth[y0:y1, x0:x1] = d
    exr = {"aif.exr": lin, "gt_f1.5_N1.8.exr": blur_planes(lin, r_true)}
    monkeypatch.setattr(maps, "load_depth", lambda path: depth)
    for target in (maps, module):
        monkeypatch.setattr(target, "load_exr", lambda path: exr[Path(path).name])
    monkeypatch.setattr(module, "measure_planes",
                        lambda a, b, c: cl.measure_planes(a, b, c, GRID))
    calls = []

    def fake_render(aif, defocus, seed, steps, tiled):
        calls.append((seed, tiled))
        results = {}
        for method, D in defocus.items():
            r = [float(CURVE.predict(np.median(D[y0:y1, x0:x1]))) for x0, y0, x1, y1 in BOXES]
            out = module.linear_to_srgb(np.clip(blur_planes(srgb_to_linear(aif), r), 0, 1))
            results[method] = (np.round(out * 255) / 255, {"seconds": 0.0})
        return results

    monkeypatch.setattr(module, "render", fake_render)
    args = ["--scene", str(folder), "--config", "f1.5_N1.8", "--out-root", str(tmp_path / "runs"),
            "--figure", str(tmp_path / "once.png")]
    return module, args, calls, tmp_path


def test_script_end_to_end_and_reuse(once, capsys):
    module, args, calls, tmp_path = once
    rows = module.main([*args, "--seed", "2"])
    assert calls == [(2, True)]
    for i in (0, 2, 3):  # the strongly blurred planes
        assert abs(rows[i]["r_A"] - rows[i]["r_star"]) < 1.0
        assert abs(rows[i]["r_none"] - rows[i]["r_star"]) > 1.5
    out_dir = tmp_path / "runs" / "texture_fake_f1.5_N1.8_s2"
    assert {p.name for p in out_dir.iterdir()} == {
        "out_none.png", "out_A.png", "maps.npz", "table.csv", "readings.csv", "run.json"}
    run = json.loads((out_dir / "run.json").read_text())
    assert run["seed"] == 2 and run["tiled"] is True and "git_commit" in run
    assert (tmp_path / "once.png").stat().st_size > 0
    assert "r_none" in capsys.readouterr().out

    again = module.main([*args, "--seed", "2", "--reuse"])
    assert calls == [(2, True)]  # the model did not run again
    for before, after in zip(rows, again):
        assert after["r_A"] == pytest.approx(before["r_A"], abs=1e-3)
        assert after["r_none"] == pytest.approx(before["r_none"], abs=1e-3)


def test_untiled_runs_are_kept_apart(once):
    module, args, calls, tmp_path = once
    module.main([*args, "--untiled"])
    assert calls == [(0, False)]
    out_dir = tmp_path / "runs" / "texture_fake_f1.5_N1.8_s0_untiled"
    assert json.loads((out_dir / "run.json").read_text())["tiled"] is False


def test_script_refuses_bad_input_before_the_model(once):
    module, args, calls, _ = once
    with pytest.raises(SystemExit):
        module.main([*args[:2], "--config", "f9_N9"])
    with pytest.raises(ValueError, match="locked"):
        module.main(["--scene", str(maps.LOCKED_TEST_DIR / "x"), "--config", "f1.5_N1.8"])
    assert calls == []
