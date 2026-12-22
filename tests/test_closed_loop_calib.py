"""Step 4 on a fake scene: the untiled fit, the runs, resuming, and the before/after table."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bokehfid import closed_loop as cl
from bokehfid import maps
from bokehfid.io import linear_to_srgb, save_png, srgb_to_linear
from bokehfid.measure import disc_blur
from bokehfid.optics import Camera, coc_diameter_px
from bokehfid.response import ResponseCurve

ROOT = Path(__file__).resolve().parents[1]
CAM = Camera(50.0, 18.0, 512, 512)  # the pixel size of the real scenes
BOXES = [[4, 4, 508, 252], [4, 260, 508, 508]]
DEPTHS = [0.8, 6.0]
GRID = np.arange(0, 41, 1.0)
CAMERA = {"f_mm": 50.0, "sensor_mm": 18.0, "width_px": 512, "height_px": 512}
TEXTURE = {"scene_id": "texture_00", "kind": "texture", "z_pass_is_planar": True, "camera": CAMERA,
           "configs": [{"name": "f1.5_N1.8", "focus_m": 1.5, "N": 1.8}],
           "planes": [{"id": i, "depth_m": d, "bbox_px": b}
                      for i, (d, b) in enumerate(zip(DEPTHS, BOXES))]}
POINTS = {"scene_id": "points_00", "kind": "points", "z_pass_is_planar": True, "camera": CAMERA,
          "configs": TEXTURE["configs"],
          "spheres": [{"id": 0, "center_px": [256.0, 256.0], "depth_m": 6.0, "diameter_px": 2.5}]}


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def untiled_curve(tmp_path_factory):
    """analyze_response.py --untiled on the Phase 2 readings, relabelled as untiled."""
    folder = tmp_path_factory.mktemp("fit")
    df = pd.read_csv(ROOT / "reports" / "phase2_samples.csv")
    df = df[df.tiled].assign(tiled=False)
    df.to_csv(folder / "samples.csv", index=False)
    module = script("analyze_response")
    old = sys.argv
    sys.argv = ["x", "--untiled", "--csv", str(folder / "samples.csv"), "--out", str(folder),
                "--reports", str(folder), "--figure", str(folder / "f.png")]
    try:
        module.main()
    finally:
        sys.argv = old
    return folder / "response_texture_untiled_c.json"


def test_untiled_fit_is_labelled_and_complete(untiled_curve):
    curve = ResponseCurve.from_json(untiled_curve)
    assert curve.meta["tiled"] is False and curve.option == "c" and curve.r_sharp is not None
    # Same readings, so the same curve as the tiled fit.
    tiled = ResponseCurve.from_json(ROOT / "reports/response/response_texture_c.json")
    assert curve.iso_y == pytest.approx(tiled.iso_y)


def blur_planes(sharp_lin, diameters):
    out = np.array(sharp_lin, dtype=np.float64)
    for (x0, y0, x1, y1), d in zip(BOXES, diameters):
        out[y0:y1, x0:x1] = disc_blur(sharp_lin, d)[y0:y1, x0:x1]
    return out


@pytest.fixture
def calib(tmp_path, monkeypatch, untiled_curve):
    module = script("closed_loop_calib")
    rng = np.random.default_rng(0)
    texture = sum(np.kron(rng.random((512 // s, 512 // s, 3)), np.ones((s, s, 1)))
                  for s in (2, 8, 32)) / 3
    yy, xx = np.mgrid[:512, :512] + 0.5
    light = np.repeat(((xx - 256) ** 2 + (yy - 256) ** 2 <= 4)[..., None] * 1.0, 3, axis=2)
    sharp = {"texture_00": texture, "points_00": light}
    for name, meta in (("texture_00", TEXTURE), ("points_00", POINTS)):
        (tmp_path / "scenes" / name).mkdir(parents=True)
        (tmp_path / "scenes" / name / "meta.json").write_text(json.dumps(meta))
        save_png(tmp_path / "scenes" / name / "aif.png", sharp[name])
    r_true = [float(coc_diameter_px(d, 1.5, 1.8, CAM)) for d in DEPTHS]
    lin = srgb_to_linear(np.round(texture * 255) / 255)
    depth = np.full((512, 512), 6.0, np.float32)
    depth[:256] = DEPTHS[0]

    def exr(path):
        path = Path(path)
        if path.parent.name == "points_00":
            return disc_blur(light, 20)
        return lin if path.name == "aif.exr" else blur_planes(lin, r_true)

    monkeypatch.setattr(maps, "load_depth", lambda folder: depth)
    monkeypatch.setattr(maps, "load_exr", exr)
    monkeypatch.setattr(module, "load_exr", exr)
    monkeypatch.setattr(module, "TEXTURE_SCENES", ("texture_00",))
    monkeypatch.setattr(module, "measure_planes", lambda a, b, c: cl.measure_planes(a, b, c, GRID))
    curve = ResponseCurve.from_json(untiled_curve)
    calls = []

    def make_renderer(steps):
        def render(aif, D, tiled):  # follows the curve exactly; tiled blurs half as much
            calls.append(tiled)
            scale = 0.5 if tiled else 1.0
            r = [scale * float(curve.predict(np.median(D[y0:y1, x0:x1])))
                 for x0, y0, x1, y1 in BOXES]
            out = linear_to_srgb(np.clip(blur_planes(srgb_to_linear(aif), r), 0, 1))
            return np.round(out * 255) / 255, {"seconds": 0.0}
        return render

    monkeypatch.setattr(module, "make_renderer", make_renderer)
    args = ["--scene-root", str(tmp_path / "scenes"), "--out", str(tmp_path / "out"),
            "--curve", str(untiled_curve)]
    return module, args, calls, tmp_path


def test_all_runs_resume_and_table(calib, capsys):
    module, args, calls, tmp_path = calib
    module.main([*args, "--limit", "1"])
    assert calls == [False]
    module.main(args)
    assert calls == [False] * 4 + [True]  # none, A, 2 point runs, then the tiled reference
    module.main(args)
    assert len(calls) == 5  # nothing left to do

    df = pd.read_csv(tmp_path / "out" / "closed_loop.csv")
    planes = cl.plane_medians(df).set_index(["method", "object"])
    for plane in ("plane_0", "plane_1"):
        wanted = planes.loc[("A", plane), "r_star"]
        assert planes.loc[("A", plane), "r_gt"] == pytest.approx(wanted, abs=0.5)
        assert planes.loc[("A", plane), "r"] == pytest.approx(wanted, abs=0.7)
        assert planes.loc[("none", plane), "r"] < wanted - 1
        assert planes.loc[("none_tiled", plane), "r"] < planes.loc[("none", plane), "r"]
    assert list(planes.loc["A"].side) == ["front", "behind"]
    assert len(df[df.kind == "points"]) == 2 and df[df.kind == "points"].r_gt.notna().all()

    script("analyze_closed_loop").main(["--csv", str(tmp_path / "out" / "closed_loop.csv"),
                                        "--figure", str(tmp_path / "loop.png")])
    assert (tmp_path / "loop.png").stat().st_size > 0
    assert "none_tiled" in capsys.readouterr().out


def test_tiled_curve_is_refused_before_the_model(calib):
    module, args, calls, _ = calib
    args = [*args[:-1], str(ROOT / "reports/response/response_texture_c.json")]
    with pytest.raises(ValueError, match="without tiles"):
        module.main(args)
    assert calls == []


def test_error_table_uses_planes_that_every_method_measured():
    rows = []
    for obj, r_star, none, a in (("p0", 20, 15, 21), ("p1", 10, 8, np.nan), ("p2", 1, 2, 3)):
        for method, r in (("none", none), ("A", a)):
            rows.append(dict(scene="s", config="c", object=obj, side="front", method=method,
                             r_star=r_star, r=r))
    table = cl.error_table(pd.DataFrame(rows)).set_index("method")
    assert list(table.n) == [2, 2]  # p1 is dropped for both
    assert table.loc["none", "bias"] == pytest.approx(-2)      # (-5 + 1) / 2
    assert table.loc["none", "median_rel"] == pytest.approx(0.25)  # p2 is too sharp to count
    assert table.loc["A", "mean_abs"] == pytest.approx(1.5)


def tile_model_file(tmp_path):
    from bokehfid.correction import TileModel

    x = np.linspace(0.0, 100.0, 51)
    curves = [ResponseCurve(x.tolist(), (s * x).tolist(), s, 0.0, 100 * s, 1.0, "texture", "b",
                            None, {"tiled": True}) for s in (1.0, 0.8, 0.6)]
    path = tmp_path / "out" / "response" / "tile_model.json"
    TileModel(curves).to_json(path)
    return path


def test_tiled_A_runs_are_opt_in_and_record_what_they_asked(calib):
    module, args, calls, tmp_path = calib
    module.main(args)
    assert len(calls) == 5                       # the default plan has no tiled_A part
    df = pd.read_csv(tmp_path / "out" / "closed_loop.csv")
    assert not df.method.isin(module.TILED_A_METHODS).any()

    with pytest.raises(SystemExit, match="--anchor-px"):
        module.main([*args, "--only", "tiled_A"])
    assert len(calls) == 5                       # refused before any run

    tile_model = tile_model_file(tmp_path)
    module.main([*args, "--only", "tiled_A", "--anchor-px", "32", "--tile-model", str(tile_model),
                 "--scene", "texture_00"])
    assert calls[5:] == [True, True, True]
    df = pd.read_csv(tmp_path / "out" / "closed_loop.csv")
    assert set(df[df.method.isin(module.TILED_A_METHODS)].method) == set(module.TILED_A_METHODS)

    folder = tmp_path / "out" / "closed_loop"
    anchor = folder / "texture_00_f1.5_N1.8_A_anchor_s0"
    maps = np.load(anchor / "maps.npz")
    assert maps["anchor_mask"].sum() == 32 * 32      # a 512 px image has one tile, so one window
    assert (maps["D"][maps["anchor_mask"]] == 0).all()
    info = json.loads((anchor / "run.json").read_text())
    assert info["anchor_px"] == 32 and len(info["map_info"]["spots"]) == 1
    aware = json.loads((folder / "texture_00_f1.5_N1.8_A_tileaware_s0" / "run.json").read_text())
    assert aware["map_info"]["settled"] is True and aware["tile_model"].endswith("tile_model.json")
    plain = np.load(folder / "texture_00_f1.5_N1.8_A_tiled_s0" / "maps.npz")
    assert "anchor_mask" not in plain.files

    module.main([*args, "--only", "tiled_A", "--anchor-px", "32", "--tile-model", str(tile_model)])
    assert len(calls) == 8                       # resumed: nothing new


def test_analysis_prints_the_tiled_bands_the_rule_and_the_anchor_cost(calib, monkeypatch, capsys):
    import bokehfid.io as io_module

    module, args, calls, tmp_path = calib
    module.main(args)
    module.main([*args, "--only", "tiled_A", "--anchor-px", "32",
                 "--tile-model", str(tile_model_file(tmp_path))])
    scenes = tmp_path / "scenes"
    (scenes / "texture_00" / "gt_f1.5_N1.8.exr").write_bytes(b"")
    gt = srgb_to_linear(io_module.load_image_float(scenes / "texture_00" / "aif.png"))
    monkeypatch.setattr(io_module, "load_exr", lambda path: gt)

    capsys.readouterr()
    script("analyze_closed_loop").main([
        "--csv", str(tmp_path / "out" / "closed_loop.csv"), "--figure", str(tmp_path / "loop.png"),
        "--tiled-figure", str(tmp_path / "tiled.png"), "--scenes", str(scenes),
        "--loop-dir", str(tmp_path / "out" / "closed_loop")])
    text = capsys.readouterr().out
    assert (tmp_path / "tiled.png").stat().st_size > 0
    for name in ("A_tiled", "A_anchor", "A_tileaware", "none_tiled"):
        assert name in text
    assert text.count("rule of 2026-12-22") == 3
    assert "Image cost of the anchors" in text and "psnr" in text
    # the untiled tables did not lose planes to the tiled methods
    assert "none_tiled" in text and "A_tiled" not in text.split("Tiled, by band")[0]


def test_tiled_A_plan_lists_three_methods_per_scene_and_lens():
    module = script("closed_loop_calib")
    metas = {name: {**TEXTURE, "scene_id": name} for name in module.TEXTURE_SCENES}
    metas["points_00"] = POINTS
    metas = {k: {**v, "configs": [{"name": f"c{i}", "focus_m": 1.5, "N": 1.8} for i in range(6)]}
             for k, v in metas.items()}
    plan = [run for run in module.make_plan(metas) if run["part"] == "tiled_A"]
    assert len(plan) == 4 * 6 * 3 == 72 and all(run["tiled"] for run in plan)


def test_a_tiled_curve_is_refused_for_untiled_A_and_the_other_way_round():
    module = script("closed_loop_calib")
    tiled = ROOT / "reports/response/response_texture_c.json"
    assert module.load_curve(tiled, tiled=True).meta["tiled"] is True
    with pytest.raises(ValueError, match="with tiles"):
        module.load_curve(ROOT / "reports/response/response_texture_untiled_c.json", tiled=True)
