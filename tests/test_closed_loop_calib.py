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
