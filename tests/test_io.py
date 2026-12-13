import json

import numpy as np
import pytest

from bokehfid import io
from bokehfid.io import (
    linear_to_srgb,
    load_depth,
    load_image_float,
    save_png,
    save_run_meta,
    srgb_to_linear,
)


def test_srgb_linear_round_trip():
    x = np.linspace(0.0, 1.0, 4097)
    np.testing.assert_allclose(linear_to_srgb(srgb_to_linear(x)), x, atol=1e-6)
    np.testing.assert_allclose(srgb_to_linear(linear_to_srgb(x)), x, atol=1e-6)


def test_srgb_known_values():
    np.testing.assert_allclose(srgb_to_linear([0.0, 0.04045, 1.0]), [0.0, 0.04045 / 12.92, 1.0])
    np.testing.assert_allclose(linear_to_srgb([0.0, 0.0031308, 1.0]), [0.0, 0.0031308 * 12.92, 1.0])
    np.testing.assert_allclose(srgb_to_linear(0.5), 0.21404114, atol=1e-7)


def test_png_round_trip(tmp_path):
    img = np.random.default_rng(0).random((16, 24, 3), dtype=np.float32)
    path = tmp_path / "sub" / "img.png"
    save_png(path, img)
    loaded = load_image_float(path)
    assert loaded.dtype == np.float32
    assert loaded.shape == img.shape
    np.testing.assert_allclose(loaded, img, atol=0.5 / 255 + 1e-6)


def test_png_clips_and_loads_gray_as_rgb(tmp_path):
    path = tmp_path / "gray.png"
    save_png(path, np.array([[-1.0, 2.0]]))
    np.testing.assert_array_equal(load_image_float(path), [[[0, 0, 0], [1, 1, 1]]])


def test_run_meta(tmp_path):
    path = tmp_path / "run.json"
    save_run_meta(path, {"seed": np.int64(1), "levels": np.array([0, 10]), "out": tmp_path})
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["seed"] == 1
    assert record["levels"] == [0, 10]
    assert record["out"] == tmp_path.as_posix()
    assert "git_commit" in record


def _scene(tmp_path, planar):
    meta = {"z_pass_is_planar": planar,
            "camera": {"f_mm": 50.0, "sensor_mm": 36.0, "width_px": 8, "height_px": 8}}
    (tmp_path / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return tmp_path


@pytest.mark.parametrize("planar", [True, False])
def test_load_depth(tmp_path, monkeypatch, planar):
    stored = np.full((8, 8, 3), 3.0, dtype=np.float32)
    stored[0, 0] = 1e10
    monkeypatch.setattr(io, "load_exr", lambda path: stored)
    depth = load_depth(_scene(tmp_path, planar))
    assert depth.shape == (8, 8) and depth.dtype == np.float32
    assert np.isinf(depth[0, 0])
    if planar:
        assert np.all(depth.ravel()[1:] == 3.0)
    else:
        # Ray distances: planar depth is shorter, more so away from the centre.
        assert depth[0, 7] < depth[3, 3] < 3.0


def test_load_depth_needs_the_pass_type(tmp_path):
    with pytest.raises(ValueError):
        load_depth(_scene(tmp_path, None))
