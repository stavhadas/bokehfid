import json

import numpy as np

from bokehfid.io import (
    linear_to_srgb,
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
