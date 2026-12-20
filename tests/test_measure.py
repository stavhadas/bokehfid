"""Synthetic data only. Agreement with Blender's renders is checked in Phase 1 Step 6."""

import numpy as np
import pytest

from bokehfid.measure import (
    DEFAULT_D_GRID,
    crop_padded,
    disc_blur,
    disc_kernel,
    effective_blur_error,
    measure_disc,
    measure_effective_blur,
    measure_effective_blur_boxes,
    measure_effective_blur_grid,
)


def draw_disc(diameter, center, size=200, level=0.6, background=0.02, supersample=16):
    """Anti-aliased disc at any sub-pixel centre, drawn independently of disc_kernel."""
    points = (np.arange(size * supersample) + 0.5) / supersample
    cx, cy = center
    inside = (points[None, :] - cx) ** 2 + (points[:, None] - cy) ** 2 <= (diameter / 2) ** 2
    coverage = inside.reshape(size, supersample, size, supersample).mean(axis=(1, 3))
    return background + (level - background) * coverage


def texture(size, seed=0):
    """Random color texture with detail at several scales, values in about [0.1, 0.9]."""
    rng = np.random.default_rng(seed)
    total = np.zeros((size, size, 3))
    for scale in (1, 4, 16, 64):
        coarse = rng.random((size // scale + 1, size // scale + 1, 3)) - 0.5
        total += np.repeat(np.repeat(coarse, scale, 0), scale, 1)[:size, :size]
    return 0.5 + 0.4 * total / np.abs(total).max()


def test_disc_kernel():
    for d in (0.0, 1.0):
        np.testing.assert_array_equal(disc_kernel(d), [[1.0]])
    for d in (3.0, 7.5, 20.0):
        kernel = disc_kernel(d)
        assert kernel.shape[0] % 2 == 1
        assert kernel.sum() == pytest.approx(1.0)
        np.testing.assert_allclose(kernel, kernel.T)
        np.testing.assert_allclose(kernel, kernel[::-1, ::-1])
    # Inside pixels all weigh the same, about 1 / area.
    assert disc_kernel(20.0)[10, 10] == pytest.approx(1 / (np.pi * 100), rel=0.01)
    with pytest.raises(ValueError):
        disc_kernel(-1.0)


def test_disc_blur_matches_direct_convolution():
    img = texture(40)
    kernel = disc_kernel(9.0)
    half = kernel.shape[0] // 2
    padded = np.pad(img, ((half, half), (half, half), (0, 0)), mode="reflect")
    direct = np.array([
        [(padded[y:y + 2 * half + 1, x:x + 2 * half + 1] * kernel[..., None]).sum((0, 1))
         for x in range(40)]
        for y in range(40)
    ])
    np.testing.assert_allclose(disc_blur(img, 9.0), direct, atol=1e-10)
    np.testing.assert_array_equal(disc_blur(img, 0.0), img)


@pytest.mark.parametrize("diameter", [6, 12, 25, 40])
@pytest.mark.parametrize("center", [(100.0, 100.0), (100.3, 99.8)])
def test_measure_disc(diameter, center):
    result = measure_disc(draw_disc(diameter, center), center, 80)
    assert result["diameter_px"] == pytest.approx(diameter, abs=0.5)
    # Partly covered edge pixels pull the median down a little on the smallest discs.
    assert result["plateau"] == pytest.approx(0.6, abs=0.02)
    assert result["background"] == pytest.approx(0.02)


def test_measure_disc_with_render_noise():
    # About the noise of the largest disc of a point board: 21 ray hits per pixel.
    img = draw_disc(54, (100, 100), background=0.0)
    img *= np.random.default_rng(1).poisson(21, img.shape) / 21
    assert measure_disc(img, (100, 100), 100)["diameter_px"] == pytest.approx(54, abs=0.5)


def test_measure_disc_edge_cases():
    img = draw_disc(30, (100, 100))
    for too_small in (24, 30, 31):
        with pytest.raises(ValueError):
            measure_disc(img, (100, 100), too_small)
    assert measure_disc(img, (100, 100), 40)["diameter_px"] == pytest.approx(30, abs=0.5)
    assert measure_disc(np.zeros((100, 100, 3)), (50, 50), 40)["diameter_px"] == 0.0


def measure_blurred(d, size, box, gain=1.0, offset=0.0, seed=0):
    sharp = texture(size, seed)
    return measure_effective_blur(sharp, gain * disc_blur(sharp, d) + offset, box)


@pytest.mark.parametrize("d", [0, 4, 10, 20, 35])
@pytest.mark.parametrize("gain, offset", [(1.0, 0.0), (0.9, 0.02)])
def test_effective_blur_small(d, gain, offset):
    result = measure_blurred(d, 256, (64, 64, 192, 192), gain, offset)
    assert result["d_eff"] == pytest.approx(d, abs=0.5)
    assert result["confidence"] > 0.9
    assert result["err_curve"].shape == DEFAULT_D_GRID.shape


@pytest.mark.parametrize("d", [80, 160])
def test_effective_blur_large(d):
    result = measure_blurred(d, 768, (192, 192, 576, 576), gain=0.9, offset=0.02)
    assert result["d_eff"] == pytest.approx(d, abs=3)


def test_flat_patch_has_low_confidence():
    flat = np.full((128, 128, 3), 0.4)
    result = measure_effective_blur(flat, flat, (32, 32, 96, 96))
    assert result["confidence"] == 0.0
    assert result["texture_energy"] == pytest.approx(0.0)
    # With render noise in the output there is still nothing to lock on to.
    noisy = flat + np.random.default_rng(2).normal(0, 0.01, flat.shape)
    assert measure_effective_blur(flat, noisy, (32, 32, 96, 96))["confidence"] < 0.1


def test_effective_blur_error_needs_margin():
    sharp = texture(96)
    padded = crop_padded(sharp, (32, 32, 64, 64), 6)
    patch = disc_blur(sharp, 12)[32:64, 32:64]
    assert effective_blur_error(padded, patch, 12) < 1e-20
    assert effective_blur_error(padded, patch, 8) > 1e-6
    with pytest.raises(ValueError):
        effective_blur_error(padded, patch, 20)


def test_grid_agrees_with_single_box():
    sharp = texture(128)
    out = disc_blur(sharp, 7)
    out[:, 64:] = disc_blur(sharp, 15)[:, 64:]
    d_grid = np.arange(0, 30.5, 0.5)
    result = measure_effective_blur_grid(sharp, out, patch=32, stride=48, d_grid=d_grid)
    assert result["d_eff"].shape == (3, 3)
    for r in range(3):
        for c in range(3):
            box = (48 * c, 48 * r, 48 * c + 32, 48 * r + 32)
            single = measure_effective_blur(sharp, out, box, d_grid)
            for name in ("d_eff", "confidence", "texture_energy"):
                assert result[name][r, c] == pytest.approx(single[name], abs=1e-6)
    np.testing.assert_allclose(result["d_eff"][:, 0], 7, atol=0.5)
    np.testing.assert_allclose(result["d_eff"][:, 2], 15, atol=0.5)


def test_grid_agrees_with_boxes_on_hard_patches():
    """Strong blur with noise, a nearly flat corner, a gain at its limit, a gray image."""
    sharp = texture(256)
    sharp[:100, :100] = 0.5 + 1e-4 * sharp[:100, :100]
    out = 3 * disc_blur(sharp, 40) + np.random.default_rng(1).normal(0, 0.005, sharp.shape)
    d_grid = np.arange(0, 80, 4.0)
    boxes = [(x, y, x + 64, y + 64) for y in range(0, 193, 32) for x in range(0, 193, 32)]
    for a, b in ((sharp, out), (sharp[..., 0], out[..., 0])):
        result = measure_effective_blur_grid(a, b, patch=64, stride=32, d_grid=d_grid, workers=2)
        fits = measure_effective_blur_boxes(a, [b], boxes, d_grid)[0]
        for name in ("d_eff", "confidence", "texture_energy"):
            np.testing.assert_allclose(result[name].ravel(), [fit[name] for fit in fits],
                                       atol=1e-6)


def test_boxes_agree_with_single_box_for_several_outputs():
    sharp = texture(128)
    outs = [disc_blur(sharp, 5), disc_blur(sharp, 18)]
    boxes = [(0, 0, 40, 32), (70, 60, 128, 128)]
    d_grid = np.arange(0, 30.5, 0.5)
    result = measure_effective_blur_boxes(sharp, outs, boxes, d_grid)
    for j, out in enumerate(outs):
        for k, box in enumerate(boxes):
            single = measure_effective_blur(sharp, out, box, d_grid)
            np.testing.assert_allclose(result[j][k]["err_curve"], single["err_curve"], atol=1e-12)
            assert result[j][k]["d_eff"] == pytest.approx(single["d_eff"], abs=1e-6)
    with pytest.raises(ValueError):
        measure_effective_blur_boxes(sharp, outs, [(100, 100, 140, 120)], d_grid)
