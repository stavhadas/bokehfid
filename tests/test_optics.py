import numpy as np
import pytest

from bokehfid.optics import (
    Camera,
    coc_diameter_px,
    k_phys_px,
    planar_depth_from_ray_distance,
    signed_coc_px,
)

CAM = Camera()
FOCUS = 1.5
N = 1.8


def test_pixel_size():
    assert CAM.pixel_mm == pytest.approx(36.0 / 1024)


def test_worked_example():
    assert k_phys_px(FOCUS, N, CAM) == pytest.approx(40.87, rel=0.01)
    assert coc_diameter_px(np.inf, FOCUS, N, CAM) == pytest.approx(27.25, rel=0.01)
    assert coc_diameter_px(1e9, FOCUS, N, CAM) == pytest.approx(27.25, rel=0.01)


def test_zero_at_focus():
    assert coc_diameter_px(FOCUS, FOCUS, N, CAM) == 0.0
    assert signed_coc_px(FOCUS, FOCUS, N, CAM) == 0.0


def test_coc_equals_k_times_disparity_difference():
    rng = np.random.default_rng(0)
    for _ in range(50):
        focus = rng.uniform(0.3, 10.0)
        fstop = rng.uniform(1.0, 16.0)
        depth = rng.uniform(0.2, 30.0, size=(4, 5))
        coc = coc_diameter_px(depth, focus, fstop, CAM)
        assert coc.shape == depth.shape
        expected = k_phys_px(focus, fstop, CAM) * np.abs(1 / focus - 1 / depth)
        np.testing.assert_allclose(coc, expected, rtol=1e-9, atol=1e-9)


def test_grows_with_depth_behind_focus():
    coc = coc_diameter_px(np.linspace(FOCUS, 50.0, 200), FOCUS, N, CAM)
    assert np.all(np.diff(coc) > 0)


def test_scales_with_inverse_f_number():
    depth = np.array([0.6, 1.0, 3.0, 12.0])
    np.testing.assert_allclose(
        coc_diameter_px(depth, FOCUS, 2.0, CAM), 2 * coc_diameter_px(depth, FOCUS, 4.0, CAM)
    )


def test_sign_front_negative_behind_positive():
    depth = np.array([0.75, 3.0])
    signed = signed_coc_px(depth, FOCUS, N, CAM)
    assert signed[0] < 0 < signed[1]
    np.testing.assert_allclose(np.abs(signed), coc_diameter_px(depth, FOCUS, N, CAM))


@pytest.mark.parametrize("focus, fstop", [(0.05, 1.8), (1.5, 0.0)])
def test_rejects_impossible_lens(focus, fstop):
    with pytest.raises(ValueError):
        coc_diameter_px(2.0, focus, fstop, CAM)


def _cos_to_axis(cam):
    """Cosine of the angle between each pixel's ray and the optical axis, from 3D ray vectors."""
    u, v = np.meshgrid(np.arange(cam.width_px) + 0.5, np.arange(cam.height_px) + 0.5)
    rays = np.stack(
        [
            (u - cam.width_px / 2) * cam.pixel_mm,
            (v - cam.height_px / 2) * cam.pixel_mm,
            np.full(u.shape, cam.f_mm),
        ],
        axis=-1,
    )
    return rays[..., 2] / np.linalg.norm(rays, axis=-1)


def test_flat_wall_round_trip():
    cam = Camera(width_px=64, height_px=48)
    ray_dist = 3.0 / _cos_to_axis(cam)
    np.testing.assert_allclose(planar_depth_from_ray_distance(ray_dist, cam), 3.0)


def test_planar_depth_centre_and_corner():
    z = planar_depth_from_ray_distance(np.full((1024, 1024), 3.0), CAM)
    assert z[512, 512] == pytest.approx(3.0, rel=1e-6)
    # Corner pixel centre is 511.5 px from the axis in x and y; 50 mm is 1422.2 px.
    corner = 3.0 / np.sqrt(1 + 2 * (511.5 / (50.0 * 1024 / 36.0)) ** 2)
    assert z[0, 0] == pytest.approx(corner)
    assert z[-1, -1] == pytest.approx(corner)


def test_planar_depth_rejects_wrong_shape():
    with pytest.raises(ValueError):
        planar_depth_from_ray_distance(np.ones((10, 10)), CAM)
