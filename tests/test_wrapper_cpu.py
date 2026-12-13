import numpy as np
import torch

from bokehfid.genfocus_wrapper import defocus_to_condition, depth_to_defocus


def test_condition_shape_dtype_and_values():
    defocus = np.array([[0.0, 50.0, 150.0], [100.0, 25.0, 0.0]], dtype=np.float32)
    cond = defocus_to_condition(defocus)

    assert cond.shape == (1, 3, 2, 3)
    assert cond.dtype == torch.float32
    assert cond.min() >= 0.0 and cond.max() <= 1.0
    assert torch.equal(cond[0, 0], cond[0, 1])
    assert torch.equal(cond[0, 0], cond[0, 2])
    assert torch.equal(cond[0, 0], torch.tensor([[0.0, 0.5, 1.0], [1.0, 0.25, 0.0]]))


def test_condition_accepts_float64_and_leaves_input_unchanged():
    defocus = np.full((4, 4), 50.0)
    assert defocus_to_condition(defocus).dtype == torch.float32
    np.testing.assert_array_equal(defocus, 50.0)


def test_depth_to_defocus():
    depth = np.array([[1.0, 2.0, 4.0, 0.0]], dtype=np.float32)
    defocus = depth_to_defocus(depth, K=20, focus_xy=(1, 0))

    assert defocus.dtype == np.float32
    # Disparities 1, 0.5, 0.25 and about 0 (invalid); focus is at disparity 0.5.
    np.testing.assert_allclose(defocus, [[10.0, 0.0, 5.0, 10.0]], atol=1e-5)


def test_depth_to_defocus_clamps_focus_point():
    depth = np.array([[1.0, 2.0]], dtype=np.float32)
    np.testing.assert_allclose(depth_to_defocus(depth, 10, (99, 99)), [[5.0, 0.0]])
