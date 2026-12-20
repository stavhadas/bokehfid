import json
import subprocess
import sys

import numpy as np
import pytest

from bokehfid import correction_data as cd
from bokehfid.maps import physical_r_star
from bokehfid.optics import Camera


def depth_map(size=1024):
    depth = np.full((size, size), 8.0, np.float32)
    depth[: size // 2, : size // 2] = 0.7
    depth[size // 2:, size // 2:] = 2.5
    depth[:50] = np.inf
    return depth


def test_random_cameras():
    depth = depth_map(256)
    cameras = [cd.random_camera(depth, np.random.default_rng(i)) for i in range(200)]
    largest = [np.abs(cd.signed_defocus(depth, c["K"], c["disp_focus"])).max() for c in cameras]
    assert largest == pytest.approx([c["max_D"] for c in cameras], rel=1e-5)
    assert 10 <= min(largest) < 12 and 31 < max(largest) <= 33.001
    # Always focused on one of the surfaces, and each of them gets its turn.
    assert {round(c["focus_m"], 3) for c in cameras} == {0.7, 2.5, 8.0}
    assert cd.random_camera(depth, np.random.default_rng(3)) == cameras[3]


def test_the_large_D_camera():
    low, high = cd.CAMERA_D_RANGES[2]
    cameras = [cd.random_camera(depth_map(64), np.random.default_rng(i), (low, high))
               for i in range(200)]
    largest = [c["max_D"] for c in cameras]
    assert 33 <= min(largest) < 37 and 96 < max(largest) <= 100
    assert cd.CAMERA_D_RANGES[0] == cd.CAMERA_D_RANGES[1] == (10, 33)  # collect-a and collect-b


def test_scenes_that_no_camera_can_blur():
    for depth in (np.full((8, 8), np.inf), np.full((8, 8), 2.0)):
        with pytest.raises(ValueError):
            cd.random_camera(depth, np.random.default_rng(0))


def test_signed_defocus_is_the_upstream_map_with_a_sign():
    depth = depth_map(64)
    signed = cd.signed_defocus(depth, 20.0, 1 / 2.5)
    assert signed[60, 60] == 0
    wrapper = pytest.importorskip("bokehfid.genfocus_wrapper", exc_type=ImportError)
    assert np.abs(signed) == pytest.approx(wrapper.depth_to_defocus(depth, 20.0, (60, 60)), abs=1e-5)


def test_sign_says_front_or_behind():
    signed = cd.signed_defocus([1.0, 2.0, 4.0, np.inf], 10.0, 0.5)
    assert signed == pytest.approx([5.0, 0.0, -2.5, -5.0])


def test_stable_seed_is_the_same_in_another_process():
    code = "from bokehfid.correction_data import stable_seed; print(stable_seed('train_0001', 1))"
    other = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert int(other.stdout) == cd.stable_seed("train_0001", 1) != cd.stable_seed("train_0001", 0)


def test_grid_statistics_match_a_plain_loop():
    full = np.random.default_rng(0).uniform(0, 33, (256, 256))
    mean, std = cd.to_grid(full), cd.grid_std(full)
    assert mean.shape == std.shape == (7, 7)
    for row, col in ((0, 0), (2, 5), (6, 6)):
        patch = full[32 * row:32 * row + 64, 32 * col:32 * col + 64]
        assert mean[row, col] == pytest.approx(patch.mean())
        assert std[row, col] == pytest.approx(patch.std())


def test_to_grid_and_back():
    assert cd.to_grid(np.ones((1024, 1024))).shape == (31, 31)
    assert cd.to_grid_and_back(np.full((1024, 1024), 7.0)) == pytest.approx(7.0)
    # A ramp keeps its values and its place (away from the edges, where the map is held constant).
    ramp = np.tile((np.arange(1024) + 0.5) / 4, (1024, 1))
    small = cd.to_grid_and_back(ramp)
    assert small.shape == (256, 256) and small.dtype == np.float32
    assert small[100, 8:248] == pytest.approx(np.arange(8, 248) + 0.5, abs=1e-3)
    assert cd.to_grid_and_back(ramp.T) == pytest.approx(small.T)


def test_measured_r_and_r_star_get_the_same_treatment():
    """If BokehNet drew r_star perfectly, both would give the network the same input."""
    r_star = physical_r_star(depth_map(), 2.5, 1.8, Camera())
    measured = cd.to_grid(r_star)  # a perfect reading of each patch's mean blur
    assert np.array_equal(cd.grid_to_map(measured), cd.to_grid_and_back(r_star))


def test_area_average():
    img = np.random.default_rng(0).random((1024, 1024, 3))
    small = cd.area_average(img)
    assert small.shape == (256, 256, 3)
    assert small[3, 5] == pytest.approx(img[12:16, 20:24].mean(axis=(0, 1)), rel=1e-5)
    with pytest.raises(ValueError):
        cd.area_average(img[:1000, :1000])


def test_valid_mask_rules():
    #                  good  unsure  end of range  mixed D  small D  sloping
    r = np.array([     20.0, 20.0,   340.0,        20.0,    5.0,     40.0])
    conf = np.array([  0.9,  0.69,   0.9,          0.9,     0.9,     0.7])
    D_mean = np.array([12.0, 12.0,   33.0,         12.0,    2.0,     24.0])
    D_std = np.array([ 0.0,  0.0,    0.0,          0.7,     0.24,    1.1])
    tex = np.zeros(6)
    assert list(cd.readable(r, conf, tex)) == [True, False, False, True, True, True]
    one_depth = np.zeros(6)
    assert list(cd.valid_mask(r, conf, tex, D_mean, D_std, one_depth)) == [
        True, False, False, False, True, True]
    assert not cd.valid_mask(r, conf, tex, D_mean, D_std, one_depth,
                             cd.Thresholds(texture_min=1e-4)).any()
    # Another depth within the blur's reach: up to 10% of D is allowed, and always 1 unit.
    around = np.array([1.1, 0, 0, 0, 0.9, 2.5])
    assert list(cd.valid_mask(r, conf, tex, D_mean, D_std, around)) == [
        True, False, False, False, True, False]


def test_disc_range_grows_with_the_blur():
    """A patch next to a depth edge is fine until its blur reaches over the edge."""
    for level, distance in ((20, 29), (60, 87)):  # blur 58 and 174 px, so it reaches this far
        signed = np.full((256, 256), float(level))
        signed[:, 128:] = -5.0  # the edge is at x = 512 px
        grid = cd.disc_range(signed, np.full((31, 31), float(level)))
        right_side = 32 * np.arange(31) + 64
        clean = grid[15] == 0
        assert clean[right_side < 512 - distance - 4].all()
        assert not clean[(right_side > 512 - distance) & (right_side <= 512)].any()
        assert (grid[:, 15] == level + 5).all()  # the sign counts: in front is not behind


def test_disc_range_at_full_size_is_the_same():
    signed = np.kron(np.random.default_rng(0).uniform(-33, 33, (16, 16)), np.ones((16, 16)))
    D_mean = np.random.default_rng(1).uniform(0, 40, (31, 31))
    full = cd.disc_range(np.kron(signed, np.ones((4, 4))), D_mean)
    assert (full <= cd.disc_range(signed, D_mean)).all()  # at 256 px it rounds outwards


def test_unreadable_patches_get_the_nearest_reading():
    r = np.array([[10.0, 99.0, 99.0, 30.0]])
    ok = np.array([[True, False, False, True]])
    assert cd.fill_unreadable(r, ok).tolist() == [[10, 10, 30, 30]]
    with pytest.raises(ValueError):
        cd.fill_unreadable(r, ok & False)


def test_patch_mask_marks_the_middle_of_each_patch():
    valid = np.zeros((31, 31), bool)
    valid[0, 0] = valid[30, 2] = True
    mask = cd.patch_mask(valid)
    assert mask.sum() == 2 * 64
    # Patch (30, 2) covers pixels 64-128 across and 960-1024 down: centre (96, 992), 24 and 248 here.
    assert mask[4:12, 4:12].all() and mask[244:252, 20:28].all()
    # Neighbours touch without overlapping, so a valid area has no holes.
    everywhere = cd.patch_mask(np.ones((31, 31), bool))
    assert everywhere[4:252, 4:252].all() and everywhere.sum() == 248**2


def write_run(folder, name, split, r, conf):
    meta = {"split": split, "image_px": 1024, "patch": 64, "stride": 32, "r_limit": 140.0}
    grid = np.ones((31, 31), np.float32)
    np.savez(folder / f"{name}.npz", aif_256=np.full((3, 256, 256), 0.5, np.float32),
             D_256=np.full((256, 256), 12, np.float32),
             D_signed_256=np.full((256, 256), -12, np.float32), r_grid=r * grid, conf_grid=conf * grid,
             tex_grid=grid, D_mean_grid=12 * grid, D_std_grid=0 * grid)
    (folder / f"{name}.json").write_text(json.dumps(meta))


def test_dataset(tmp_path):
    write_run(tmp_path, "train_0000_0", "train", 20, 0.9)
    write_run(tmp_path, "train_0000_1", "train", 20, 0.1)  # nothing readable
    write_run(tmp_path, "train_0003_0", "val", 30, 0.9)
    write_run(tmp_path, "train_0004_0", "train", 20, 0.9)
    (tmp_path / "train_0004_0.json").unlink()  # stopped before it finished
    train, val = cd.CorrectionDataset(tmp_path, "train"), cd.CorrectionDataset(tmp_path, "val")
    assert train.names == ["train_0000_0"] and train.skipped == ["train_0000_1"]
    assert val.names == ["train_0003_0"] and len(val) == 1 and val.n_valid == 31 * 31
    with pytest.raises(ValueError):
        cd.CorrectionDataset(tmp_path, "test")

    torch = pytest.importorskip("torch")
    batch = next(iter(torch.utils.data.DataLoader(val, batch_size=1)))
    assert [tuple(t.shape) for t in batch] == [(1, 1, 256, 256), (1, 3, 256, 256),
                                               (1, 1, 256, 256), (1, 1, 256, 256)]
    r, aif, D, mask = batch
    assert r.dtype == aif.dtype == D.dtype == torch.float32 and mask.dtype == torch.bool
    assert bool((r == 30).all()) and int(mask.sum()) == 64 * 31 * 31
    assert val.r_max == 30
