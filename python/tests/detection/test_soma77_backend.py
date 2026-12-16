# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from posetrak.detection import backends_soma77 as soma


def test_flip_pairs_connect_left_and_right_joints():
    names = soma.SOMA77_NAMES
    for left, right in soma.FLIP_PAIRS:
        assert names[left].replace("Left", "Right") == names[right]
    assert len(soma.SOMA77_NAMES) == len(soma.SOMA77_PARENTS) == 77


def test_flipping_heatmaps_twice_restores_them():
    heatmaps = np.random.default_rng(0).random((77, 8, 6)).astype(np.float32)
    assert np.array_equal(soma.flip_heatmaps(soma.flip_heatmaps(heatmaps)), heatmaps)


def test_decode_maps_heatmap_cells_to_frame_pixels():
    """A peak at the cell just right of and below the middle of the heatmap is the centre of the box plus half a
    cell; the first cell is the corner of the window the model sees plus half a cell."""
    h, w = soma.HEATMAP_H, soma.HEATMAP_W
    heatmaps = np.zeros((2, h, w), np.float32)
    heatmaps[0, h // 2, w // 2] = 1.0
    heatmaps[1, 0, 0] = 0.5
    kp = soma.decode(heatmaps, cx=1000.0, cy=500.0, s=640.0)
    step = 640.0 / 255                                    # frame pixels per crop pixel
    # crop pixel indices of the cell centres: columns 32 + 4i + 1.5, rows 4i + 1.5; the box centre is 127.5
    assert np.allclose(kp[0, :2], [1000 + (32 + 4 * 24 + 1.5 - 127.5) * step, 500 + (4 * 32 + 1.5 - 127.5) * step], atol=1e-3)
    assert np.allclose(kp[1, :2], [1000 + (32 + 1.5 - 127.5) * step, 500 + (1.5 - 127.5) * step], atol=1e-3)
    assert kp[0, 2] == 1.0 and kp[1, 2] == 0.5


def test_preprocess_gives_the_model_input_shape():
    frame = np.zeros((600, 800, 3), np.uint8)
    cx, cy, s = soma.crop_square(np.array([400, 300, 100, 300], np.float32))
    assert (cx, cy, s) == (400.0, 300.0, 300 * soma.BOX_ENLARGE)
    assert soma.preprocess(frame, cx, cy, s).shape == (3, soma.INPUT_H, soma.INPUT_W)


def test_soma77_pose_model_is_registered_for_the_viewer():
    from app.pose.kp_models import get_pose_model

    model = get_pose_model("soma77-dinov3-vitpose")
    assert model.model_id == "soma-77" and model.names[:77] == soma.SOMA77_NAMES
    assert model.limb_chain_indices("Left leg") == [67, 68, 69, 70, 71]


def test_parabolic_refinement_recovers_a_position_inside_the_cell():
    h, w = soma.HEATMAP_H, soma.HEATMAP_W
    yy, xx = np.mgrid[0:h, 0:w]
    truth_x, truth_y = 20.45, 31.55
    heatmaps = np.exp(-((xx - truth_x) ** 2 + (yy - truth_y) ** 2) / (2 * 1.5**2))[None].astype(np.float32)
    expected = np.array(soma.cells_to_frame(truth_x, truth_y, 1000.0, 500.0, 640.0))
    cell = np.array([4 * 640 / 255, 4 * 640 / 255])
    refined = soma.decode(heatmaps, 1000.0, 500.0, 640.0)[0, :2]
    stepped = soma.decode(heatmaps, 1000.0, 500.0, 640.0, refine="sign")[0, :2]
    assert np.all(np.abs(refined - expected) < 0.05 * cell)
    assert np.all(np.abs(stepped - expected) < 0.55 * cell) and np.any(np.abs(stepped - expected) > 0.1 * cell)


def test_mask_gating_removes_peaks_outside_the_person():
    inside = np.zeros((100, 100), np.uint8)
    inside[:, :50] = 1                                    # the person is the left half of a 100 x 100 frame
    cells = soma.mask_cells(inside, 100, 100, cx=50.0, cy=50.0, s=100.0)
    assert cells.shape == (soma.HEATMAP_H, soma.HEATMAP_W)
    heatmaps = np.zeros((1, soma.HEATMAP_H, soma.HEATMAP_W), np.float32)
    heatmaps[0, 30, 40] = 1.0                              # a strong peak on the right half, off the mask
    heatmaps[0, 30, 20] = 0.4                              # a weaker one on the person
    kp = soma.decode(soma.gate_heatmaps(heatmaps, cells), 50.0, 50.0, 100.0)
    assert kp[0, 0] < 50.0 and abs(kp[0, 2] - 0.4) < 1e-6


def test_a_dot_in_the_frame_decodes_back_to_its_own_position():
    """A blob placed in the frame, cut into the model input by ``preprocess`` and read as a heatmap peak, decodes to
    the blob's position: the crop maps the box side to 255 pixel steps, and the decoder must use the same step."""
    cx, cy, s = 700.0, 400.0, 510.0                       # two frame pixels per crop pixel
    yy, xx = np.mgrid[0:800, 0:1400]
    for fx, fy in [(700.0, 400.0), (560.3, 250.7), (820.9, 590.2)]:
        frame = np.exp(-((xx - fx) ** 2 + (yy - fy) ** 2) / (2 * 8.0**2))
        frame = np.repeat((frame * 255).astype(np.uint8)[..., None], 3, axis=2)
        model_input = soma.preprocess(frame, cx, cy, s)[0]
        weight = model_input - model_input.min()
        iy, ix = np.mgrid[0:soma.INPUT_H, 0:soma.INPUT_W]
        u, v = (weight * ix).sum() / weight.sum(), (weight * iy).sum() / weight.sum()   # input pixel indices
        # cell index at the cell's left edge whose centre is the input position (u, v): centre = 4 * i + 1.5
        px, py = (u - 1.5) / 4, (v - 1.5) / 4
        x, y = soma.cells_to_frame(px, py, cx, cy, s)
        assert abs(x - fx) < 0.5 and abs(y - fy) < 0.5, (fx, fy, x, y)
