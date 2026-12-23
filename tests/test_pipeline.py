"""Kiểm thử nhanh bằng ảnh giả lập, không cần dữ liệu.  Chạy:  python -m pytest -q"""
import cv2
import numpy as np
import torch

from src.build_index import scene_of, split_of
from src.classical import Params, count_fish, make_mask
from src.cnn import STRIDE, DensityNet, density_map, density_points
from src.config import TEST_SCENES, VAL_SCENES
from src.metrics import count_metrics, iou_dice, match_points

CENTERS = [(100, 150), (300, 200), (200, 500), (420, 700), (120, 800)]


def synthetic(centers=CENTERS):
    img = np.full((960, 540, 3), 190, np.uint8)
    truth = np.zeros((960, 540), np.uint8)
    for i, c in enumerate(centers):
        for dst, col in ((img, (50, 55, 60)), (truth, 255)):
            cv2.ellipse(dst, c, (38, 8), 35 * i, 0, 360, col, -1)
    return img, truth


def test_counts_separate_fish_with_both_thresholds():
    img, truth = synthetic()
    for method in ("otsu", "adaptive"):
        p = Params(method=method, clahe_clip=0)
        assert count_fish(img, p).count == 5
        assert iou_dice(truth, make_mask(img, p)[0])[1] > 0.85


def test_uneven_light_does_not_change_count():
    img, _ = synthetic()
    ramp = np.linspace(0.6, 1.2, 540)[None, :, None]
    dim = np.clip(img * ramp, 0, 255).astype(np.uint8)
    assert count_fish(dim, Params(method="otsu", clahe_clip=0)).count == 5


def test_empty_image_gives_zero():
    img = np.full((960, 540, 3), 180, np.uint8)
    for s in ("components", "watershed"):
        assert count_fish(img, Params(clahe_clip=0), s).count == 0


def test_watershed_separates_touching_discs():
    img = np.full((960, 540, 3), 190, np.uint8)
    for x in (200, 232):
        cv2.circle(img, (x, 400), 18, (50, 50, 50), -1)
    p = Params(method="otsu", clahe_clip=0)
    assert count_fish(img, p, "components").count == 1
    assert count_fish(img, p, "watershed").count == 2


def test_density_sums_to_count_even_at_border():
    pts = np.array([[0, 0], [539, 959], [270, 480]])
    d = density_map(pts, 960, 540)
    assert abs(d.sum() - 3) < 1e-4


def test_density_peaks_recover_positions():
    pts = np.array(CENTERS, float)
    assert match_points(pts, density_points(density_map(pts, 960, 540)), 6) == (5, 0, 0)


def test_network_output_size():
    out = DensityNet().eval()(torch.zeros(1, 3, 960, 540))
    assert out.shape[-2:] == (960 // STRIDE, 540 // STRIDE)


def test_matching_is_one_to_one():
    assert match_points(np.array([[0, 0]]), np.array([[1, 0], [2, 0]]), 5) == (1, 1, 0)
    assert match_points(np.array([[0, 0]]), np.empty((0, 2)), 5) == (0, 0, 1)


def test_count_metrics():
    m = count_metrics([10, 20], [12, 18])
    assert (m["MAE"], m["RMSE"], m["Bias"]) == (2, 2, 0)


def test_scene_split_has_no_overlap():
    assert not set(TEST_SCENES) & set(VAL_SCENES)
    assert scene_of("20_white_high_1dead_10.jpg") == "20_white_high_1dead"
    assert split_of("20_white_high_1dead") == "test"
