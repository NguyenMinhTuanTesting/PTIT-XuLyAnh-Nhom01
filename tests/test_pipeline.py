"""Kiểm thử nhanh bằng ảnh giả lập, không cần dữ liệu.  Chạy:  python -m pytest -q"""
import cv2
import numpy as np
import torch

from src.build_index import scene_of, split_of
from src.classical import Params, count_fish, make_mask
from src.cnn import STRIDE, DensityNet, density_map, density_points
from src.config import TEST_SCENES, VAL_SCENES
from src.evaluate_video import row
from src.metrics import count_metrics, iou_dice, match_points, tracking_metrics
from src.video import VideoParams, analyse, stabilize, to_gray, transform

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


def moving_clip(n=30, shake=0):
    """Ba con cá bơi thẳng trên nền có hoa văn cố định; máy quay rung tối đa `shake` px."""
    rng = np.random.default_rng(0)
    bg = np.full((960, 540, 3), 190, np.uint8)
    for x, y in rng.integers((20, 20), (520, 940), (150, 2)):
        cv2.rectangle(bg, (int(x), int(y)), (int(x) + 7, int(y) + 5), (150, 150, 150), -1)
    start = np.array([(100, 100), (400, 300), (250, 600)])
    speed = np.array([(9, 6), (-8, 7), (7, -9)])
    images, truth = [], []
    for t in range(n):
        img = bg.copy()
        pts = start + speed * t
        for c, v in zip(pts, speed):
            angle = float(np.degrees(np.arctan2(v[1], v[0])))
            cv2.ellipse(img, tuple(int(i) for i in c), (32, 9), angle, 0, 360, (50, 55, 60), -1)
        d = rng.integers(-shake, shake + 1, 2) if shake else np.zeros(2)
        M = np.float32([[1, 0, d[0]], [0, 1, d[1]]])
        images.append(cv2.warpAffine(img, M, (540, 960), borderMode=cv2.BORDER_REPLICATE))
        truth.append(pts + d)
    return images, truth


def test_video_tracks_keep_one_id_per_fish():
    images, truth = moving_clip()
    r = analyse(images, VideoParams(peak_dist=21, peak_abs=4.0))
    assert r.count == 3
    gt = [[(i, *p) for i, p in enumerate(t)] for t in truth]
    m = tracking_metrics(gt, [[x[:3] for x in f] for f in r.tracks])
    assert m["Nhầm mã"] == 0 and m["IDF1"] > 0.95


def test_stabilizer_removes_camera_shake():
    images, _ = moving_clip(12, shake=12)
    aligned, _ = stabilize([to_gray(i) for i in images])
    # Sau khi căn, góc nền không có cá phải trùng nhau giữa các khung.
    corner = np.stack([a[700:900, 60:200] for a in aligned]).astype(float)
    raw = np.stack([to_gray(i)[700:900, 60:200] for i in images]).astype(float)
    assert corner.std(0).mean() < 0.5 * raw.std(0).mean()


def test_transform_round_trip():
    M = np.float32([[0.99, -0.05, 12], [0.05, 0.99, -7]])
    p = np.array([[10, 20], [300, 700]], float)
    assert np.allclose(transform(transform(p, M), M, inverse=True), p, atol=1e-3)


def test_tracking_metrics_count_identity_switch():
    gt = [[(1, 0, 0), (2, 100, 0)]] * 4
    swapped = [[(1, 0, 0), (2, 100, 0)]] * 2 + [[(2, 0, 0), (1, 100, 0)]] * 2
    assert tracking_metrics(gt, gt) == {"MOTA": 1.0, "IDF1": 1.0, "Nhầm mã": 0}
    m = tracking_metrics(gt, swapped)
    assert m["Nhầm mã"] == 2 and m["MOTA"] == 0.75 and m["IDF1"] == 0.5


def test_video_row_uses_given_count_not_number_of_points():
    truth, points = [np.array([[10, 10], [50, 50]])] * 2, [np.array([[10, 10]])] * 2
    assert row("x", truth, points)["MAE"] == 1
    r = row("x", truth, points, [4.5, 4.5])
    assert r["MAE"] == 2.5 and r["Recall"] == 0.5
