"""Pipeline xử lý ảnh cổ điển, 5 công đoạn:

1. Tiền xử lý   : khử nhiễu trung vị -> chia nền (cân bằng sáng) -> CLAHE
2. Phân đoạn    : ngưỡng Otsu toàn cục HOẶC ngưỡng thích nghi
3. Hình thái    : opening, closing, bỏ vùng nhỏ
4. Tách cá dính : vùng liên thông HOẶC watershed trên biến đổi khoảng cách
5. Đặc trưng    : mô tả hình dạng từng vùng -> SVM đoán số cá (0 = nhiễu, 1, 2, ...)
"""
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.measure import regionprops
from skimage.segmentation import watershed


@dataclass
class Params:
    median: int = 5            # cạnh bộ lọc trung vị
    background: int = 61       # cạnh phép closing ước lượng nền, phải lớn hơn bề rộng cá
    correct_background: bool = True
    clahe_clip: float = 2.0    # 0 = tắt CLAHE
    method: str = "adaptive"   # "otsu" hoặc "adaptive"
    block: int = 61            # cạnh cửa sổ ngưỡng thích nghi
    C: float = 15.0            # độ lệch so với trung bình cục bộ
    open_k: int = 3
    close_k: int = 3
    min_area: int = 120        # px, bỏ vùng nhỏ hơn
    peak_dist: int = 9         # khoảng cách tối thiểu giữa hai mầm watershed
    peak_abs: float = 2.0      # độ dày tối thiểu của mầm


@dataclass
class Result:
    count: int
    points: np.ndarray         # (N, 2) toạ độ x, y
    labels: np.ndarray         # ảnh nhãn vùng
    stages: dict = field(default_factory=dict)


def _ellipse(k):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def preprocess(bgr, p):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.medianBlur(gray, p.median)
    if p.correct_background:
        # Closing bằng phần tử lớn hơn thân cá sẽ xoá cá (tối), chỉ còn nền sáng.
        # Nền biến thiên chậm nên tính trên ảnh thu nhỏ 1/4 cho nhanh.
        h, w = gray.shape
        small = cv2.resize(gray, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
        bg = cv2.morphologyEx(small, cv2.MORPH_CLOSE, _ellipse(p.background // 4 | 1))
        bg = cv2.GaussianBlur(bg, (0, 0), p.background / 24)
        bg = cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR)
        gray = np.clip(gray.astype(np.float32) / np.maximum(bg, 1) * 255, 0, 255).astype(np.uint8)
    if p.clahe_clip > 0:
        gray = cv2.createCLAHE(p.clahe_clip, (8, 8)).apply(gray)
    return gray


def segment(gray, p):
    """Mặt nạ cá = 255 (cá tối hơn nền)."""
    if p.method == "otsu":
        return cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    if p.method == "adaptive":
        return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY_INV, p.block, p.C)
    raise ValueError(p.method)


def clean(mask, p):
    if p.open_k > 1:
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _ellipse(p.open_k))
    if p.close_k > 1:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _ellipse(p.close_k))
    _, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= p.min_area
    keep[0] = False
    return np.where(keep[lab], 255, 0).astype(np.uint8)


def make_mask(bgr, p, pre=None):
    pre = preprocess(bgr, p) if pre is None else pre
    seg = segment(pre, p)
    return clean(seg, p), {"1. Tiền xử lý": pre, "2. Phân đoạn": seg}


def split_components(mask):
    _, lab, _, cen = cv2.connectedComponentsWithStats(mask, connectivity=8)
    return lab, cen[1:]


def split_watershed(mask, p):
    dist = cv2.GaussianBlur(cv2.distanceTransform(mask, cv2.DIST_L2, 5), (0, 0), 1)
    comp, _ = ndi.label(mask, np.ones((3, 3)))
    peaks = peak_local_max(dist, min_distance=p.peak_dist, threshold_abs=p.peak_abs,
                           labels=comp, exclude_border=False)
    markers = np.zeros(mask.shape, np.int32)
    markers[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)
    lab = watershed(-dist, markers, mask=mask > 0)
    pts = np.array([r.centroid[::-1] for r in regionprops(lab)]).reshape(-1, 2)
    return lab, pts


FEATURES = ("area", "perimeter", "major", "minor", "eccentricity", "solidity", "extent",
            "max_thickness", "mean_thickness", "skeleton_len", "n_peaks",
            "contrast", "darkness_std", "saturation")


def blob_features(bgr, pre, mask, p):
    """Đặc trưng hình dạng và độ tương phản của từng vùng liên thông."""
    lab, cen = split_components(mask)
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    peaks = peak_local_max(dist, min_distance=p.peak_dist, threshold_abs=p.peak_abs,
                           labels=lab, exclude_border=False)
    n_peaks = np.bincount(lab[tuple(peaks.T)], minlength=lab.max() + 1)
    # Đường xương xấp xỉ: các điểm cực đại cục bộ 3x3 của biến đổi khoảng cách.
    ridge = (dist >= cv2.dilate(dist, np.ones((3, 3)))) & (mask > 0)
    sat = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[..., 1]
    rows = []
    for r in regionprops(lab):
        sl, m = r.slice, r.image
        d, g = dist[sl][m], pre[sl][m]
        rows.append([r.area, r.perimeter, r.axis_major_length, r.axis_minor_length,
                     r.eccentricity, r.solidity, r.extent, d.max(), d.mean(),
                     ridge[sl][m].sum(), n_peaks[r.label],
                     255 - g.mean(), g.std(), sat[sl][m].mean()])
    return lab, cen, np.array(rows, float).reshape(-1, len(FEATURES))


def place_points(lab, counts, seed=0):
    """Đặt k điểm trong vùng được đoán có k con bằng k-means trên toạ độ điểm ảnh."""
    pts = []
    for r in regionprops(lab):
        k = int(counts[r.label - 1])
        if k <= 0:
            continue
        xy = r.coords[:, ::-1].astype(np.float32)
        if k == 1 or len(xy) <= k:
            pts.append(xy.mean(0, keepdims=True))
        else:
            cv2.setRNGSeed(seed)
            crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
            pts.append(cv2.kmeans(xy, k, None, crit, 2, cv2.KMEANS_PP_CENTERS)[2])
    return np.vstack(pts) if pts else np.empty((0, 2))


def count_fish(bgr, p, splitter="components", model=None):
    """splitter: "components" | "watershed" | "svm" (cần model đã huấn luyện)."""
    mask, stages = make_mask(bgr, p)
    stages["3. Hình thái"] = mask
    if splitter == "components":
        lab, pts = split_components(mask)
    elif splitter == "watershed":
        lab, pts = split_watershed(mask, p)
    elif splitter == "svm":
        lab, _, X = blob_features(bgr, stages["1. Tiền xử lý"], mask, p)
        pts = place_points(lab, model.predict(X) if len(X) else [])
    else:
        raise ValueError(splitter)
    return Result(len(pts), pts, lab, stages)
