"""Đếm và theo dõi cá trong video, 6 công đoạn:

1. Căn khung     : ORB + RANSAC đưa mọi khung về khung tham chiếu (bù rung máy quay)
2. Trừ nền       : nền trung vị | MOG2 | hiệu ba khung liên tiếp
3. Hình thái     : opening, closing, bỏ vùng nhỏ (dùng chung với ảnh tĩnh)
4. Tách cá dính  : watershed trên biến đổi khoảng cách (dùng chung với ảnh tĩnh)
5. Theo dõi      : bộ lọc Kalman vận tốc không đổi + ghép Hungarian
6. Đếm           : số quỹ đạo đã xác nhận trong từng khung, rồi lấy trung vị cả đoạn
"""
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from .classical import Params, clean, split_components, split_watershed

METHODS = {"median": "Nền trung vị", "mog2": "MOG2", "diff": "Hiệu ba khung"}


@dataclass
class VideoParams:
    method: str = "median"
    threshold: float = 30.0    # chênh mức xám tối thiểu; với MOG2 là varThreshold
    bg_frames: int = 41        # số khung lấy mẫu để dựng nền trung vị
    splitter: str = "watershed"
    open_k: int = 3
    close_k: int = 3
    min_area: int = 120
    peak_dist: int = 9
    peak_abs: float = 2.0
    gate: float = 45.0         # px, khoảng cách ghép tối đa giữa dự đoán và phát hiện
    min_hits: int = 3          # số lần thấy để xác nhận một quỹ đạo
    max_age: int = 5           # số khung được phép mất dấu

    def shape(self):
        return Params(open_k=self.open_k, close_k=self.close_k, min_area=self.min_area,
                      peak_dist=self.peak_dist, peak_abs=self.peak_abs)


def to_gray(bgr):
    return cv2.medianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), 5)


class Stabilizer:
    """Ước lượng phép xoay, dời, co giãn đưa khung hiện tại về khung tham chiếu."""

    def __init__(self, reference):
        self.orb = cv2.ORB_create(1500)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self.kp, self.des = self.orb.detectAndCompute(reference, None)
        self.last = np.float32([[1, 0, 0], [0, 1, 0]])

    def estimate(self, gray):
        """Ma trận 2x3 khung -> tham chiếu; giữ ma trận trước đó nếu không đủ điểm khớp."""
        kp, des = self.orb.detectAndCompute(gray, None)
        if des is None or self.des is None:
            return self.last
        m = self.matcher.match(des, self.des)
        if len(m) >= 12:
            src = np.float32([kp[i.queryIdx].pt for i in m])
            dst = np.float32([self.kp[i.trainIdx].pt for i in m])
            cv2.setRNGSeed(0)
            M, ok = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
                                                ransacReprojThreshold=3)
            if M is not None and ok.sum() >= 12 and 0.8 < np.hypot(M[0, 0], M[1, 0]) < 1.25:
                self.last = M.astype(np.float32)
        return self.last


def stabilize(grays):
    """Căn cả đoạn về khung giữa; trả về (ảnh đã căn, ma trận từng khung)."""
    h, w = grays[0].shape
    stab = Stabilizer(grays[len(grays) // 2])
    mats = [stab.estimate(g) for g in grays]
    out = [cv2.warpAffine(g, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
           for g, M in zip(grays, mats)]
    return out, mats


def median_background(grays, n):
    idx = np.unique(np.linspace(0, len(grays) - 1, min(n, len(grays))).round().astype(int))
    return np.median(np.stack([grays[i] for i in idx]), axis=0).astype(np.uint8)


def foreground(grays, p, background=None):
    """Mặt nạ chuyển động thô (0/255) cho từng khung đã căn. Cá luôn tối hơn nền."""
    if p.method == "median":
        bg = median_background(grays, p.bg_frames) if background is None else background
        bg = bg.astype(np.float32)
        for g in grays:
            gain = np.median(bg) / max(np.median(g), 1)   # bù thay đổi độ sáng chung
            yield np.where(bg - g * gain > p.threshold, 255, 0).astype(np.uint8)
    elif p.method == "mog2":
        # Tắt dò bóng: cá là vật tối trên nền sáng nên dễ bị MOG2 coi nhầm là bóng đổ.
        sub = cv2.createBackgroundSubtractorMOG2(len(grays), p.threshold, detectShadows=False)
        for g in grays:            # lượt 1 học nền, lượt 2 giữ nguyên nền và phân đoạn
            sub.apply(g)
        for g in grays:
            yield sub.apply(g, learningRate=0)
    elif p.method == "diff":
        for i, g in enumerate(grays):
            a, b = grays[max(i - 1, 0)], grays[min(i + 1, len(grays) - 1)]
            # Chỉ giữ điểm tối hơn cả khung trước lẫn khung sau: vị trí cá ở khung hiện tại.
            d = np.minimum(cv2.subtract(a, g) if i else np.full_like(g, 255),
                           cv2.subtract(b, g) if i < len(grays) - 1 else np.full_like(g, 255))
            yield np.where(d > p.threshold, 255, 0).astype(np.uint8)
    else:
        raise ValueError(p.method)


def detect(mask, p):
    shape = p.shape()
    mask = clean(mask, shape)
    lab, pts = split_components(mask) if p.splitter == "components" else split_watershed(mask, shape)
    return mask, np.asarray(pts, float).reshape(-1, 2)


class Track:
    """Kalman với trạng thái (x, y, vx, vy); chỉ quan sát vị trí."""

    def __init__(self, xy, frame):
        self.x = np.array([*xy, 0, 0], float)
        self.P = np.diag([25.0, 25.0, 100.0, 100.0])
        self.id = None
        self.hits, self.missed = 1, 0
        self.history = [(frame, *xy)]

    def predict(self, dt):
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + np.diag([4.0, 4.0, 9.0, 9.0]) * dt

    def update(self, xy, frame):
        H = np.eye(2, 4)
        K = self.P @ H.T @ np.linalg.inv(H @ self.P @ H.T + np.eye(2) * 9.0)
        self.x = self.x + K @ (np.asarray(xy) - H @ self.x)
        self.P = (np.eye(4) - K @ H) @ self.P
        self.hits, self.missed = self.hits + 1, 0
        self.history.append((frame, *self.x[:2]))


class Tracker:
    def __init__(self, p):
        self.p, self.tracks, self.frame, self.next_id = p, [], None, 1

    def step(self, points, frame):
        """Cập nhật một khung; trả về [(mã cá, x, y, có thấy ở khung này không)]."""
        dt = 1 if self.frame is None else max(frame - self.frame, 1)
        first, self.frame = self.frame is None, frame
        for t in self.tracks:
            t.predict(dt)
        free = set(range(len(points)))
        if self.tracks and len(points):
            gate = self.p.gate * min(dt, 2)
            d = cdist([t.x[:2] for t in self.tracks], points)
            for i, j in zip(*linear_sum_assignment(np.where(d <= gate, d, 1e6))):
                if d[i, j] <= gate:
                    self.tracks[i].update(points[j], frame)
                    free.discard(j)
        for t in self.tracks:
            if t.history[-1][0] != frame:
                t.missed += dt
        self.tracks = [t for t in self.tracks
                       if t.missed <= (self.p.max_age if t.id else 0)]
        self.tracks += [Track(points[j], frame) for j in sorted(free)]
        for t in self.tracks:
            if t.id is None and (first or t.hits >= self.p.min_hits):
                t.id, self.next_id = self.next_id, self.next_id + 1
        return [(t.id, *t.x[:2], t.missed == 0) for t in self.tracks if t.id]


@dataclass
class VideoResult:
    detections: list                    # điểm phát hiện từng khung (toạ độ đã căn)
    tracks: list                        # đầu ra Tracker.step từng khung (toạ độ đã căn)
    matrices: list                      # ma trận căn khung
    stages: dict = field(default_factory=dict)

    @property
    def detected(self):
        return np.array([len(d) for d in self.detections])

    @property
    def tracked(self):
        return np.array([len(t) for t in self.tracks])

    @property
    def count(self):
        return int(round(float(np.median(self.tracked)))) if len(self.tracks) else 0


def track(detections, frames, p):
    tracker = Tracker(p)
    return [tracker.step(d, f) for d, f in zip(detections, frames)]


def analyse(images, p, frames=None, align=True):
    """images: danh sách ảnh BGR cùng cỡ. frames: số thứ tự khung (mặc định 0, 1, 2, ...)."""
    frames = list(range(len(images))) if frames is None else frames
    grays = [to_gray(i) for i in images]
    if align:
        grays, mats = stabilize(grays)
    else:
        mats = [np.float32([[1, 0, 0], [0, 1, 0]])] * len(grays)
    bg = median_background(grays, p.bg_frames)
    raw, masks, dets = [], [], []
    for m in foreground(grays, p, bg):
        clean_mask, pts = detect(m, p)
        raw.append(m)
        masks.append(clean_mask)
        dets.append(pts)
    return VideoResult(dets, track(dets, frames, p), mats,
                       {"grays": grays, "background": bg, "raw": raw, "masks": masks})


def transform(points, M, inverse=False):
    M = cv2.invertAffineTransform(M) if inverse else np.asarray(M)
    return np.asarray(points, float).reshape(-1, 2) @ M[:, :2].T + M[:, 2]


def read_video(path, size, limit=300):
    """Đọc tối đa `limit` khung đầu, đưa về cỡ (rộng, cao); trả về (ảnh, fps, có bị cắt bớt không)."""
    cap = cv2.VideoCapture(str(path))
    fps, out = cap.get(cv2.CAP_PROP_FPS), []
    while len(out) < limit:
        ok, img = cap.read()
        if not ok:
            break
        if img.shape[1] > img.shape[0]:
            img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
        out.append(cv2.resize(img, size, interpolation=cv2.INTER_AREA))
    more = cap.grab()
    cap.release()
    return out, fps if 1 <= fps <= 120 else 30.0, bool(more)


def write_video(path, images, fps, codec="VP80"):
    h, w = images[0].shape[:2]
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, (w, h))
    if not out.isOpened():
        raise RuntimeError(f"Không ghi được video bằng bộ mã {codec}")
    for i in images:
        out.write(i)
    out.release()


def colour_of(track_id):
    hue = np.uint8([[[track_id * 47 % 180, 200, 235]]])
    return tuple(int(c) for c in cv2.cvtColor(hue, cv2.COLOR_HSV2BGR)[0, 0])


def draw_tracks(images, result, trail=20):
    """Vẽ mã số và đường bơi lên khung gốc (đổi ngược toạ độ đã căn)."""
    paths, out = {}, []
    for i, (img, tracks, M) in enumerate(zip(images, result.tracks, result.matrices)):
        img = img.copy()
        for tid, x, y, seen in tracks:
            paths.setdefault(tid, []).append((i, x, y))
            recent = [q[1:] for q in paths[tid] if i - q[0] < trail]
            pts = np.round(transform(recent, M, inverse=True)).astype(np.int32)
            c = colour_of(tid)
            cv2.polylines(img, [pts], False, c, 2, cv2.LINE_AA)
            at = tuple(int(v) for v in pts[-1])
            cv2.circle(img, at, 5, c, -1 if seen else 1, cv2.LINE_AA)
            for col, width in ((255, 255, 255), 3), ((30, 30, 30), 1):
                cv2.putText(img, str(tid), (at[0] + 6, at[1] - 6), cv2.FONT_HERSHEY_SIMPLEX,
                            0.45, col, width, cv2.LINE_AA)
        out.append(img)
    return out
