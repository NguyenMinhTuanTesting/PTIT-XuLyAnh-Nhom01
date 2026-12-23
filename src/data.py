"""Đọc chỉ mục và ảnh đã chuẩn hoá."""
import json

import cv2
import numpy as np

from .config import INDEX, PROCESSED


def load_index(split=None, key="split"):
    records = json.loads(INDEX.read_text("utf-8"))
    return [r for r in records if split is None or r[key] == split]


def read_image(path):
    """Đọc ảnh BGR; dùng imdecode để hỗ trợ đường dẫn có dấu trên Windows."""
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Không đọc được ảnh: {path}")
    return img


def load_image(rec):
    return read_image(PROCESSED / rec["path"])


def centers(rec):
    b = np.array(rec["boxes"], float).reshape(-1, 4)
    return b[:, :2] + b[:, 2:] / 2


def subsample(records, per_scene):
    """Lấy đều per_scene ảnh mỗi cảnh (các ảnh cùng cảnh rất giống nhau)."""
    by = {}
    for r in records:
        by.setdefault(r["scene"], []).append(r)
    out = []
    for rs in by.values():
        idx = np.linspace(0, len(rs) - 1, min(per_scene, len(rs))).round().astype(int)
        out += [rs[i] for i in idx]
    return out
