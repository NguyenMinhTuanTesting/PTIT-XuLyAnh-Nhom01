"""Chỉ số đếm, phát hiện và phân đoạn."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from .config import MATCH_RADIUS


def count_metrics(true, pred):
    t, p = np.asarray(true, float), np.asarray(pred, float)
    e = p - t
    return {"MAE": np.abs(e).mean(), "RMSE": np.sqrt((e ** 2).mean()),
            "MAPE_%": (np.abs(e) / t).mean() * 100, "Bias": e.mean()}


def match_points(true, pred, radius=MATCH_RADIUS):
    """Ghép 1-1 tối ưu (Hungarian) điểm dự đoán với tâm nhãn; trả về (TP, FP, FN)."""
    if len(true) == 0 or len(pred) == 0:
        return 0, len(pred), len(true)
    d = cdist(true, pred)
    i, j = linear_sum_assignment(np.where(d <= radius, d, 1e6))
    tp = int((d[i, j] <= radius).sum())
    return tp, len(pred) - tp, len(true) - tp


def prf(tp, fp, fn):
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"Precision": p, "Recall": r, "F1": 2 * p * r / max(p + r, 1e-9)}


def iou_dice(true, pred):
    t, p = true > 0, pred > 0
    inter = (t & p).sum()
    return inter / max((t | p).sum(), 1), 2 * inter / max(t.sum() + p.sum(), 1)
