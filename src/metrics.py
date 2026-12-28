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


def tracking_metrics(true, pred, radius=MATCH_RADIUS):
    """true, pred: danh sách theo khung của [(mã, x, y)]. Trả về MOTA, IDF1, số lần nhầm mã.

    Theo chuẩn CLEAR MOT: giữ cặp đã ghép ở khung trước nếu còn trong bán kính, phần còn lại
    ghép Hungarian. IDF1 ghép 1-1 toàn cục giữa mã thật và mã dự đoán.
    """
    last, fp, fn, switches, total, npred, pairs = {}, 0, 0, 0, 0, 0, {}
    for t, p in zip(true, pred):
        total, npred = total + len(t), npred + len(p)
        tid, pid = [r[0] for r in t], [r[0] for r in p]
        if not t or not p:
            fn, fp = fn + len(t), fp + len(p)
            continue
        d = cdist([r[1:3] for r in t], [r[1:3] for r in p])
        for i, j in zip(*np.nonzero(d <= radius)):
            pairs[tid[i], pid[j]] = pairs.get((tid[i], pid[j]), 0) + 1
        cost = np.where(d <= radius, d, 1e6)
        for i, k in enumerate(tid):
            if last.get(k) in pid and d[i, pid.index(last[k])] <= radius:
                cost[i, pid.index(last[k])] -= 1e4
        hit = [(i, j) for i, j in zip(*linear_sum_assignment(cost)) if d[i, j] <= radius]
        switches += sum(tid[i] in last and last[tid[i]] != pid[j] for i, j in hit)
        last.update({tid[i]: pid[j] for i, j in hit})
        fn, fp = fn + len(t) - len(hit), fp + len(p) - len(hit)
    rows, cols = sorted({a for a, _ in pairs}), sorted({b for _, b in pairs})
    m = np.array([[pairs.get((a, b), 0) for b in cols] for a in rows]).reshape(len(rows), len(cols))
    idtp = m[linear_sum_assignment(-m)].sum() if m.size else 0
    return {"MOTA": 1 - (fn + fp + switches) / max(total, 1), "IDF1": 2 * idtp / max(total + npred, 1),
            "Nhầm mã": int(switches)}
