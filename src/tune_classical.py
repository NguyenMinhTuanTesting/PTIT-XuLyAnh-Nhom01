"""Chọn tham số pipeline cổ điển trên tập val và huấn luyện SVM trên tập train.

Chạy:  python -m src.tune_classical
Kết quả: results/tuning_*.csv, models/classical.joblib
"""
import itertools
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from functools import partial

import cv2
import joblib
import numpy as np
import pandas as pd

from .blob_model import BlobCounter, blob_targets
from .classical import (Params, blob_features, make_mask, place_points, preprocess,
                        split_components, split_watershed)
from .config import MODELS, RESULTS
from .data import centers, load_image, load_index, subsample
from .metrics import count_metrics, match_points, prf

cv2.setNumThreads(1)
TOP = 3          # số phân đoạn tốt nhất đi tiếp sang bước watershed và SVM


def score(rows):
    """rows: danh sách (true, pred, tp, fp, fn) theo ảnh."""
    a = np.array(rows, float)
    return {**prf(*a[:, 2:].sum(0)), **count_metrics(a[:, 0], a[:, 1])}


def _row(rec, pts):
    return (rec["count"], len(pts), *match_points(centers(rec), pts))


class Masks:
    """Lưu tiền xử lý và mặt nạ dùng chung giữa các cấu hình của cùng một ảnh."""

    def __init__(self, img):
        self.img, self.pre, self.mask = img, {}, {}

    def __call__(self, p):
        k1 = (p.correct_background, p.clahe_clip)
        if k1 not in self.pre:
            self.pre[k1] = preprocess(self.img, p)
        k2 = (*k1, p.method, p.block, p.C, p.open_k)
        if k2 not in self.mask:
            self.mask[k2] = make_mask(self.img, p, self.pre[k1])[0]
        return self.mask[k2]


def run_components(configs, rec):
    masks = Masks(load_image(rec))
    return [_row(rec, split_components(masks(p))[1]) for p in configs]


def run_watershed(configs, rec):
    masks = Masks(load_image(rec))
    return [_row(rec, split_watershed(masks(p), p)[1]) for p in configs]


def run_features(p, rec):
    img = load_image(rec)
    mask, st = make_mask(img, p)
    lab, _, X = blob_features(img, st["1. Tiền xử lý"], mask, p)
    return lab.astype(np.int16), X, blob_targets(lab, centers(rec))


def fit_svm(val, task):
    """Huấn luyện một cặp siêu tham số và chấm trên val (chạy song song)."""
    X, y, feats, cn, cc = task
    clf = BlobCounter(cn, cc).fit(X, y)
    return clf, score([_row(r, place_points(lab, clf.predict(Xv)))
                       for r, (lab, Xv, _) in zip(val, feats)])


def grid(ex, fn, configs, records):
    per_image = list(ex.map(partial(fn, configs), records))
    return pd.DataFrame([{**asdict(p), **score([im[i] for im in per_image])}
                         for i, p in enumerate(configs)])


def main():
    val = subsample(load_index("val"), 10)
    train = subsample(load_index("train"), 15)
    base = Params()
    seg = [replace(base, correct_background=b, clahe_clip=c, open_k=o, method="otsu")
           for b, c, o in itertools.product((True, False), (0, 2.0), (3, 5))]
    seg += [replace(base, correct_background=b, clahe_clip=c, open_k=o, block=k, C=C)
            for b, c, o, k, C in itertools.product(
                (True, False), (0, 2.0), (3, 5), (21, 31, 41, 61), (10, 20, 30, 40, 50, 60))]
    with ProcessPoolExecutor(6) as ex:
        t1 = grid(ex, run_components, seg, val)
        t1.to_csv(RESULTS / "tuning_segmentation.csv", index=False)
        # Mỗi cách tách cá có thể hợp với một phân đoạn khác nhau, nên giữ lại TOP
        # phân đoạn tốt nhất của mỗi phương pháp cho bước sau thay vì chỉ một.
        top = {m: [seg[i] for i in t1[t1.method == m].F1.nlargest(TOP).index]
               for m in ("otsu", "adaptive")}
        ws = [replace(p, peak_dist=d, peak_abs=a) for ps in top.values() for p in ps
              for d, a in itertools.product((9, 15, 21, 27), (1.0, 2.0, 3.0, 4.0))]
        t2 = grid(ex, run_watershed, ws, val)
        t2.to_csv(RESULTS / "tuning_watershed.csv", index=False)

        rows, svm = [], {}
        for m, ps in top.items():
            for p in ps:
                tr = list(ex.map(partial(run_features, p), train, chunksize=4))
                va = list(ex.map(partial(run_features, p), val, chunksize=4))
                X = np.vstack([t[1] for t in tr])
                y = np.concatenate([t[2] for t in tr])
                pairs = list(itertools.product((1, 10, 100), (1, 10, 100)))
                fits = ex.map(partial(fit_svm, val), [(X, y, va, *c) for c in pairs])
                for (cn, cc), (clf, s) in zip(pairs, fits):
                    rows.append({**asdict(p), "C_noise": cn, "C_count": cc, **s})
                    if m not in svm or s["MAE"] < svm[m][0]:
                        svm[m] = (s["MAE"], p, clf)
    t3 = pd.DataFrame(rows)
    t3.to_csv(RESULTS / "tuning_svm.csv", index=False)
    best = {}
    for m in top:
        best[m] = {"components": (top[m][0], None),
                   "watershed": (ws[t2[t2.method == m].MAE.idxmin()], None),
                   "svm": svm[m][1:]}
    joblib.dump({f"{m}+{s}": {"params": asdict(p), "svm": clf}
                 for m, d in best.items() for s, (p, clf) in d.items()},
                MODELS / "classical.joblib")
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    cols = ["method", "correct_background", "clahe_clip", "block", "C", "open_k"]
    out = ["F1", "Precision", "Recall", "MAE", "Bias"]
    for name, t, extra, key in (("Vùng liên thông", t1, [], "F1"),
                                ("Watershed", t2, ["peak_dist", "peak_abs"], "MAE"),
                                ("SVM", t3, ["C_noise", "C_count"], "MAE")):
        t = t.sort_values(key, ascending=key == "MAE").groupby("method").head(3)
        print(f"\n{name}\n", t[cols + extra + out].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
