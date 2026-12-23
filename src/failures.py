"""Vẽ các ca đếm sai nặng nhất và thống kê nguyên nhân.

Chạy sau src.evaluate:  python -m src.failures
Kết quả: results/fig_failures_*.png, results/failure_stats.csv
"""
import cv2
import joblib
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from .classical import Params, count_fish
from .cnn import density_points, load_model, predict_density
from .config import MATCH_RADIUS, MODELS, RESULTS
from .data import centers, load_image, load_index


def matched(true, pred):
    """Mặt nạ các điểm nhãn / dự đoán đã được ghép 1-1."""
    from scipy.optimize import linear_sum_assignment
    t, p = np.zeros(len(true), bool), np.zeros(len(pred), bool)
    if len(true) and len(pred):
        d = cdist(true, pred)
        i, j = linear_sum_assignment(np.where(d <= MATCH_RADIUS, d, 1e6))
        ok = d[i, j] <= MATCH_RADIUS
        t[i[ok]], p[j[ok]] = True, True
    return t, p


def draw(img, true, pred, title):
    """Xanh lá = đúng, đỏ = bỏ sót, xanh dương = đếm thừa."""
    out = img.copy()
    mt, mp = matched(true, pred)
    for (x, y), ok in zip(true, mt):
        cv2.circle(out, (int(x), int(y)), 9, (60, 170, 40) if ok else (30, 30, 230), 2, cv2.LINE_AA)
    for (x, y), ok in zip(pred, mp):
        if not ok:
            cv2.drawMarker(out, (int(x), int(y)), (230, 110, 0), cv2.MARKER_TILTED_CROSS, 16, 3)
    cv2.rectangle(out, (0, 0), (out.shape[1], 34), (255, 255, 255), -1)
    cv2.putText(out, title, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 1, cv2.LINE_AA)
    return out


def overlap_ratio(rec):
    """Với mỗi cá: tỉ lệ diện tích hộp bị hộp của cá khác che nhiều nhất."""
    b = np.array(rec["boxes"], float)
    a0, a1 = b[:, None, :2], b[:, None, :2] + b[:, None, 2:]
    c0, c1 = b[None, :, :2], b[None, :, :2] + b[None, :, 2:]
    inter = np.clip(np.minimum(a1, c1) - np.maximum(a0, c0), 0, None).prod(2)
    np.fill_diagonal(inter, 0)
    return inter.max(1) / np.maximum(b[:, 2] * b[:, 3], 1)


def main():
    df = pd.read_csv(RESULTS / "per_image.csv")
    recs = {r["path"]: r for r in load_index()}
    m = joblib.load(MODELS / "classical.joblib")["otsu+svm"]
    net = load_model(MODELS / "density_scene.pt")

    def svm(img):
        return count_fish(img, Params(**m["params"]), "svm", m["svm"]).points

    def cnn(img):
        return density_points(predict_density(net, img))

    stats = []
    for tag, name, fn in (("svm", "Otsu + SVM", svm), ("cnn", "CNN mật độ", cnn)):
        g = df[df.method == name].assign(err=lambda d: (d.pred - d.true).abs())
        for group, part in (("ffd", g[g.dataset == "FFD"]), ("whitetray", g[g.dataset != "FFD"])):
            worst = part.sort_values("err", ascending=False).groupby("scene").head(1).head(4)
            tiles = []
            for r in worst.itertuples():
                img = load_image(recs[r.path])
                tiles.append(draw(img, centers(recs[r.path]), fn(img),
                                  f"{r.scene}: that {r.true}, dem {r.pred:.0f}"))
            cv2.imencode(".png", np.hstack(tiles))[1].tofile(RESULTS / f"fig_failures_{tag}_{group}.png")
        # Cá bị bỏ sót có phải do chồng lấn không?
        bins = {"không chồng (<10%)": [], "chồng vừa (10-50%)": [], "chồng nhiều (>50%)": []}
        for rec in [r for r in recs.values() if r["split"] == "test"][::3]:
            ok, _ = matched(centers(rec), fn(load_image(rec)))
            ov = overlap_ratio(rec)
            for k, sel in zip(bins, (ov < .1, (ov >= .1) & (ov <= .5), ov > .5)):
                bins[k] += ok[sel].tolist()
        stats += [{"method": name, "Mức chồng lấn": k, "số cá": len(v),
                   "Recall": round(float(np.mean(v)), 3)} for k, v in bins.items() if v]
    s = pd.DataFrame(stats)
    s.to_csv(RESULTS / "failure_stats.csv", index=False)
    print(s.to_string(index=False))


if __name__ == "__main__":
    main()
