"""Đánh giá nhánh video trên đoạn WT50 (không dùng khi chọn tham số).

Chạy:  python -m src.evaluate_video
"""
import json
from concurrent.futures import ProcessPoolExecutor

import cv2
import joblib
import numpy as np
import pandas as pd

from .classical import Params, count_fish
from .cnn import density_points, load_model, predict_density
from .config import MODELS, RESULTS, ROOT, VIDEO, VIDEO_TEST
from .data import centers, read_image
from .metrics import count_metrics, match_points, prf, tracking_metrics
from .video import METHODS, VideoParams, analyse, track, transform

STILL = {"otsu+components": "Otsu + vùng liên thông", "otsu+svm": "Otsu + SVM"}


def params():
    return {k: VideoParams(**v) for k, v in json.loads((MODELS / "video.json").read_text()).items()}


def load(clip):
    recs = json.loads((VIDEO / "video.json").read_text("utf-8"))[clip]
    return recs, [read_image(VIDEO / r["path"]) for r in recs]


def row(name, truth, points, counts=None):
    """counts: số cá dự đoán nếu khác số vị trí (CNN đếm bằng tổng bản đồ mật độ)."""
    n, m = [len(t) for t in truth], [len(p) for p in points] if counts is None else counts
    s = np.sum([match_points(t, p) for t, p in zip(truth, points)], 0)
    steps = np.abs(np.diff(m)).mean()
    return {"Phương pháp": name, **count_metrics(n, m), **prf(*s), "Dao động": steps,
            "Trung vị đoạn": float(np.median(m))}


def id_rows(name, truth, r, frames, p):
    """Độ đo theo dõi trên 40 khung có gán mã; thêm trường hợp phát hiện hoàn hảo làm mốc."""
    ids = json.loads((ROOT / "annotations" / f"{VIDEO_TEST}_ids.json").read_text("utf-8"))["ids"]
    n = len(ids)
    gt = [[(k, *xy) for k, xy in zip(ids[str(f)], t) if k] for f, t in zip(frames[:n], truth)]
    def score(tracks):
        return tracking_metrics(gt, [[x[:3] for x in f] for f in tracks[:n]])
    rows = [{"Phương pháp": name, **score(r.tracks)}]
    if p.method == "median":
        perfect = [np.array([x[1:] for x in g]) for g in gt]
        rows.append({"Phương pháp": "Phát hiện hoàn hảo (nhãn) + bộ theo dõi",
                     **score(track(perfect, frames[:n], p))})
    return rows


def run_video(job):
    method, align = job
    cv2.setNumThreads(1)
    recs, imgs = load(VIDEO_TEST)
    p = params()[method]
    r = analyse(imgs, p, [x["frame"] for x in recs], align)
    truth = [transform(centers(x), M) for x, M in zip(recs, r.matrices)]
    tracks = [np.array([t[1:3] for t in f]).reshape(-1, 2) for f in r.tracks]
    name = METHODS[method] + ("" if align else " (không căn khung)")
    rows = [row(name, truth, r.detections), row(name + " + theo dõi", truth, tracks)]
    series = {"detected": r.detected.tolist(), "tracked": r.tracked.tolist()}
    shift = [float(np.hypot(*M[:, 2])) for M in r.matrices]
    mot = id_rows(name, truth, r, [x["frame"] for x in recs], p) if align else []
    return job, rows, series, shift, mot


def run_still(method):
    """Mốc so sánh: phương pháp ảnh tĩnh (học trên FFD) chạy riêng từng khung."""
    cv2.setNumThreads(1)
    recs, imgs = load(VIDEO_TEST)
    if method == "cnn":
        import torch
        torch.set_num_threads(2)
        net = load_model(MODELS / "density_scene.pt")
        maps = [predict_density(net, i) for i in imgs]
        pts, counts, name = [density_points(d) for d in maps], [float(d.sum()) for d in maps], "CNN mật độ"
    else:
        m = joblib.load(MODELS / "classical.joblib")[method]
        pts = [count_fish(i, Params(**m["params"]), method.split("+")[1], m["svm"]) for i in imgs]
        pts, counts, name = [r.points for r in pts], [r.count for r in pts], STILL[method]
    truth = [centers(r) for r in recs]
    rows = [row("Ảnh tĩnh: " + name, truth, pts, counts)]
    if method == "cnn":
        rows.append(row("Ảnh tĩnh: CNN mật độ (đếm đỉnh)", truth, pts))
    return rows


def main():
    jobs = [(m, True) for m in METHODS] + [("median", False)]
    with ProcessPoolExecutor(4) as ex:
        still = [ex.submit(run_still, m) for m in (*STILL, "cnn")]
        out = list(ex.map(run_video, jobs))
        rows = [r for _, rs, *_ in out for r in rs] + [r for f in still for r in f.result()]
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "video_metrics.csv", index=False, float_format="%.3f")
    recs = json.loads((VIDEO / "video.json").read_text("utf-8"))[VIDEO_TEST]
    series = pd.DataFrame({"frame": [r["frame"] for r in recs], "label": [len(r["boxes"]) for r in recs]})
    for (m, align), _, s, shift, _ in out:
        if align:
            series[f"{m}_detected"], series[f"{m}_tracked"] = s["detected"], s["tracked"]
            series["shift_px"] = np.round(shift, 2)
    series.to_csv(RESULTS / "video_series.csv", index=False)
    mot = pd.DataFrame([r for *_, rs in out for r in rs])
    mot.to_csv(RESULTS / "video_tracking.csv", index=False, float_format="%.3f")
    print(table.round(3).to_string(index=False))
    print(mot.round(3).to_string(index=False))
    print(f"Nhãn: trung vị {series.label.median():.0f} con; máy quay lệch tối đa {series.shift_px.max():.0f} px")


if __name__ == "__main__":
    main()
