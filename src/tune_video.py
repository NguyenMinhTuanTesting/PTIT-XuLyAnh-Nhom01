"""Chọn tham số nhánh video, CHỈ trên đoạn WT40 (đoạn WT50 dành để đánh giá).

Bước 1: ngưỡng và hình thái theo Dice với đa giác nhãn.
Bước 2: cách tách cá dính theo F1 vị trí.
Bước 3: tham số theo dõi theo MAE của số quỹ đạo trong từng khung.

Chạy:  python -m src.tune_video
"""
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from itertools import product

import cv2
import numpy as np
import pandas as pd

from .classical import clean
from .config import HEIGHT, MODELS, RESULTS, VIDEO, VIDEO_TUNE, WIDTH
from .data import centers, read_image
from .metrics import count_metrics, iou_dice, match_points, prf
from .video import METHODS, VideoParams, detect, foreground, stabilize, to_gray, track, transform

THRESHOLDS = {"median": (30, 45, 60, 75, 90), "mog2": (4, 8, 16, 32, 64), "diff": (1, 2, 3, 5, 8)}


def load_clip(clip):
    """Trả về (bản ghi, ảnh xám đã căn, tâm nhãn đã căn, ma trận căn)."""
    recs = json.loads((VIDEO / "video.json").read_text("utf-8"))[clip]
    grays, mats = stabilize([to_gray(read_image(VIDEO / r["path"])) for r in recs])
    return recs, grays, [transform(centers(r), M) for r, M in zip(recs, mats)], mats


def label_mask(rec, M):
    out = np.zeros((HEIGHT, WIDTH), np.uint8)
    for poly in rec["polygons"]:
        cv2.fillPoly(out, [np.round(transform(poly, M)).astype(np.int32)], 255)
    return out


def tune_method(method):
    cv2.setNumThreads(1)
    recs, grays, truth, mats = load_clip(VIDEO_TUNE)
    pick = range(0, len(recs), 12)
    gt = {i: label_mask(recs[i], mats[i]) for i in pick}
    log, best = [], (-1, None, None)
    for t in THRESHOLDS[method]:
        raw = list(foreground(grays, VideoParams(method=method, threshold=t)))
        for o, c in product((1, 3, 5), (1, 3, 7, 11, 15, 21, 27)):
            p = VideoParams(method=method, threshold=t, open_k=o, close_k=c)
            dice = float(np.mean([iou_dice(gt[i], clean(raw[i], p.shape()))[1] for i in pick]))
            log.append({"bước": 1, "method": method, "threshold": t, "open_k": o, "close_k": c, "dice": dice})
            if dice > best[0]:
                best = (dice, p, raw)
    _, p, raw = best

    pick, base, best = range(0, len(recs), 6), p, (-1, None)
    split = [("components", 9, 2.0), *product(("watershed",), (9, 15, 21, 27), (2.0, 4.0, 6.0))]
    for (s, d, a), area in product(split, (120, 250, 400)):
        p = replace(base, splitter=s, peak_dist=d, peak_abs=a, min_area=area)
        dets = [detect(raw[i], p)[1] for i in pick]
        f1 = prf(*np.sum([match_points(truth[i], x) for i, x in zip(pick, dets)], 0))["F1"]
        mae = count_metrics([len(truth[i]) for i in pick], [len(x) for x in dets])["MAE"]
        log.append({"bước": 2, "method": method, "splitter": s, "peak_dist": d, "peak_abs": a,
                    "min_area": area, "F1": f1, "MAE": mae})
        if f1 > best[0]:
            best = (f1, p)
    base = best[1]

    dets = [detect(m, base)[1] for m in raw]
    frames, n = [r["frame"] for r in recs], [len(t) for t in truth]
    best = (1e9, None)
    for g, h, a in product((30, 45, 60), (2, 3, 5), (0, 2, 5, 10)):
        p = replace(base, gate=g, min_hits=h, max_age=a)
        mae = count_metrics(n, [len(t) for t in track(dets, frames, p)])["MAE"]
        log.append({"bước": 3, "method": method, "gate": g, "min_hits": h, "max_age": a, "MAE": mae})
        if mae < best[0]:
            best = (mae, p)
    return asdict(best[1]), log


def main():
    with ProcessPoolExecutor(3) as ex:
        out = list(ex.map(tune_method, METHODS))
    (MODELS / "video.json").write_text(json.dumps({p["method"]: p for p, _ in out}, indent=1), "utf-8")
    log = pd.DataFrame([r for _, rows in out for r in rows])
    log.to_csv(RESULTS / "tuning_video.csv", index=False, float_format="%.4f")
    for p, rows in out:
        print(METHODS[p["method"]], {k: v for k, v in p.items() if k != "method"})
        d = pd.DataFrame(rows)
        print("  Dice %.3f | F1 %.3f | MAE theo dõi %.2f" % (d.dice.max(), d.F1.max(), d[d["bước"] == 3].MAE.min()))


if __name__ == "__main__":
    main()
