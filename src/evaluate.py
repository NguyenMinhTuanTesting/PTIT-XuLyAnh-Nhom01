"""Đánh giá cuối cùng: mọi phương pháp trên FFD test (cảnh chưa từng thấy) và WhiteTray.

Chạy:  python -m src.evaluate
Kết quả: results/metrics.csv, metrics_by_count.csv, segmentation_whitetray.csv,
         leakage.csv, per_image.csv và các hình results/fig_*.png
"""
from concurrent.futures import ProcessPoolExecutor

import cv2
import joblib
import matplotlib
import numpy as np
import pandas as pd

from .classical import Params, count_fish, make_mask
from .cnn import density_points, load_model, predict_density
from .config import MODELS, RESULTS
from .data import centers, load_image, load_index
from .metrics import count_metrics, iou_dice, match_points, prf

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

NAMES = {"components": "vùng liên thông", "watershed": "watershed", "svm": "SVM"}
SEG = {"otsu": "Otsu", "adaptive": "Thích nghi"}


def label(key):
    m, s = key.split("+")
    return f"{SEG[m]} + {NAMES[s]}"


def classical_one(rec):
    cv2.setNumThreads(1)
    bank = classical_one.__dict__.setdefault("bank", joblib.load(MODELS / "classical.joblib"))
    img, rows = load_image(rec), []
    for key, m in bank.items():
        r = count_fish(img, Params(**m["params"]), key.split("+")[1], m["svm"])
        rows.append(row(rec, label(key), r.count, r.points))
    seg = []
    if rec.get("polygons"):
        gt = np.zeros(img.shape[:2], np.uint8)
        for p in rec["polygons"]:
            cv2.fillPoly(gt, [np.round(p).astype(np.int32)], 255)
        for key in ("otsu+svm", "adaptive+svm"):
            iou, dice = iou_dice(gt, make_mask(img, Params(**bank[key]["params"]))[0])
            seg.append({"dataset": rec["dataset"], "Phân đoạn": SEG[key.split("+")[0]],
                        "IoU": iou, "Dice": dice})
    return rows, seg


def row(rec, method, count, pts):
    tp, fp, fn = match_points(centers(rec), pts)
    return {"path": rec["path"], "dataset": rec["dataset"], "scene": rec["scene"],
            "method": method, "true": rec["count"], "pred": float(count),
            "tp": tp, "fp": fp, "fn": fn}


def cnn_rows(net, records, name):
    out = []
    for r in records:
        d = predict_density(net, load_image(r))
        out.append(row(r, name, d.sum(), density_points(d)))
    return out


def summarize(df, by):
    return pd.DataFrame([
        {**dict(zip(by, k)), "n": len(g), **count_metrics(g.true, g.pred),
         **prf(g.tp.sum(), g.fp.sum(), g.fn.sum())}
        for k, g in df.groupby(by, sort=False)])


def figures(df):
    test = df[df.dataset == "FFD"]
    methods = list(dict.fromkeys(test.method))
    fig, ax = plt.subplots(2, 4, figsize=(15, 7.5), sharex=True, sharey=True)
    for a in ax.flat[len(methods):]:
        a.axis("off")
    for a, m in zip(ax.flat, methods):
        g = test[test.method == m]
        a.plot([10, 95], [10, 95], color="#999", lw=1)
        a.scatter(g.true, g.pred, s=14, alpha=0.4, color="#2f6db5", edgecolor="none")
        a.set_title(f"{m}\nMAE = {(g.pred - g.true).abs().mean():.2f}", fontsize=10)
        a.set_xlabel("Số cá thật")
        a.set_ylabel("Số cá đếm được")
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_scatter.png", dpi=130)
    plt.close(fig)

    t = test.assign(level=(test.true / 20).round().astype(int) * 20,
                    err=(test.pred - test.true).abs())
    p = t.pivot_table(index="level", columns="method", values="err")[methods]
    a = p.plot(kind="bar", figsize=(10, 4.5), width=0.8, colormap="viridis")
    a.set(xlabel="Mật độ (con/khay)", ylabel="MAE (con)")
    a.legend(title=None, fontsize=8)
    a.figure.tight_layout()
    a.figure.savefig(RESULTS / "fig_mae_by_density.png", dpi=130)
    plt.close(a.figure)


def main():
    recs = load_index()
    test = [r for r in recs if r["split"] == "test"]
    ext = [r for r in recs if r["split"] == "external"]
    train_mean = np.mean([r["count"] for r in recs if r["split"] == "train"])
    rows, seg = [], []
    with ProcessPoolExecutor() as ex:
        for a, b in ex.map(classical_one, test + ext, chunksize=8):
            rows += a
            seg += b
    net = load_model(MODELS / "density_scene.pt")
    rows += cnn_rows(net, test + ext, "CNN mật độ")
    # Mốc so sánh tối thiểu: luôn đoán số cá trung bình của tập train.
    rows += [row(r, "Mốc: trung bình train", train_mean, np.empty((0, 2))) for r in test + ext]
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "per_image.csv", index=False)
    df["group"] = np.where(df.dataset == "FFD", "FFD test", "WhiteTray")
    metrics = summarize(df, ["group", "method"]).round(3)
    metrics.to_csv(RESULTS / "metrics.csv", index=False)
    by = summarize(df, ["dataset", "scene", "method"]).round(3)
    by.to_csv(RESULTS / "metrics_by_count.csv", index=False)
    s = pd.DataFrame(seg).groupby(["Phân đoạn", "dataset"])[["IoU", "Dice"]].mean().round(3)
    s.to_csv(RESULTS / "segmentation_whitetray.csv")
    figures(df)
    pd.set_option("display.width", 200, "display.max_columns", 30)
    print(metrics.to_string(index=False), "\n\n", s)
    print("\nMAE theo cảnh\n", by.pivot(index="scene", columns="method", values="MAE").to_string())

    official = MODELS / "density_official.pt"
    if official.exists():
        off = [r for r in recs if r["official_split"] == "test" and r["dataset"] == "FFD"]
        lk = pd.concat([
            summarize(pd.DataFrame(cnn_rows(load_model(official), off, "x")), ["dataset"])
            .assign(chia="Bản chia gốc (test trùng cảnh với train)"),
            summarize(df[(df.method == "CNN mật độ") & (df.dataset == "FFD")], ["dataset"])
            .assign(chia="Chia theo cảnh (test là cảnh mới)")])
        lk = lk[["chia", "n", "MAE", "RMSE", "MAPE_%", "F1"]].round(3)
        lk.to_csv(RESULTS / "leakage.csv", index=False)
        print("\nẢnh hưởng của rò rỉ dữ liệu\n", lk.to_string(index=False))


if __name__ == "__main__":
    main()
