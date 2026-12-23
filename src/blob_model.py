"""Mô hình SVM hai bước cho từng vùng: SVC lọc nhiễu, SVR ước lượng số cá trong vùng."""
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC, SVR

from .config import SEED


def _pipe(est):
    return make_pipeline(FunctionTransformer(np.log1p), StandardScaler(), est)


class BlobCounter:
    def __init__(self, c_noise=10.0, c_count=10.0):
        self.gate = _pipe(SVC(C=c_noise, class_weight="balanced", random_state=SEED))
        self.count = _pipe(SVR(C=c_count, epsilon=0.1))

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        self.gate.fit(X, y > 0)
        self.count.fit(X[y > 0], y[y > 0])
        return self

    def predict(self, X):
        n = np.maximum(np.rint(self.count.predict(X)), 1).astype(int)
        return np.where(self.gate.predict(X), n, 0)


def blob_targets(lab, points, radius=12):
    """Số tâm cá thuộc từng vùng; tâm nằm ngoài mặt nạ được gán cho vùng gần nhất."""
    y = np.zeros(lab.max(), int)
    h, w = lab.shape
    for x, yy in points:
        cx, cy = int(np.clip(x, 0, w - 1)), int(np.clip(yy, 0, h - 1))
        x0, y0 = max(cx - radius, 0), max(cy - radius, 0)
        win = lab[y0:cy + radius + 1, x0:cx + radius + 1]
        r, c = np.nonzero(win)
        if len(r):
            k = np.argmin((r + y0 - cy) ** 2 + (c + x0 - cx) ** 2)
            y[win[r[k], c[k]] - 1] += 1
    return y
