"""Huấn luyện CNN bản đồ mật độ trên CPU.

Chạy:  python -m src.train_cnn                  (chia theo cảnh, mô hình chính)
       python -m src.train_cnn --split official (bản chia gốc, để đo rò rỉ dữ liệu)
"""
import argparse
import json
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .cnn import SCALE, STRIDE, DensityNet, density_map, to_tensor
from .config import HEIGHT, MODELS, RESULTS, SEED, WIDTH
from .data import centers, load_image, load_index, subsample

CROP = 384


class Crops(Dataset):
    """Cắt ngẫu nhiên + lật/xoay + đổi màu; mật độ được tính lại trên từng mảnh cắt."""

    def __init__(self, records, repeat):
        self.imgs = [load_image(r) for r in records]
        self.pts = [centers(r) for r in records]
        self.repeat, self.epoch = repeat, 0

    def __len__(self):
        return len(self.imgs) * self.repeat

    def __getitem__(self, i):
        rng = np.random.default_rng((SEED, self.epoch, i))
        k = i % len(self.imgs)
        x0, y0 = rng.integers(0, WIDTH - CROP + 1), rng.integers(0, HEIGHT - CROP + 1)
        img = self.imgs[k][y0:y0 + CROP, x0:x0 + CROP].astype(np.float32)
        p = self.pts[k] - (x0, y0)
        p = p[((p >= 0) & (p < CROP)).all(1)]
        den = density_map(p, CROP, CROP)
        # Đổi độ lợi từng kênh màu, độ sáng và gamma để không học thuộc màu đèn.
        gamma, gain = rng.uniform(0.7, 1.4), rng.uniform(0.75, 1.25, 3)

        def tint(im):
            return np.clip(255 * (im / 255) ** gamma * gain, 0, 255).astype(np.float32)

        ref = tint(self.imgs[k][::4, ::4])
        img = tint(img) + rng.normal(0, 3, img.shape).astype(np.float32)
        r = rng.integers(4)
        img, den = np.rot90(img, r), np.rot90(den, r)
        if rng.random() < 0.5:
            img, den = img[:, ::-1], den[:, ::-1]
        return to_tensor(img.copy(), ref), torch.from_numpy(den.copy())[None] * SCALE


@torch.inference_mode()
def val_mae(net, items):
    net.eval()
    return float(np.mean([abs(net(x[None]).clamp(min=0).sum().item() / SCALE - n)
                          for x, n in items]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("scene", "official"), default="scene")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--per-scene", type=int, default=40)
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    torch.manual_seed(SEED)
    key = "split" if a.split == "scene" else "official_split"
    ffd = [r for r in load_index() if r["dataset"] == "FFD"]
    n_scene = 40 if a.split == "scene" else 20  # cùng khoảng 320 ảnh train cho cả hai
    train = subsample([r for r in ffd if r[key] == "train"], min(a.per_scene, n_scene))
    val = subsample([r for r in ffd if r[key] == "val"], 8 if a.split == "scene" else 2)
    ds = Crops(train, repeat=1)
    g = torch.Generator().manual_seed(SEED)
    dl = DataLoader(ds, batch_size=8, shuffle=True, drop_last=True, generator=g)
    val_items = [(to_tensor(load_image(r)), r["count"]) for r in val]

    net = DensityNet()
    print(f"{len(train)} ảnh train, {len(val)} ảnh val,",
          sum(p.numel() for p in net.parameters()), "tham số", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=a.epochs * len(dl))
    area = (CROP / STRIDE) ** 2
    log, best = [], np.inf
    for ep in range(a.epochs):
        t0, ds.epoch, tot = time.time(), ep, 0.0
        net.train()
        for x, y in dl:
            pred = net(x)
            # MSE từng ô + sai số tổng số cá của mảnh cắt.
            count_err = (pred.sum((1, 2, 3)) - y.sum((1, 2, 3))).abs().mean() / area
            loss = ((pred - y) ** 2).mean() + 0.5 * count_err
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        mae = val_mae(net, val_items)
        log.append({"epoch": ep + 1, "loss": tot / len(dl), "val_MAE": mae})
        print(f"epoch {ep+1:2d} loss {tot/len(dl):.4f} val MAE {mae:.2f} "
              f"{time.time()-t0:.0f}s", flush=True)
        if mae < best:
            best = mae
            torch.save({"state": net.state_dict(), "epoch": ep + 1, "val_MAE": mae},
                       MODELS / f"density_{a.split}.pt")
    (RESULTS / f"train_log_{a.split}.json").write_text(json.dumps(log, indent=1), "utf-8")


if __name__ == "__main__":
    main()
