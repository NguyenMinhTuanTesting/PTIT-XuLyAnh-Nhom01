"""Chuẩn hoá kích thước ảnh và gộp nhãn của FFD + WhiteTray vào một file index.json.

Chạy:  python -m src.build_index
"""
import collections
import json
import re
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from .config import HEIGHT, INDEX, PROCESSED, RAW, TEST_SCENES, VAL_SCENES, WIDTH


def scene_of(filename):
    return re.sub(r"_\d+\.jpg$", "", filename)


def split_of(scene):
    return "test" if scene in TEST_SCENES else "val" if scene in VAL_SCENES else "train"


def ffd_records():
    base = RAW / "FFD" / "Fish Fry Dataset"
    for official, folder in (("train", "train"), ("val", "validation"), ("test", "test")):
        coco = json.loads((base / "annotations" / f"instances_{official}.json").read_text("utf-8"))
        boxes = collections.defaultdict(list)
        for a in coco["annotations"]:
            boxes[a["image_id"]].append(a["bbox"])
        for im in coco["images"]:
            sx, sy = WIDTH / im["width"], HEIGHT / im["height"]
            scene = scene_of(im["file_name"])
            yield {
                "src": str(base / folder / im["file_name"]),
                "path": f"FFD/{im['file_name']}", "dataset": "FFD", "scene": scene,
                "split": split_of(scene), "official_split": official,
                "boxes": [[round(x * sx, 1), round(y * sy, 1), round(w * sx, 1), round(h * sy, 1)]
                          for x, y, w, h in boxes[im["id"]]],
            }


def read_polygons(path):
    """Nhãn YOLO (đa giác hoặc hộp) -> đa giác và hộp theo px ở kích thước chuẩn hoá."""
    polys, boxes = [], []
    for line in path.read_text().splitlines():
        v = np.array(line.split()[1:], float)
        if v.size == 0:
            continue
        if v.size == 4:  # dòng dạng hộp YOLO (cx, cy, w, h)
            cx, cy, w, h = v
            v = np.array([cx - w/2, cy - h/2, cx + w/2, cy - h/2,
                          cx + w/2, cy + h/2, cx - w/2, cy + h/2])
        p = v.reshape(-1, 2) * (WIDTH, HEIGHT)
        (x0, y0), (x1, y1) = p.min(0), p.max(0)
        polys.append(np.round(p, 1).tolist())
        boxes.append(np.round([x0, y0, x1 - x0, y1 - y0], 1).tolist())
    return polys, boxes


def whitetray_records():
    """WhiteTray chỉ dùng để thử tổng quát hoá, không tham gia chọn tham số."""
    for n in (10, 20, 30, 40, 50):
        folder = RAW / f"WT{n}" / "test"
        for i, img in enumerate(sorted((folder / "images").glob("*.jpg"))):
            polys, boxes = read_polygons(folder / "labels" / f"{img.stem}.txt")
            yield {"src": str(img), "path": f"WT{n}/{i:03d}.jpg", "dataset": f"WT{n}",
                   "scene": f"WT{n}", "split": "external", "official_split": "test",
                   "boxes": boxes, "polygons": polys}


def convert(rec):
    img = cv2.imdecode(np.fromfile(rec["src"], np.uint8), cv2.IMREAD_COLOR)
    img = cv2.resize(img, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
    out = PROCESSED / rec["path"]
    cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(out)


def main():
    records = [*ffd_records(), *whitetray_records()]
    for d in {r["dataset"] for r in records}:
        (PROCESSED / d).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor() as ex:
        list(ex.map(convert, records, chunksize=16))
    for r in records:
        r.pop("src")
        r["count"] = len(r["boxes"])
    INDEX.write_text(json.dumps(records), "utf-8")
    table = collections.defaultdict(list)
    for r in records:
        table[r["split"], r["scene"]].append(r["count"])
    for (split, scene), c in sorted(table.items()):
        print(f"{split:9s}{scene:24s}{len(c):4d} ảnh, {min(c)}-{max(c)} con")


if __name__ == "__main__":
    main()
