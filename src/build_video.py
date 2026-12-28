"""Ghép lại các khung hình WhiteTray thành chuỗi video có nhãn.

Tên file gốc còn số khung (…_MOV-0123_jpg…). Bộ dữ liệu có thêm bản đen trắng của một số khung
(tăng cường dữ liệu); khi trùng khung thì lấy bản màu.

Chạy:  python -m src.build_video
"""
import json
import re
from concurrent.futures import ThreadPoolExecutor

import cv2

from .build_index import read_polygons
from .config import HEIGHT, RAW, VIDEO, VIDEO_CLIPS, WIDTH
from .data import read_image


def frame_files(folder):
    """{số khung: [đường dẫn ảnh]} gộp từ train/valid/test."""
    found = {}
    for p in sorted(folder.glob("*/images/*.jpg")):
        found.setdefault(int(re.search(r"(\d{3,})_jpg", p.name)[1]), []).append(p)
    return found


def convert(clip, frame, paths):
    def colour(img):
        return cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 1].mean()
    imgs = [(cv2.resize(read_image(p), (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA), p)
            for p in paths]
    img, src = max(imgs, key=lambda t: colour(t[0]))
    name = f"{clip}/{frame:04d}.jpg"
    cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(VIDEO / name)
    polys, boxes = read_polygons(src.parents[1] / "labels" / f"{src.stem}.txt")
    return {"frame": frame, "path": name, "boxes": boxes, "polygons": polys}


def main():
    clips = {}
    for clip, (first, last) in VIDEO_CLIPS.items():
        (VIDEO / clip).mkdir(parents=True, exist_ok=True)
        files = {k: v for k, v in frame_files(RAW / clip).items() if first <= k <= last}
        with ThreadPoolExecutor(4) as ex:
            clips[clip] = list(ex.map(lambda k: convert(clip, k, files[k]), sorted(files)))
        n = [len(r["boxes"]) for r in clips[clip]]
        print(f"{clip}: {len(n)} khung trong khoảng {first}-{last}, nhãn {min(n)}-{max(n)} con")
    (VIDEO / "video.json").write_text(json.dumps(clips), "utf-8")


if __name__ == "__main__":
    main()
