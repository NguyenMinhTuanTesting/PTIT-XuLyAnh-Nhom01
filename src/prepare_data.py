"""Kiểm tra SHA-256 và giải nén các bộ dữ liệu CC BY 4.0 của Mendeley Data.

Mendeley chặn tải tự động (Cloudflare) nên cần tải bằng trình duyệt:
mở từng liên kết, bấm "Download All" hoặc nút tải cạnh tên file .zip.

Chạy:  python -m src.prepare_data --from "đường/dẫn/thư mục Downloads"
Bỏ --from nếu đã chép các file .zip vào data/archives.
"""
import argparse
import hashlib
import io
import sys
import zipfile
from pathlib import Path

from .config import ARCHIVES, RAW

# thư mục đích: (tên file gốc, mã dataset, sha256)
DATASETS = {
    "FFD": ("FFD.zip", "y52ffd3xdc",
            "1950ebbf5246577921ea577c0981e4f0862be9307145c1ba2d9bbc79b1f79a90"),
    "WT10": ("ON_Fingerlings_WhiteTray_10_polygon_fish.zip", "kjtycfjkt3",
             "9799d56af70954922a3dd35f2f905df1a4b83dc603ee79179c0fb69b920c8f03"),
    "WT20": ("ON_Fingerlings_WhiteTray_20_polygon_fish.zip", "jpmp539j5t",
             "f4faebb6ac558fa5bb53bcd4c9f3a15e949f03966f46b83a07760dfba0d24757"),
    "WT30": ("ON_Fingerlings_WhiteTray_30_polygon_fish.zip", "vh5cfk49ws",
             "e5439ce28929dfc4c83e9b628fd8f1f2dc5aa02222f744453b96c8dd6c1b3b88"),
    "WT40": ("ON_Fingerlings_WhiteTray_40_polygon_fish.zip", "f9s975hkdr",
             "be377a6cc5aa03d5cb69aeaa661341db30cefcb64e9b13cb443296f6bc73fef7"),
    "WT50": ("ON_Fingerlings_WhiteTray_50_polygon_fish.zip", "fxtyccykf8",
             "1393b526526f97649e2a17eeab59b978d35b5360937c197d916b51828f773860"),
}


def find_archive(folder, filename, digest):
    """Trả về nội dung zip đúng mã băm; nhận cả zip bọc ngoài của "Download All"."""
    for path in sorted(folder.glob("*.zip")):
        # Chỉ mở file có tên liên quan, không đụng tới zip khác của người dùng.
        if not ("fish" in path.name.lower() or path.name.startswith(("FFD", "ON_", "Oreo", "WT"))):
            continue
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() == digest:
            return data
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                for name in z.namelist():
                    if Path(name).name == filename:
                        inner = z.read(name)
                        if hashlib.sha256(inner).hexdigest() == digest:
                            return inner
        except zipfile.BadZipFile:
            print(f"  bỏ qua {path.name}: file zip hỏng hoặc tải chưa xong")
    return None


def prepare(folder):
    missing = []
    for key, (filename, ds, digest) in DATASETS.items():
        out = RAW / key
        if (out / ".done").exists():
            print(f"{key}: đã có sẵn")
            continue
        data = find_archive(folder, filename, digest)
        if data is None:
            missing.append(key)
            print(f"{key}: THIẾU, tải {filename} tại https://data.mendeley.com/datasets/{ds}/1")
            continue
        out.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            for m in z.namelist():  # chặn đường dẫn thoát ra ngoài thư mục đích
                if not (out / m).resolve().is_relative_to(out.resolve()):
                    raise RuntimeError(f"{key}: đường dẫn không an toàn {m}")
            z.extractall(out)
        (out / ".done").touch()
        print(f"{key}: xong, SHA-256 khớp")
    return missing


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--from", dest="folder", type=Path, default=ARCHIVES)
    ARCHIVES.mkdir(parents=True, exist_ok=True)
    sys.exit(1 if prepare(ap.parse_args().folder) else 0)
