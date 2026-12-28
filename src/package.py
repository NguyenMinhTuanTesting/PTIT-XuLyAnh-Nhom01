"""Đóng gói mã nguồn để nộp (không kèm dữ liệu và môi trường ảo).  Chạy:  python -m src.package"""
import zipfile

from .config import ROOT

KEEP = ["app.py", "README.md", "requirements.txt", ".gitignore", ".streamlit/config.toml",
        "src/*.py", "tests/*.py", "notebooks/*", "models/*", "results/*", "samples/*", "docs/*",
        "annotations/*"]

if __name__ == "__main__":
    out = ROOT / "dist" / "DemCaGiong_MaNguon.zip"
    out.parent.mkdir(exist_ok=True)
    files = sorted({p for k in KEEP for p in ROOT.glob(k) if p.is_file()})
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, "DemCaGiong/" + p.relative_to(ROOT).as_posix())
    print(f"{out.name}: {len(files)} file, {out.stat().st_size / 1e6:.1f} MB")
