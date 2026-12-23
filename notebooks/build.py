"""Sinh và chạy notebooks/demo.ipynb.  Chạy:  python notebooks/build.py"""
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

M, C = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    M("# Đếm cá giống trong khay lấy mẫu\nMinh hoạ từng công đoạn của pipeline trên một ảnh "
      "test, sau đó xem kết quả tổng hợp. Cần chạy trước các bước trong `README.md`."),
    C("import os, sys\nfrom pathlib import Path\n"
      "ROOT = Path.cwd() if (Path.cwd() / 'src').exists() else Path.cwd().parent\n"
      "os.chdir(ROOT); sys.path.insert(0, str(ROOT))\n"
      "import cv2, joblib, numpy as np, pandas as pd, matplotlib.pyplot as plt\n"
      "from IPython.display import Image, display\n"
      "from src.classical import Params, count_fish\nfrom src.cnn import *\n"
      "from src.config import *\nfrom src.data import *\n\n"
      "def show(images, size=3.2):\n"
      "    fig, ax = plt.subplots(1, len(images), figsize=(size * len(images), size * 1.8))\n"
      "    for a, (t, im) in zip(np.atleast_1d(ax), images.items()):\n"
      "        a.imshow(im[..., ::-1] if im.ndim == 3 else im, cmap='gray' if im.dtype == np.uint8 else 'viridis')\n"
      "        a.set_title(t); a.axis('off')\n    plt.tight_layout(); plt.show()"),
    M("## 1. Dữ liệu\nTập được chia **theo cảnh**: không cảnh nào xuất hiện ở cả train và test."),
    C("df = pd.DataFrame(load_index())\n"
      "df.groupby(['split', 'scene'])['count'].agg(['size', 'min', 'max'])"),
    M("## 2. Pipeline cổ điển\nTiền xử lý → phân đoạn Otsu → hình thái → đặc trưng vùng + SVM."),
    C("rec = [r for r in load_index('test') if r['scene'].startswith('60')][0]\n"
      "img = load_image(rec)\nbank = joblib.load(MODELS / 'classical.joblib')\nm = bank['otsu+svm']\n"
      "print('Tham số đã chọn trên val:', m['params'])\n"
      "res = count_fish(img, Params(**m['params']), 'svm', m['svm'])\nvis = img.copy()\n"
      "for x, y in res.points: cv2.circle(vis, (int(x), int(y)), 7, (0, 0, 255), -1)\n"
      "print('Thật:', rec['count'], '| Đếm được:', res.count)\n"
      "show({'Ảnh gốc': img, **res.stages, 'Kết quả': vis})"),
    M("## 3. CNN bản đồ mật độ"),
    C("d = predict_density(load_model(MODELS / 'density_scene.pt'), img)\n"
      "print('Thật:', rec['count'], '| Tổng mật độ:', round(float(d.sum()), 1))\n"
      "show({'Ảnh gốc': img, 'Mật độ dự đoán': d, 'Mật độ nhãn': density_map(centers(rec), HEIGHT, WIDTH)})"),
    M("## 4. Kết quả tổng hợp"),
    C("pd.read_csv(RESULTS / 'metrics.csv')"),
    C("pd.read_csv(RESULTS / 'leakage.csv')"),
    C("for f in ('fig_scatter.png', 'fig_mae_by_density.png'): display(Image(str(RESULTS / f)))"),
    M("## 5. Ca thất bại\nXanh lá: đếm đúng. Đỏ: bỏ sót. Dấu X xanh dương: đếm thừa."),
    C("display(pd.read_csv(RESULTS / 'failure_stats.csv'))\n"
      "for f in sorted(RESULTS.glob('fig_failures_*.png')): print(f.name); display(Image(str(f), width=900))"),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {
    "name": "python3", "display_name": "Python 3", "language": "python"}})
here = Path(__file__).resolve().parent
NotebookClient(nb, timeout=300, kernel_name="python3", resources={"metadata": {"path": str(here)}}).execute()
nbf.write(nb, here / "demo.ipynb")
print("Đã ghi notebooks/demo.ipynb")
