"""Hằng số và đường dẫn dùng chung (mọi đường dẫn đều tương đối với gốc dự án)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
ARCHIVES = ROOT / "data" / "archives"
PROCESSED = ROOT / "data" / "processed"
INDEX = PROCESSED / "index.json"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"

SEED = 42
WIDTH, HEIGHT = 540, 960      # kích thước chuẩn hoá (rộng, cao), giữ tỉ lệ 9:16
MATCH_RADIUS = 30             # px, bán kính khớp điểm dự đoán với nhãn (cá dài ~80 px)

# Chia theo CẢNH. Mỗi tập val/test có đủ 4 mức 20/40/60/80 con, 2 màu đèn, 2 độ sáng.
TEST_SCENES = ("20_white_high_1dead", "40_yellow_low_2dead",
               "60_yellow_high_5dead", "80_white_low_6dead")
VAL_SCENES = ("20_yellow_low_2dead", "40_white_high_4dead",
              "60_white_low_3dead", "80_yellow_high_5dead")

# Video ghép từ khung hình WhiteTray: {đoạn: (khung đầu, khung cuối)}. Hai đoạn là hai video khác nhau.
VIDEO = PROCESSED / "video"
VIDEO_CLIPS = {"WT40": (976, 1232), "WT50": (0, 178)}
VIDEO_TUNE, VIDEO_TEST = "WT40", "WT50"
