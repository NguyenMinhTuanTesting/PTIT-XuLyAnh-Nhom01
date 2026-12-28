"""App demo đếm cá giống trong ảnh và video.  Chạy:  streamlit run app.py"""
import json
import tempfile
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.classical import Params, count_fish
from src.cnn import density_points, load_model, predict_density
from src.config import HEIGHT, MODELS, PROCESSED, ROOT, WIDTH
from src.data import load_index, read_image, subsample
from src.evaluate import label
from src.video import METHODS, VideoParams, analyse as analyse_video, draw_tracks, read_video, write_video

CNN = "CNN mật độ"
st.set_page_config(page_title="Đếm cá giống", layout="wide")


@st.cache_resource
def models():
    return joblib.load(MODELS / "classical.joblib"), load_model(MODELS / "density_scene.pt")


@st.cache_data
def samples():
    try:
        recs = [r for r in load_index() if r["split"] in ("test", "external")]
    except FileNotFoundError:
        return {}
    return {f"{r['scene']} · {r['path'].split('/')[-1]}": r for r in subsample(recs, 5)}


def analyse(img, method, bank, net):
    """Trả về (số cá, điểm, các ảnh trung gian)."""
    if method == CNN:
        d = predict_density(net, img)
        heat = cv2.applyColorMap((d / max(d.max(), 1e-6) * 255).astype(np.uint8),
                                 cv2.COLORMAP_VIRIDIS)
        return float(d.sum()), density_points(d), {"Bản đồ mật độ": cv2.resize(heat, (WIDTH, HEIGHT))}
    m = bank[method]
    r = count_fish(img, Params(**m["params"]), method.split("+")[1], m["svm"])
    return r.count, r.points, r.stages


def draw(img, pts):
    out = img.copy()
    for x, y in pts:
        cv2.circle(out, (int(x), int(y)), 7, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(out, (int(x), int(y)), 5, (40, 40, 230), -1, cv2.LINE_AA)
    return out


@st.cache_data(max_entries=2, show_spinner="Đang căn khung, trừ nền và theo dõi cá…")
def run_video(data, method):
    """Phân tích video; trả về (khung đã vẽ, mặt nạ, nền, số cá từng khung, tổng hợp)."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "video"
        path.write_bytes(data)
        images, fps, cut = read_video(path, (WIDTH, HEIGHT))
    if len(images) < 10:
        return None
    p = VideoParams(**json.loads((MODELS / "video.json").read_text())[method])
    r = analyse_video(images, p)
    info = {"count": r.count, "fps": fps, "cut": cut,
            "ids": len({t[0] for f in r.tracks for t in f})}
    series = pd.DataFrame({"Phát hiện từng khung": r.detected, "Sau theo dõi": r.tracked})
    return draw_tracks(images, r), r.stages["masks"], r.stages["background"], series, info


@st.cache_data(max_entries=2, show_spinner="Đang ghi video kết quả…")
def result_video(data, method):
    frames, _, _, _, info = run_video(data, method)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "ket_qua.webm"
        write_video(path, [cv2.resize(f, (360, 640), interpolation=cv2.INTER_AREA) for f in frames],
                    info["fps"])
        return path.read_bytes()


def video_page():
    demo = {p.name: p for p in sorted((ROOT / "samples").glob("*.mp4"))}
    with st.sidebar:
        up = st.file_uploader("Tải video lên", type=["mp4", "mov", "avi", "webm"])
        pick = st.selectbox("Hoặc chọn video mẫu", list(demo), disabled=up is not None)
        method = st.selectbox("Cách trừ nền", list(METHODS), format_func=METHODS.get)
        st.caption("Nên đặt máy cố định, quay thẳng từ trên xuống, khay nền sáng, dài 3-10 giây. "
                   "Chỉ xử lý 300 khung hình đầu.")
    if up is None and not pick:
        st.info("Hãy tải một video khay cá lên để bắt đầu.")
        return
    data = up.getvalue() if up else demo[pick].read_bytes()
    out = run_video(data, method)
    if out is None:
        st.error("Không đọc được video này, hoặc video ngắn hơn 10 khung hình.")
        return
    frames, masks, background, series, info = out
    if up:
        st.warning("Tham số được chọn trên video khay trắng của bộ WhiteTray. Với cảnh khác, "
                   "hãy kiểm tra lại kết quả bằng mắt.")
    if info["cut"]:
        st.info("Video dài hơn 300 khung hình; chỉ phần đầu được xử lý.")

    cols = st.columns(3)
    cols[0].metric("Số cá trong khay", info["count"], help="Trung vị số cá theo dõi được trên cả đoạn")
    cols[1].metric("Số khung hình", len(frames))
    cols[2].metric("Số mã đã cấp", info["ids"],
                   help="Lớn hơn số cá vì một con bị che rồi hiện lại có thể nhận mã mới")
    i = st.slider("Khung hình", 1, len(frames), len(frames) // 2) - 1
    left, mid, right = st.columns(3)
    left.image(frames[i], channels="BGR", width="stretch", caption=f"Theo dõi: {series.iloc[i, 1]} con")
    mid.image(masks[i], width="stretch", caption="Vùng cá sau trừ nền và hình thái")
    right.image(background, width="stretch", caption="Nền trung vị (không có cá)")
    st.subheader("Số cá theo thời gian")
    st.line_chart(series, x_label="Khung hình", y_label="Số cá")
    if st.button("Tạo video kết quả"):
        clip = result_video(data, method)
        st.video(clip, format="video/webm")
        st.download_button("Tải video kết quả", clip, "ket_qua.webm", "video/webm")


def image_page():
    bank, net = models()
    opts = ["otsu+svm", CNN, *[k for k in bank if k != "otsu+svm"]]

    with st.sidebar:
        up = st.file_uploader("Tải ảnh lên", type=["jpg", "jpeg", "png"])
        demo = samples()
        pick = st.selectbox("Hoặc chọn ảnh mẫu", list(demo), disabled=up is not None) if demo else None
        method = st.selectbox("Phương pháp", opts, format_func=lambda k: k if k == CNN else label(k))
        st.caption("Ảnh nên chụp thẳng từ trên xuống, khay nền sáng, ảnh dọc tỉ lệ 9:16. "
                   "Kết quả gồm cả cá sống và cá chết.")

    truth = None
    if up is not None:
        img = cv2.imdecode(np.frombuffer(up.getvalue(), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            st.error("Không đọc được ảnh này. Hãy thử file JPG hoặc PNG khác.")
            return
        h, w = img.shape[:2]
        if w > h:
            img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
            h, w = w, h
        if abs(w / h - WIDTH / HEIGHT) > 0.08:
            st.warning("Ảnh không theo tỉ lệ 9:16 nên sẽ bị kéo giãn, số đếm có thể kém chính xác.")
        img = cv2.resize(img, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
    elif pick:
        truth = demo[pick]["count"]
        img = read_image(PROCESSED / demo[pick]["path"])
    else:
        st.info("Hãy tải một ảnh khay cá lên để bắt đầu.")
        return

    if up is not None or demo[pick]["split"] == "external":
        st.warning("Mô hình được huấn luyện trên khay cá vược của bộ FFD. Với loài cá hoặc loại khay "
                   "khác, kết quả thường bị đếm thừa nhiều; hãy kiểm tra lại bằng mắt.")

    count, pts, stages = analyse(img, method, bank, net)
    cols = st.columns(3)
    cols[0].metric("Số cá đếm được", round(count))
    if truth is not None:
        cols[1].metric("Số cá thật", truth)
        cols[2].metric("Sai lệch", f"{round(count) - truth:+d} con")

    views = {"Ảnh gốc": img, "Kết quả": draw(img, pts), **stages}
    for c, (name, v) in zip(st.columns(len(views)), views.items()):
        c.image(v, caption=name, channels="BGR" if v.ndim == 3 else "GRAY", width="stretch")

    if st.button("So sánh tất cả phương pháp"):
        rows = []
        for k in opts:
            n = analyse(img, k, bank, net)[0]
            rows.append({"Phương pháp": k if k == CNN else label(k), "Số cá": round(n),
                         **({"Sai lệch": round(n) - truth} if truth is not None else {})})
        st.dataframe(pd.DataFrame(rows), hide_index=True)


st.title("Đếm cá giống trong khay lấy mẫu")
page = st.sidebar.radio("Dữ liệu vào", ["Video", "Ảnh"], horizontal=True)
if page == "Video":
    video_page()
else:
    image_page()
