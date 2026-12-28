# Đếm và theo dõi cá giống trong khay lấy mẫu

Đồ án cuối kỳ môn Xử lý ảnh (INT13146), Nhóm 01, đề tài **“Đếm tôm/cá trong ao nuôi”**.

Chương trình nhận **video hoặc ảnh** quay chụp khay cá từ trên xuống, trả về **số cá trong khay**
và **vị trí từng con**; với video có thêm mã số và đường bơi.

![Các công đoạn xử lý video](docs/video.png)

| | |
|---|---|
| **Video** | Lệch trung bình 1,9 con mỗi khung hình, khay khoảng 51 con (cá rô phi giống, WhiteTray) |
| **Ảnh tĩnh** | Lệch khoảng 1,5 con mỗi ảnh, khay 20–80 con (cá vược giống, FFD) |
| **Yêu cầu máy** | Python 3.12 trở lên, không cần GPU |
| **Chạy thử** | Có sẵn mô hình, video và ảnh mẫu, không cần tải dữ liệu |

**Phạm vi:** đếm cá trong khay lấy mẫu, không đếm trực tiếp cả ao vì nước đục và cá che khuất
nhau. Chưa hỗ trợ đếm tôm. Kết quả gồm cả cá sống và cá chết.

## Chạy thử trong 3 bước

### Bước 1. Tải mã nguồn

```
git clone https://github.com/NguyenMinhTuanTesting/PTIT-XuLyAnh-Nhom01.git
cd PTIT-XuLyAnh-Nhom01
```

Không có Git: bấm **Code → Download ZIP** ở đầu trang, giải nén, rồi mở terminal trong thư mục đó.

### Bước 2. Cài thư viện

Kiểm tra `python --version` cho ra 3.12 trở lên; nếu chưa có, tải tại
[python.org](https://www.python.org/downloads/).

**Windows (PowerShell):**

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

**macOS / Linux:**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

### Bước 3. Mở app demo

**Windows:** `.venv\Scripts\python -m streamlit run app.py`

**macOS / Linux:** `.venv/bin/python -m streamlit run app.py`

Trình duyệt mở <http://localhost:8501> (nếu không tự mở, hãy dán địa chỉ này vào). Sau đó:

- **Video** (mở sẵn): app tự xử lý video mẫu trong khoảng 15 giây, rồi hiện số cá, đường bơi và
  biểu đồ số cá theo thời gian. Kéo thanh **Khung hình** để xem từng khung, đổi **Cách trừ nền** để
  so sánh, bấm **Tạo video kết quả** để xem hoặc tải video đã vẽ. Muốn thử video của bạn, bấm **Upload**.
- **Ảnh:** chọn **Ảnh** ở thanh bên, bấm **Upload** và chọn một ảnh trong `samples/`. Tên file ghi sẵn
  số cá thật, ví dụ `40_yellow_low_2dead_that-40.jpg` có 40 con. Bấm **So sánh tất cả phương pháp**
  để so các cách đếm.

Nhấn `Ctrl + C` trong terminal để tắt app.

> Ảnh `WT…` là loài cá và khay khác với dữ liệu huấn luyện. Chương trình đếm thừa nhiều trên các ảnh
> này; chúng được giữ lại để minh hoạ giới hạn của phương pháp.

### Kiểm tra cài đặt

`.venv\Scripts\python -m pytest -q` (Windows) hoặc `.venv/bin/python -m pytest -q` (macOS/Linux).
Khi chưa tải dữ liệu, kết quả đúng là **17 passed, 1 skipped**.

### Lỗi thường gặp

| Hiện tượng | Cách xử lý |
|---|---|
| `python` không được nhận diện | Cài lại Python và chọn **Add python.exe to PATH**, hoặc thử `py` thay cho `python` |
| `No matching distribution found` khi cài | Phiên bản Python thấp hơn 3.12; cài bản mới rồi xoá `.venv` và làm lại Bước 2 |
| `Port 8501 is not available` | Thêm `--server.port 8502` vào cuối lệnh và mở `http://localhost:8502` |
| App đếm sai nhiều với video tự quay | Đặt máy cố định, quay thẳng từ trên xuống, khay nền sáng, 3–10 giây; cá cần bơi, vì cá đứng yên suốt đoạn sẽ lẫn vào nền |
| App đếm sai nhiều với ảnh tự chụp | Chụp thẳng từ trên xuống, ảnh dọc 9:16, khay nền sáng; loài cá khác cần huấn luyện lại |

## Kết quả trên video

Đoạn WT50, 179 khung liên tiếp, nhãn 47–55 con mỗi khung. Tham số được chọn trên một video khác (WT40).

| Phương pháp | MAE (con) | Độ lệch | F1 vị trí | Trung vị cả đoạn |
|---|---|---|---|---|
| **Nền trung vị + theo dõi** | **1,94** | −1,11 | 0,906 | 50 |
| Nền trung vị, chưa theo dõi | 6,04 | −5,98 | 0,919 | 45 |
| MOG2 + theo dõi | 9,62 | −9,62 | 0,686 | 42 |
| Hiệu ba khung + theo dõi | 7,36 | −7,13 | 0,563 | 44 |
| Ảnh tĩnh: CNN từng khung | 12,74 | +12,74 | 0,929 | 63 |
| Ảnh tĩnh: CNN, đếm số đỉnh thay cho tổng mật độ | 2,48 | +1,76 | 0,929 | 52 |
| Ảnh tĩnh: Otsu + SVM từng khung | 27,71 | +27,71 | 0,777 | 78 |

![Số cá theo thời gian](docs/video-so-ca.png)

**Hạn chế:** chỉ đánh giá trên một đoạn video, một khay. Số đếm ổn định nhưng mã số từng con còn hay
bị nhầm khi cá chồng nhau (IDF1 0,636; 109 lần nhầm trong 40 khung với 51 con), nên chưa phù hợp để
theo dõi hành vi từng con.

## Kết quả trên ảnh tĩnh

**FFD, 285 ảnh thuộc 4 cảnh chưa từng dùng khi huấn luyện hay chọn tham số:**

| Phương pháp | MAE (con) | RMSE | MAPE | F1 vị trí |
|---|---|---|---|---|
| CNN mật độ | 1,49 | 2,03 | 3,1% | 0,916 |
| Otsu + SVM | 1,58 | 2,39 | 3,2% | 0,965 |
| Thích nghi + watershed | 2,16 | 3,00 | 4,7% | 0,932 |
| Thích nghi + SVM | 2,52 | 3,51 | 5,0% | 0,935 |
| Otsu + watershed | 2,69 | 3,63 | 5,3% | 0,917 |
| Thích nghi + vùng liên thông | 2,83 | 3,97 | 5,5% | 0,931 |
| Otsu + vùng liên thông | 19,63 | 25,55 | 31,8% | 0,742 |
| Mốc: trung bình train | 19,93 | 22,34 | 58,5% | – |

CNN và Otsu + SVM có sai số đếm gần như ngang nhau (chênh khoảng 0,1 con trên chỉ 4 cảnh test,
chưa đủ để kết luận bên nào tốt hơn). Otsu + SVM định vị từng con tốt hơn.

**Tỉ lệ cá được định vị đúng theo mức chồng lấn** (hộp nhãn bị cá khác che, một phần ba tập test):

| Phương pháp | không chồng (<10%) | chồng vừa (10-50%) | chồng nhiều (>50%) |
|---|---|---|---|
| Otsu + SVM | 99,5% | 97,8% | 92,5% |
| CNN mật độ | 100,0% | 90,7% | 60,7% |

**WhiteTray, 98 ảnh cá rô phi, không huấn luyện lại:**

| Phương pháp | MAE (con) | RMSE | MAPE | F1 vị trí |
|---|---|---|---|---|
| Otsu + vùng liên thông | 3,61 | 5,24 | 14,1% | 0,808 |
| Thích nghi + vùng liên thông | 7,14 | 7,97 | 30,7% | 0,833 |
| Thích nghi + watershed | 15,41 | 16,28 | 59,5% | 0,759 |
| Thích nghi + SVM | 15,67 | 18,19 | 55,5% | 0,744 |
| Mốc: trung bình train | 19,60 | 23,73 | 123,5% | – |
| CNN mật độ | 19,81 | 20,92 | 94,2% | 0,805 |
| Otsu + watershed | 21,46 | 27,84 | 124,8% | 0,713 |
| Otsu + SVM | 31,29 | 37,15 | 121,4% | 0,653 |

**Hạn chế chính:** chưa phương pháp nào tổng quát hoá được sang loài cá và khay khác. Quan sát ca
sai cho thấy hai nguyên nhân: cá to hơn bị tách thành nhiều con, và mép khay, nhãn dán, khe gạch bị
đếm thành cá. Vùng liên thông có MAE thấp ở đây một phần do bỏ sót và đếm thừa bù trừ nhau
(F1 chỉ khoảng 0,8). Muốn dùng cho khay mới cần gán nhãn thêm ảnh và huấn luyện lại.

**Ảnh hưởng của cách chia tập (CNN):** MAE 1,15 con với bản chia gốc, so với 1,49 con khi
chia theo cảnh. Hai tập test khác nhau và mỗi mô hình chỉ huấn luyện một lần, nên đây là dấu hiệu
bản chia gốc cho kết quả lạc quan hơn, chưa phải phép đo chính xác.

Nhãn WhiteTray 40 và 50 có ảnh lệch so với số cá công bố (ví dụ 51–55 thay vì 50); số liệu trên
tính theo nhãn thực có trong file. Chi tiết và hình nằm trong `results/`.

## Phương pháp

### Video

![Sáu công đoạn của nhánh video](docs/so-do-video.png)

1. **Căn khung:** ORB + RANSAC bù rung máy quay.
2. **Trừ nền:** nền trung vị, MOG2 hoặc hiệu ba khung liên tiếp.
3. **Hình thái:** closing, bỏ vùng nhỏ.
4. **Tách cá dính:** watershed trên biến đổi khoảng cách.
5. **Theo dõi:** bộ lọc Kalman và ghép Hungarian.
6. **Đếm:** số quỹ đạo trong từng khung, lấy trung vị cả đoạn.

### Ảnh tĩnh

![Sơ đồ hai nhánh xử lý](docs/so-do.png)

1. **Tiền xử lý:** lọc trung vị, chia cho nền ước lượng bằng phép closing, CLAHE (tuỳ cấu hình).
2. **Phân đoạn:** Otsu toàn cục hoặc ngưỡng thích nghi Gauss.
3. **Hình thái:** opening, closing, bỏ vùng nhỏ hơn 120 px.
4. **Tách cá dính:** vùng liên thông hoặc watershed trên biến đổi khoảng cách.
5. **Đặc trưng + SVM:** 14 đặc trưng mỗi vùng; SVC lọc nhiễu, SVR ước lượng số cá trong vùng.

Nhánh CNN (`DensityNet`, khoảng 0,18 triệu tham số) dự đoán bản đồ mật độ: tổng bản đồ là số cá,
các đỉnh là vị trí cá.

![Bản đồ mật độ của CNN](docs/cnn.png)

## Chạy lại toàn bộ thực nghiệm

1. Tải 6 bộ dữ liệu bằng trình duyệt (bảng bên dưới) và chép các file `.zip` vào `data/archives/`.
2. Chạy lần lượt:

| Lệnh | Việc làm |
|---|---|
| `python -m src.prepare_data` | Kiểm tra SHA-256, giải nén |
| `python -m src.build_index` | Chuẩn hoá ảnh về 540×960, chia tập theo cảnh |
| `python -m src.tune_classical` | Tìm tham số trên val, huấn luyện SVM |
| `python -m src.train_cnn` | Huấn luyện CNN (chia theo cảnh) |
| `python -m src.train_cnn --split official` | Huấn luyện CNN trên bản chia gốc để đo rò rỉ |
| `python -m src.evaluate` | Đánh giá, ghi bảng và hình vào `results/` |
| `python -m src.failures` | Phân tích ca thất bại |
| `python -m src.build_video` | Ghép khung hình WhiteTray 40 và 50 thành chuỗi video |
| `python -m src.tune_video` | Chọn tham số video trên WT40 |
| `python -m src.evaluate_video` | Đánh giá video trên WT50 |
| `python notebooks/build.py` | Tạo lại notebook minh hoạ |
| `python -m pytest -q` | Kiểm thử |

Trên máy 4 nhân, không có GPU: bước chọn tham số ảnh mất khoảng 4–5 phút, chọn tham số video khoảng 3–5 phút, mỗi lần huấn luyện CNN
khoảng 13 phút, các bước còn lại dưới 2 phút.

Trong bảng trên, thay `python` bằng `.venv\Scripts\python` (Windows) hoặc `.venv/bin/python`
(macOS/Linux) nếu chưa kích hoạt môi trường ảo.

Hạt giống ngẫu nhiên cố định (`SEED = 42` trong `src/config.py`).

## Cấu trúc thư mục

```
app.py                 App demo Streamlit
src/
  config.py            Đường dẫn, hằng số, danh sách cảnh val/test
  classical.py         Pipeline xử lý ảnh cổ điển
  blob_model.py        SVM hai bước cho từng vùng
  cnn.py               Mạng CNN và bản đồ mật độ
  video.py             Căn khung, trừ nền, theo dõi, đếm trong video
  metrics.py           Chỉ số đếm, phát hiện, phân đoạn, theo dõi
  data.py              Đọc dữ liệu đã chuẩn hoá
  prepare_data.py, build_index.py, tune_classical.py, train_cnn.py,
  evaluate.py, failures.py, build_video.py, tune_video.py,
  evaluate_video.py             Các bước thực nghiệm ở bảng trên
  package.py           Đóng gói file .zip
notebooks/demo.ipynb   Minh hoạ từng công đoạn, đã chạy sẵn (xem trực tiếp trên GitHub)
models/                Mô hình đã huấn luyện
results/               Bảng số liệu và hình
samples/               Ảnh và video mẫu để thử app
annotations/           Mã số từng con cho 40 khung đầu của WT50
tests/                 Kiểm thử tự động
```

## Dữ liệu

Tất cả theo giấy phép [CC BY 4.0](http://creativecommons.org/licenses/by/4.0).

| Bộ | Nội dung | DOI |
|---|---|---|
| FFD | 1.101 ảnh cá vược giống, Z. Zhai, H. Xu, Y. Wu, 2024 | [10.17632/y52ffd3xdc.1](https://doi.org/10.17632/y52ffd3xdc.1) |
| WhiteTray 10 | Cá rô phi giống, A. C. Costa và cộng sự, 2026 | [10.17632/kjtycfjkt3.1](https://doi.org/10.17632/kjtycfjkt3.1) |
| WhiteTray 20 | như trên | [10.17632/jpmp539j5t.1](https://doi.org/10.17632/jpmp539j5t.1) |
| WhiteTray 30 | như trên | [10.17632/vh5cfk49ws.1](https://doi.org/10.17632/vh5cfk49ws.1) |
| WhiteTray 40 | như trên | [10.17632/f9s975hkdr.1](https://doi.org/10.17632/f9s975hkdr.1) |
| WhiteTray 50 | như trên | [10.17632/fxtyccykf8.1](https://doi.org/10.17632/fxtyccykf8.1) |

**Cách chia tập.** FFD chỉ có 16 cảnh quay, mỗi cảnh 55–79 ảnh. Bản chia gốc để cả 16 cảnh
xuất hiện ở cả train, val và test. Đồ án chia lại theo cảnh: 8 cảnh train, 4 val, 4 test.
Với ảnh tĩnh, WhiteTray chỉ dùng để thử trên loài khác. Với video, WT40 dùng để chọn tham số và WT50
dùng để đánh giá. Mã số cá trong `annotations/` do đồ án gán bán tự động có công cụ AI hỗ trợ, đã rà các
chỗ cá cắt nhau nhưng nên được người kiểm tra lại. Video mẫu `samples/video_WT50_that-51.mp4` được ghép
từ WhiteTray 50 (CC BY 4.0), đã đổi kích thước; tốc độ 30 khung/giây là giả định.

## Khai báo sử dụng AI

Mã nguồn và mã số cá trong `annotations/` được tạo với sự hỗ trợ của Claude Code (Anthropic).
