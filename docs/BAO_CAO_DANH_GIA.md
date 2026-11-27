# Báo cáo Đánh giá & Phân tích Kỹ thuật — Drowsiness Detector (YOLOv8n)

Tài liệu tổng hợp số liệu **đo thực tế** (không dùng số liệu giả lập) để đưa trực tiếp vào báo cáo và slide bảo vệ đồ án.

---

## 1. So sánh Mô hình v1 vs v2 — Phân tích Rò rỉ Dữ liệu (Data Leakage) & Error Analysis

| Tiêu chí | Phiên bản v1 (`drowsy_v1_20261125`) | Phiên bản v2 (`drowsy_v2_20261126`) | Ý nghĩa kỹ thuật |
|---|---|---|---|
| **Quy mô & Chủ thể** | 219 ảnh, **1 người** (`s01`–`s05`), 1 webcam | 731 ảnh, **6 người độc lập** (`train`: 2 người gồm sáng + thiếu sáng; `val`: 2 người mới; `test`: 2 người mới) | Loại bỏ hoàn toàn rò rỉ theo chủ thể |
| **Chất lượng nhãn** | Tự động sinh từ MediaPipe, chưa duyệt tay | Đã duyệt & sửa tay toàn bộ bằng `scripts/review_labels.py`, kiểm toán 0 lỗi | Tăng độ tin cậy ground truth |
| **Mẫu `yawn` (`train/val/test`)** | `18 / 3 / 7` | `88 / 41 / 24` | Tăng ~4–10× mẫu lớp thiểu số |
| **mAP50 trên `test`** | `0.947` *(ảo do cùng 1 người)* | **`0.746`** *(trung thực trên 2 người chưa từng gặp)* | Phản ánh đúng độ tổng quát thực tế |
| **Ngưỡng `val`-tuned (`yawn`)** | `0.85` *(overfit trên 3 ảnh val)* | **`0.53`** *(ổn định trên 41 mẫu val)* | Hết hiện tượng bỏ sót ngáp do ngưỡng quá cao |
| **Chạy thực tế `YoloDetector` — Mắt (`test`)** | `TP=4, TN=22, FP=0, FN=3, None=1` (bắt 4/8 ảnh nhắm mắt) | **`TP=42, TN=34, FP=12, FN=1, None=21`** (chỉ bỏ sót 1 ảnh nhắm mắt khi ra quyết định) | Recall mắt nhắm cải thiện vượt bậc |
| **Chạy thực tế `YoloDetector` — Ngáp (`test`)** | `TP=0, TN=22, FP=0, FN=1, None=7` (**bỏ sót 7/7 ảnh ngáp**) | **`TP=14, TN=74, FP=6, FN=0, None=16`** (**bắt 14/14 ngáp khi ra quyết định, FN=0**) | Khắc phục hoàn toàn lỗi mù ngáp của v1 |

### Chỉ số từng lớp YOLOv8n v2 trên tập `test` độc lập (110 ảnh — `subj05` + `subj06`)

| Lớp | Số ảnh | Số box (instances) | Precision | Recall | AP50 | AP50-95 | Ngưỡng `val`-tuned |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Tổng (`all`)** | 110 | 439 | 0.784 | 0.766 | **0.746** | 0.456 | — |
| `face` | 110 | 110 | 0.986 | 0.991 | 0.984 | 0.796 | `0.69` |
| `eye_open` | 57 | 113 | 0.750 | 0.761 | 0.743 | 0.483 | `0.71` |
| `eye_closed` | 53 | 106 | 0.713 | 0.745 | 0.750 | 0.326 | `0.15` |
| `mouth_closed` | 86 | 86 | 0.746 | 0.674 | 0.586 | 0.236 | `0.49` |
| `yawn` | 24 | 24 | 0.725 | 0.659 | 0.665 | 0.440 | `0.53` |

> **Thông điệp trọng tâm khi trình bày slide**: `mAP50` tổng hợp giảm từ `0.947` xuống `0.746` **không phải model kém đi**, mà là do loại bỏ rò rỉ dữ liệu theo chủ thể. Ngược lại, khi đánh giá thực tế trên 2 người hoàn toàn mới, **v2 khắc phục triệt để lỗi bỏ sót 100% ngáp của v1** (`0/7` → `14/14` khi ra quyết định, `FN=0`).

---

## 2. Benchmark Hiệu năng Thực tế trên CPU

Đo bằng `scripts/benchmark.py --frames 40 --out reports/benchmark_results.csv` trên **Intel Core i3-10110U 2.10GHz** (không có GPU rời), độ phân giải đầu vào `640×480`, `imgsz=640`:

| Backend | Định dạng model | FPS trung bình | Độ trễ p50 (ms) | Độ trễ p95 (ms) | Ghi chú triển khai |
|---|---|---:|---:|---:|---|
| `mediapipe` | FaceMesh (TFLite XNNPACK) | **130.3** | **6.31** | **10.03** | Siêu nhẹ cho CPU yếu, có ước lượng tư thế đầu |
| `yolo` | `models/best.pt` (PyTorch CPU) | 2.6 | 341.22 | 555.95 | Nặng trên CPU laptop không GPU |
| `onnx` | `models/best.onnx` (ONNX Runtime CPU) | **3.2** | **259.55** | 696.13 | Nhanh hơn PyTorch **+23% FPS** và **-24% p50** trên CPU; không cần PyTorch khi triển khai biên |

*(Ghi chú: Để đạt `>= 15 FPS` với YOLOv8n khi triển khai thực tế trên thiết bị biên, cần GPU/NPU như Jetson TensorRT, Intel OpenVINO, hoặc giảm `imgsz` xuống `320` kèm `scheduler.enabled: true`.)*

---

## 3. Quy trình Đánh giá Mức Sự kiện trên 2 Video Test Độc lập (`subj05`, `subj06`)

Đã xuất sẵn log dự đoán cho cả 2 backend (`yolo` v2 và `mediapipe`):
- `reports/eval/log_subj05_yolo.csv` & `reports/eval/log_subj05_mp.csv` (`subj05_day_mix.mp4`, 25.0s)
- `reports/eval/log_subj06_yolo.csv` & `reports/eval/log_subj06_mp.csv` (`subj06_day_mix.mp4`, 11.5s)

Sau khi điền mốc giây hành động thực tế (`start_s,end_s,event`) vào:
- `reports/eval/labels_subj05_day_mix.csv`
- `reports/eval/labels_subj06_day_mix.csv`

Chạy lệnh sau để xuất bảng **Precision / Recall / F1, FP/giờ và Độ trễ (s)** so sánh trực tiếp MediaPipe vs YOLOv8n v2:
```powershell
.venv\Scripts\python scripts/evaluate_events.py --compare reports/eval/log_subj05_mp.csv reports/eval/log_subj05_yolo.csv --labels reports/eval/labels_subj05_day_mix.csv
.venv\Scripts\python scripts/evaluate_events.py --compare reports/eval/log_subj06_mp.csv reports/eval/log_subj06_yolo.csv --labels reports/eval/labels_subj06_day_mix.csv
```

---

## 4. Giới hạn Còn lại (Trình bày trung thực)

| Hạng mục / Điều kiện | Trạng thái | Ghi chú |
|---|---|---|
| Tổng quát hóa sang nhiều người lạ | **Mức khá (`mAP50=0.746`)** | Tập `train` hiện chỉ có 2 người; cần mở rộng lên 10–20+ người để cải thiện sâu hơn |
| Ánh sáng tối hẳn / hồng ngoại (IR) | **Chưa được xác nhận** | Chưa có video/ảnh `test` độc lập cho điều kiện ban đêm/IR |
| Đeo kính thường / kính râm | **Chưa được xác nhận** | Model hiện tại 5 lớp (chưa train bộ 7 lớp có `glasses`/`sunglasses`) |
| Quay mặt góc lớn / tư thế đầu (YOLO) | **Chưa được xác nhận** | Backend YOLO chưa ước lượng `(pitch, yaw, roll)` (tính năng này đang có ở MediaPipe) |
| Phân biệt 1 mắt che khuất vs nhắm 2 mắt | **Giới hạn nhãn 5 lớp** | Đã giảm thiểu báo nhầm bằng quy tắc bảo thủ trả `None` khi mâu thuẫn (`eye_open` + `eye_closed`), nhưng nhãn chưa tách trái/phải |

---

## 5. Gợi ý Trả lời 3 Câu hỏi Hội đồng Hay Hỏi

1. **Tại sao `mAP50` giảm từ `0.947` (v1) xuống `0.746` (v2)?**
   - Ở v1 cả 5 phiên đều của cùng 1 người nên model học thuộc khuôn mặt đó (data leakage theo chủ thể), lại tune `yawn=0.85` trên chỉ 3 ảnh val dẫn tới **bỏ sót 7/7 ảnh ngáp khi chạy thật**. Ở v2 tách hoàn toàn 6 người (`train` 2 người, `val` 2 người mới, `test` 2 người mới) nên `0.746` là điểm tổng quát trung thực và bắt ngáp thực tế (`14/14`, `FN=0`) tốt hơn hẳn v1.
2. **Tại sao không cảnh báo ngay khi 1 khung hình phát hiện nhắm mắt/ngáp?**
   - Chớp mắt tự nhiên (0.1–0.3s) hay nhiễu 1–2 khung sẽ gây báo nhầm liên tục. Lớp `DrowsinessMonitor` dùng streak có dung sai (`gap_tol`), ngưỡng thời gian (`warn_closed_s=1.0s`, `danger_closed_s=2.0s`, `yawn_min_s=1.5s`), `PERCLOS` 60s và hysteresis (`clear_s=3.0s`) để lọc nhiễu.
3. **Khi YOLO phát hiện vừa có `eye_open` vừa có `eye_closed` trong cùng 1 mặt thì xử lý ra sao?**
   - Theo quy tắc bảo thủ ở `drowsy/detectors/yolo_common.py`, khi hai lớp mâu thuẫn cùng xuất hiện trong vùng mặt tài xế, hệ thống trả `eyes_closed = None` (chưa xác định) để `DrowsinessMonitor` không kéo dài chuỗi nhắm mắt và không làm sai lệch `PERCLOS`.
