# Báo cáo Đánh giá & Phân tích Kỹ thuật — Drowsiness Detector (YOLOv8n)

Tài liệu tổng hợp số liệu **đo thực tế** (không dùng số liệu giả lập) để đưa trực tiếp vào báo cáo và slide bảo vệ đồ án.

---

## 1. So sánh Mô hình v1 vs v2 vs v3 — Phân tích Rò rỉ Dữ liệu & Mở rộng Chủ thể

| Tiêu chí | v1 (`drowsy_v1_20261125`) | v2 (`drowsy_v2_20261126`) | v3 (`drowsy_v3_20261129`) |
|---|---|---|---|
| **Quy mô & Chủ thể** | 219 ảnh, **1 người** (rò rỉ chủ thể) | 731 ảnh, **6 người** (`train`: 2, `val`: 2, `test`: 2) | **1.601 ảnh, 7 người** (`train`: 3 gồm sáng/thiếu sáng/kính/nói chuyện, `val`: 2, `test`: 2) |
| **Mẫu `yawn` (`train/val/test`)** | `18 / 3 / 7` | `88 / 41 / 24` | **`173 / 41 / 24`** |
| **mAP50 trên `val`** | `0.956` *(cùng 1 người)* | `0.891` *(2 người lạ)* | **`0.917`** *(+2.6% trên cùng 2 người lạ)* |
| **mAP50 trên `test` độc lập** | `0.947` *(ảo, cùng 1 người)* | `0.746` *(2 người lạ)* | **`0.774`** *(+2.8% trên cùng 2 người lạ)* |
| **AP50 `eye_open` / `eye_closed`** | `0.990 / 0.803` | `0.743 / 0.750` | **`0.783 / 0.785`** *(+4.0% / +3.5%)* |
| **AP50 `mouth_closed` / `yawn`** | `0.992 / 0.953` | `0.586 / 0.665` | **`0.840` (+25.4%) / `0.474`** *(khắt khe hơn với `yawn` sau khi thêm dữ liệu nói chuyện)* |
| **Runtime Mắt (`test`)** | `TP=4, TN=22, FP=0, FN=3` | `TP=42, TN=34, FP=12, FN=1` | **`TP=41, TN=37, FP=9, FN=3`** *(giảm báo nhầm mắt `FP: 12 → 9`)* |
| **Runtime Ngáp (`test`)** | `TP=0, TN=22, FN=1, None=7` *(mù ngáp)* | `TP=14, TN=74, FP=6, FN=0` | `TP=8, TN=76, FP=5, FN=5` *(giảm FP ngáp khi nói chuyện, đánh đổi recall ngáp)* |

### Chỉ số từng lớp YOLOv8n v3 trên tập `test` độc lập (110 ảnh — `subj05` + `subj06`)

| Lớp | Số ảnh | Số box (instances) | Precision | Recall | AP50 | AP50-95 | Ngưỡng `val`-tuned |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Tổng (`all`)** | 110 | 439 | 0.769 | 0.763 | **0.774** | 0.441 | — |
| `face` | 110 | 110 | 0.985 | 0.991 | 0.986 | 0.745 | `0.75` |
| `eye_open` | 57 | 113 | 0.736 | 0.814 | 0.783 | 0.496 | `0.67` |
| `eye_closed` | 53 | 106 | 0.733 | 0.745 | 0.785 | 0.332 | `0.18` |
| `mouth_closed` | 86 | 86 | 0.837 | 0.802 | 0.840 | 0.348 | `0.21` |
| `yawn` | 24 | 24 | 0.552 | 0.462 | 0.474 | 0.284 | `0.37` |

> **Thông điệp trọng tâm khi trình bày slide**:
> - Từ **v1 → v2**: loại bỏ rò rỉ dữ liệu theo chủ thể (`mAP50` giảm từ `0.947` ảo xuống `0.746` thực), khắc phục lỗi bỏ sót 100% ngáp do overfit ngưỡng.
> - Từ **v2 → v3** (thêm người thứ 3 `subj07` + điều kiện đeo kính/thiếu sáng/nói chuyện, giữ nguyên cùng tập `val`/`test` độc lập): `val mAP50` tăng `0.891 → 0.917`, `test mAP50` tăng `0.746 → 0.774`, đặc biệt `eye_closed` (+3.5%), `eye_open` (+4.0%) và `mouth_closed` (+25.4%) cải thiện mạnh; đồng thời ghi nhận trung thực sự đánh đổi giảm `yawn` AP50 khi bổ sung nhiều mẫu nói chuyện (`mouth_closed`) hơn tỷ lệ mẫu ngáp.

---

## 2. Benchmark Hiệu năng Thực tế trên CPU

Đo bằng `scripts/benchmark.py --frames 40 --out reports/benchmark_results.csv` trên **Intel Core i3-10110U 2.10GHz** (không có GPU rời), độ phân giải đầu vào `640×480`, `imgsz=640`:

| Backend | Định dạng model | FPS trung bình | Độ trễ p50 (ms) | Độ trễ p95 (ms) | Ghi chú triển khai |
|---|---|---:|---:|---:|---|
| `mediapipe` | FaceMesh (TFLite XNNPACK) | **130.3** | **6.31** | **10.03** | Siêu nhẹ cho CPU yếu, có ước lượng tư thế đầu |
| `yolo` | `models/best.pt` (PyTorch CPU, 640×640) | 2.6 | 341.22 | 555.95 | Nặng trên CPU laptop không GPU |
| `onnx` | `models/best.onnx` (ONNX Runtime CPU, 640×640) | 3.2 | 259.55 | 696.13 | Nhanh hơn PyTorch +23% FPS; giữ nguyên độ chính xác 640 |
| `onnx` (fast) | `models/best_320.onnx` (ONNX Runtime CPU, 320×320, 2.2 GFLOPs) | **32.1** | **31.38** | **36.41** | **Nhanh gấp 12.3× PyTorch**, vượt mốc 15 FPS thời gian thực trên CPU i3 (đánh đổi: `eye_closed` nhạy hơn ở cỡ nhỏ: `FP=22`, `FN=1`; `yawn` giữ vững `TP=15, FN=0`) |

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
