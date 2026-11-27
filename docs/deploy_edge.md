# Hướng dẫn triển khai trên thiết bị biên (Edge Deployment)

> **Cảnh báo an toàn**: Đây là hệ thống hỗ trợ cảnh báo, **không thay thế** việc nghỉ ngơi và lái xe an toàn. Cần thử nghiệm kỹ trên phần cứng thật trước khi sử dụng trong xe.

## 1. Raspberry Pi 4 / 5 (64-bit OS)
1. **Cài đặt môi trường nhẹ (không cần PyTorch/ultralytics)**:
   ```bash
   python3 -m venv .venv && source .venv/bin/activate
   pip install numpy opencv-python-headless PyYAML -r requirements-edge.txt -r requirements-service.txt
   ```
2. **Xuất model ONNX** trên máy mạnh/Colab với độ phân giải nhẹ (`--imgsz 320` hoặc `640`):
   ```bash
   python scripts/export_model.py --weights models/best.pt --format onnx --imgsz 320
   ```
   Chép `models/best.onnx` và `models/best.json` sang Raspberry Pi.
3. **Cài dịch vụ chạy nền bằng systemd**:
   - Tạo user riêng và thêm vào nhóm `video`: `sudo useradd -r -m -G video drowsy`
   - Tạo `/etc/drowsy/drowsy.env` (quyền `chmod 600`) chứa `DROWSY_API_TOKEN=...` (nếu cần).
   - Chép `packaging/drowsy.service` vào `/etc/systemd/system/drowsy.service`:
     ```bash
     sudo systemctl daemon-reload
     sudo systemctl enable --now drowsy.service
     curl http://127.0.0.1:8000/health
     ```
4. **Sơ đồ nối dây GPIO còi/LED (đánh số chân BCM)**:
   ```text
   Raspberry Pi GPIO 17 (Pin 11) ---> [Điện trở 220Ω] ---> (+) LED (-) ---> GND (Pin 9)
   Raspberry Pi GPIO 27 (Pin 13) ---> (+) Active Buzzer (-) --------------> GND (Pin 14)
   ```
   Cài thêm `pip install -r requirements-notify.txt` và bật `notify.gpio_enabled: true`.

## 2. NVIDIA Jetson (Nano / Orin Nano)
- Xuất sang TensorRT Engine ngay trên thiết bị Jetson đích:
  ```bash
  python scripts/export_model.py --weights models/best.pt --format engine --half --imgsz 640
  ```
- Hoặc dùng `onnxruntime-gpu` với `onnx.providers: ["tensorrt", "cuda", "cpu"]`.

## 3. Mini-PC x86 (Intel CPU / NUC)
- Xuất sang OpenVINO:
  ```bash
  python scripts/export_model.py --weights models/best.pt --format openvino --imgsz 640
  ```
- Hoặc đặt `onnx.providers: ["openvino", "cpu"]` trong `configs/default.yaml`.

## 4. Hướng dẫn lắp đặt camera trong xe
- Đặt camera cao ngang tầm bảng đồng hồ hoặc gần gương chiếu hậu, góc lệch ngang/dọc dưới `20°`, tránh ngược sáng trực tiếp từ kính lái.
- Ban đêm nên dùng camera hồng ngoại (IR 850nm/940nm) và bật `lighting.enabled: true`.
- Sau khi cố định vị trí camera, luôn chạy hiệu chỉnh tư thế trung tính (`c`) và lưu hồ sơ tài xế (`s`).

## 5. Bảng Benchmark (người dùng tự điền trên thiết bị đích)
Chạy lệnh đo chuẩn trên thiết bị đích:
```bash
python scripts/benchmark.py --video clip.mp4 --frames 200 --min-fps 15 --out bench.csv
```

| Thiết bị | Backend | Kích thước ảnh | FPS thực tế | p95 (ms) | RAM (MB) |
|---|---|---|---|---|---|
| Raspberry Pi 4 | onnx | 320×320 | *(tự điền)* | | |
| Raspberry Pi 5 | onnx | 320×320 | *(tự điền)* | | |
| Jetson Orin Nano | engine (FP16) | 640×640 | *(tự điền)* | | |
| Mini-PC Intel x86 | openvino / onnx | 640×640 | *(tự điền)* | | |
