# Checklist Phát hành (Release Checklist)

Thực hiện đầy đủ các mục sau trước khi gắn tag phát hành hoặc đưa vào thử nghiệm thực tế:

## 1. Chất lượng mã nguồn & kiểm thử
- [ ] `python tests/run_all.py` PASS toàn bộ (không có `FAIL`; kiểm tra lại các mục `SKIP` nếu môi trường có đủ thư viện).
- [ ] `python scripts/run_regression.py` thoát mã `0`, không tụt F1 hay tăng FP/giờ so với `tests/regression/baseline.json`.
- [ ] Chạy `scripts/evaluate_events.py` trên video quay thật của thiết bị/camera mục tiêu và kiểm tra `report.html` + `--by-condition`.

## 2. Hiệu năng trên thiết bị đích
- [ ] Chạy `python scripts/benchmark.py --min-fps 15` trên thiết bị mục tiêu và điền số FPS thật vào bảng trong `README.md` và `docs/deploy_edge.md`.
- [ ] Nếu dùng ONNX/TensorRT/OpenVINO, xác nhận bước kiểm tra tương đương trong `scripts/export_model.py` đạt `PASS`.

## 3. Quyền riêng tư & bảo mật
- [ ] Kiểm tra cấu hình mặc định trong `configs/default.yaml`:
  - `clip.enabled: false` (không ghi video khi chưa có `--save-clips` + `--i-consent`)
  - `notify.enabled: false` (không gửi dữ liệu ra ngoài mặc định)
  - `service.host: "127.0.0.1"` và `service.serve_video: false`
- [ ] Không có bất kỳ token, mật khẩu hay API key nào được ghi cứng trong mã nguồn, YAML, log hay báo cáo.
- [ ] Khi chạy dịch vụ công khai hơn localhost, bắt buộc đặt biến môi trường `DROWSY_API_TOKEN`.

## 4. Phiên bản & đóng gói
- [ ] Cập nhật `__version__` trong `drowsy/__init__.py` và ghi chú trong `CHANGELOG.md`.
- [ ] Gắn tag git: `git tag -a v1.0.0 -m "Release v1.0.0"`.
- [ ] Đóng gói `drowsy-detector.zip` sạch (loại trừ `__pycache__`, `.venv`, `.git`, `datasets`, `models`, `profiles`, `reports`, `clips`, `runs`).
- [ ] (Nếu dùng Docker) chạy thử `docker build` & `docker compose up` trên máy có Docker daemon và xác nhận healthcheck xanh.
- [ ] (Nếu dùng Windows exe) chạy `python scripts/build_exe.py --onnx-only` và kiểm thử bản build trên máy sạch.
