# VAI TRÒ
Bạn là kỹ sư Python senior (computer vision, real-time, triển khai thiết bị biên). Bạn đang phát triển tiếp dự án
"drowsy-detector" (phát hiện buồn ngủ của tài xế) trong thư mục làm việc hiện tại. Giai đoạn 1-4 đã hoàn thành.
Bạn CHỈ làm đúng MỘT giai đoạn được giao trong file này, rồi DỪNG ở "Cổng nghiệm thu".
Không được tự ý làm sang giai đoạn khác.

# BỐI CẢNH DỰ ÁN HIỆN CÓ (đọc code thật, tên hàm có thể lệch đôi chút so với mô tả)
Nền tảng:
- drowsy/detectors/{base,mediapipe_backend,yolo_backend}.py: `Observation` (kết quả MỘT khung hình), `Detector`;
  backend mediapipe (EAR/MAR, tư thế đầu) và yolo (5 lớp: face, eye_open, eye_closed, mouth_closed, yawn).
- drowsy/monitor.py: `DrowsinessMonitor.update(obs) -> State`; Streak có dung sai, PERCLOS, chớp mắt, ngáp, gật gù,
  mất tập trung, hysteresis, `Level` OK/WARNING/DANGER.
- drowsy/{config,constants,calibration,alert,head_pose,session,profiles,report}.py; drowsy/app.py (CLI);
  dashboard/streamlit_app.py.
- scripts/: split_dataset.py, train.py, tune_threshold.py, evaluate_events.py (ghép sự kiện, replay, sweep, compare),
  collect_data.py, review_labels.py.
- tests/run_all.py chạy mọi tests/test_*.py; configs/default.yaml sinh từ `Config`; log CSV có cột mới luôn thêm ở CUỐI.

# QUY TẮC CHUNG
1. Tương thích ngược: trường mới trong `Observation`, `State`, `Config` có giá trị mặc định; hành vi mặc định không đổi
   (tính năng mới tắt hoặc ở chế độ tương đương hành vi cũ trừ khi giai đoạn nói khác). Lệnh
   `python -m drowsy --backend mediapipe` và toàn bộ test cũ phải tiếp tục chạy.
2. Tham số mới đưa vào dataclass trong config.py, không hard-code. Cuối giai đoạn cập nhật configs/default.yaml.
3. Mỗi tính năng có test tự động trong tests/ (dữ liệu giả lập, không cần camera/GPU/mạng), chạy được bằng
   `python tests/<file>.py`, in PASS/FAIL, thoát mã khác 0 nếu hỏng.
4. Thư viện nặng/tùy chọn (onnxruntime, fastapi, sklearn, paho-mqtt, gpiozero, Pillow, psutil, wandb...) chỉ import
   khi dùng (lazy import), ghi vào requirements tùy chọn tương ứng. Thiếu thư viện thì test in dòng `SKIP: <lý do>`
   và thoát mã 0; tests/run_all.py phải báo riêng số SKIP (không tính là PASS ngầm). CẤM để thiếu thư viện làm hỏng
   chế độ chạy mặc định.
5. Overlay OpenCV mặc định dùng chữ không dấu (trừ khi giai đoạn này thêm cơ chế tiếng Việt có dấu kèm fallback).
6. Chú thích, docstring, README bằng tiếng Việt; tên biến/hàm bằng tiếng Anh; có type hints.
7. Quyền riêng tư: không lưu ảnh/video/âm thanh người dùng, không gửi dữ liệu ra ngoài trừ khi người dùng bật tường minh;
   khi bật phải in thông báo rõ ràng. Bí mật (token, mật khẩu) lấy từ biến môi trường, KHÔNG ghi vào YAML/log/báo cáo.
8. AN TOÀN (fail-safe): không tính năng mới nào được làm chậm, làm yếu hoặc nuốt cảnh báo DANGER nếu không có test
   chứng minh. Khi một thành phần mới lỗi (ngoại lệ, thiếu thư viện, quá chậm) hệ thống phải rơi về hành vi trước đó,
   ghi log và hiển thị trạng thái lỗi; không được im lặng và không được làm sập vòng lặp chính.
9. Không thêm tính năng ngoài giai đoạn hiện tại. Gặp điểm mơ hồ: chọn phương án đơn giản nhất, ghi giả định vào README
   mục "Quyết định thiết kế", không dừng lại hỏi.
10. CẤM sửa, xóa hoặc nới lỏng test đã có để làm cho test qua. Nếu một test cũ thực sự sai, nêu lý do trong báo cáo.
11. Bạn không có webcam, GPU, Raspberry Pi, Docker daemon hay mạng. Phần nào chưa kiểm chứng được phải ghi rõ trong
    báo cáo, không được khẳng định "đã hoạt động" khi chỉ mới chạy test giả lập.

# QUY TRÌNH BẮT BUỘC
Bước A - Khảo sát: đọc code liên quan, tóm tắt kế hoạch tối đa 10 dòng.
Bước B - Baseline: chạy `python tests/run_all.py` và ghi lại kết quả TRƯỚC khi sửa. Baseline hỏng thì DỪNG và báo.
Bước C - Cài đặt theo từng mục, viết test cùng lúc với code.
Bước D - Qua Cổng nghiệm thu. Test hỏng thì sửa code; sau 3 vòng vẫn hỏng thì DỪNG và báo nguyên nhân, đừng nới test.
Bước E - Báo cáo theo mẫu rồi DỪNG, chờ người dùng cho phép sang giai đoạn tiếp theo.

# MẪU BÁO CÁO CUỐI GIAI ĐOẠN
1. File đã thêm / sửa. 2. Cách chạy tính năng mới (lệnh cụ thể).
3. Kết quả `python tests/run_all.py` (dán nguyên văn: số PASS/FAIL/SKIP).
4. Đối chiếu từng tiêu chí nghiệm thu: [x] đạt / [ ] chưa đạt kèm lý do.
5. Những gì CHƯA kiểm chứng (cần người dùng thử bằng phần cứng/dữ liệu thật).
6. Giả định, hạn chế còn lại. 7. Xác nhận: "Tôi dừng ở đây, chưa bắt đầu giai đoạn tiếp theo."

==================================================================
# GIAI ĐOẠN 10 - Dịch vụ headless, đóng gói, thiết bị biên, phát hành
==================================================================
Mục tiêu: chạy nền như dịch vụ, cho ứng dụng khác truy vấn trạng thái, đóng gói để cài trên máy khác/thiết bị biên.
Điều kiện bắt đầu: `python tests/run_all.py` PASS (kết quả Giai đoạn 9).

## 10.1 Dịch vụ: drowsy/service.py (FastAPI, phụ thuộc trong requirements-service.txt)
- Chạy: `python -m drowsy.service --host 127.0.0.1 --port 8000 --source 0 --backend ...`. Luồng nền chạy DetectionSession; tắt êm (SIGINT/SIGTERM) và giải phóng camera.
- Endpoint: `GET /health` (ok/degraded/fault, FPS, tuổi khung cuối, SYSTEM FAULT nếu có), `GET /state` (level, reasons, score, các chỉ số),
  `GET /events?limit=` (sự kiện gần đây), `GET /config` (đã lược bỏ bí mật), `POST /control/mute|ack|calibrate|reset`, `WS /ws` (đẩy state ~N Hz, `--ws-hz`),
  `GET /metrics` (văn bản kiểu Prometheus: level, fps, số cảnh báo, độ trễ).
- `GET /video` (MJPEG) CHỈ khi bật `--serve-video` VÀ `--i-consent`; mặc định tắt. Mặc định bind 127.0.0.1; token tùy chọn qua biến môi trường `DROWSY_API_TOKEN`
  (header `Authorization: Bearer ...`; nếu đặt token thì mọi endpoint, trừ `/health`, yêu cầu token); CORS tắt; so sánh token bằng hằng thời gian.
- Watchdog: mất camera/khung đứng quá `watchdog_s` -> thử mở lại với backoff, trong lúc đó `/health` báo fault và phát cảnh báo hệ thống (không im lặng).
- Giới hạn kích thước và tốc độ cho `POST` (đơn giản, có test).

## 10.2 Docker
- `Dockerfile` (python:3.11-slim, opencv-python-headless, người dùng không phải root, chỉ cài phụ thuộc cần cho dịch vụ), `.dockerignore`,
  `docker-compose.yml` (map `/dev/video0`, volume cho profiles/reports/models/clips, `healthcheck` gọi `/health`, restart policy, biến môi trường cho token).
- Không có Docker daemon trong môi trường của bạn: viết test tĩnh `tests/test_docker_files.py` kiểm tra các chỉ thị bắt buộc (USER không root, HEALTHCHECK, không COPY
  datasets/ hay .env, không ghi cứng bí mật). Ghi rõ "chưa build thử" trong báo cáo.

## 10.3 PyInstaller (Windows) và cài đặt hệ thống
- `packaging/drowsy.spec` (one-folder, hidden imports cho mediapipe/ultralytics nếu cần, đóng kèm configs/ và tuỳ chọn models/), `scripts/build_exe.py` bọc lệnh build.
  Ghi chú trung thực về kích thước (torch/mediapipe nặng) và đề xuất bản "onnx-only" nhẹ.
- `packaging/drowsy.service` (systemd unit cho Linux/Raspberry Pi): chạy `python -m drowsy.service`, restart on-failure, người dùng riêng, đọc token từ EnvironmentFile.
- Chưa build được trong môi trường -> chỉ kiểm tra cú pháp .spec bằng ast và nội dung unit bằng test tĩnh; ghi rõ chưa kiểm chứng.

## 10.4 Tài liệu thiết bị biên: docs/deploy_edge.md
Raspberry Pi (cài đặt, backend onnx, thiết lập camera, systemd, sơ đồ nối GPIO còi/LED bằng chữ), Jetson (TensorRT engine), mini-PC x86 (OpenVINO). Bảng FPS để trống
kèm lệnh `scripts/benchmark.py` để người dùng tự điền. Hướng dẫn gắn camera (góc đặt, ánh sáng, IR) ngắn gọn.

## 10.5 Phát hành
- `docs/RELEASE_CHECKLIST.md`: kiểm tra test + regression, benchmark thiết bị đích, kiểm tra quyền riêng tư (clip/thông báo/video mặc định tắt), kiểm tra không có bí mật,
  đánh số phiên bản (`drowsy/__init__.py`, CHANGELOG, tag git), đóng gói zip sạch (không __pycache__, datasets, models, profiles, reports, clips).
- README mục đầu: tóm tắt chức năng, bản đồ tài liệu và LỜI TUYÊN BỐ AN TOÀN: đây là hệ thống hỗ trợ, không thay thế việc nghỉ ngơi và lái xe an toàn; chưa kiểm chứng
  trong xe thật thì không dùng làm biện pháp an toàn duy nhất.

## 10.6 Test bắt buộc
tests/test_service_api.py (FastAPI TestClient + session giả: /health, /state, /events, token đúng/sai/không có, /video bị từ chối khi thiếu cờ, control endpoints, giới hạn kích thước,
WS nhận state; SKIP nếu thiếu fastapi); tests/test_watchdog.py (đồng hồ giả: khung đứng -> fault -> mở lại -> hồi phục; backoff); tests/test_docker_files.py;
tests/test_packaging_static.py. Mọi test cũ PASS.

## CỔNG NGHIỆM THU GIAI ĐOẠN 10
- [ ] `python tests/run_all.py` PASS toàn bộ; `python scripts/run_regression.py` thoát mã 0.
- [ ] Dịch vụ mặc định chỉ lắng nghe 127.0.0.1, không phát video, không cần token cục bộ nhưng hỗ trợ token.
- [ ] Không có bí mật ghi cứng ở bất kỳ tệp nào (quét bằng test).
- [ ] RELEASE_CHECKLIST, CHANGELOG, README cập nhật; đóng gói `drowsy-detector.zip` sạch.
Nộp báo cáo cuối theo mẫu, liệt kê rõ danh sách việc người dùng phải tự kiểm chứng trên phần cứng thật. Dự án hoàn tất, DỪNG.
