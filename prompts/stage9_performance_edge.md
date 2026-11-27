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
# GIAI ĐOẠN 9 - Hiệu năng và suy luận nhẹ: ONNX/OpenVINO/TFLite/TensorRT, làm mượt, bỏ khung thích nghi, profiling
==================================================================
Mục tiêu: chạy ổn định trên CPU yếu, Raspberry Pi, Jetson; có số liệu hiệu năng.
Điều kiện bắt đầu: `python tests/run_all.py` PASS (kết quả Giai đoạn 8).

## 9.1 Xuất model: scripts/export_model.py
`--weights models/best.pt --format onnx|openvino|tflite|engine [--imgsz --half --int8 --data ...]` bọc `YOLO.export()`; ghi metadata
(`<model>.json`: định dạng, imgsz, tên lớp, phiên bản công cụ, dataset_hash nếu có). Bước kiểm tra tương đương: chạy PyTorch và model đã xuất trên N ảnh mẫu,
so sánh hộp (IoU >= `--iou-tol`, chênh conf <= `--conf-tol`) và báo kết quả; thoát mã khác 0 nếu lệch quá ngưỡng. Cần ultralytics -> thiếu thì thông báo thân thiện.

## 9.2 Backend ONNX độc lập: drowsy/detectors/onnx_backend.py
- Dùng onnxruntime (chọn provider qua config: cpu/cuda/openvino/coreml/tensorrt, có fallback cpu). Tự cài tiền xử lý (letterbox, RGB, chuẩn hóa) và hậu xử lý
  YOLOv8 (giải mã đầu ra, NMS theo lớp) bằng numpy — KHÔNG phụ thuộc torch/ultralytics lúc chạy.
- Refactor: tách logic "danh sách Box -> Observation" (chọn mặt tài xế, mắt/miệng trong mặt, so conf theo lớp) thành `detectors/yolo_common.py` dùng chung cho
  yolo_backend và onnx_backend. Hành vi yolo_backend KHÔNG đổi (có test đóng băng hành vi trước khi refactor).
- `Config.backend` thêm "onnx"; `OnnxCfg`: đường dẫn model, imgsz, providers, số luồng. Đọc tên lớp từ metadata/`names` nếu có.

## 9.3 Làm mượt: drowsy/smoothing.py
- `BoxSmoother` (EMA và Kalman vận tốc không đổi, chọn bằng config), theo từng track mặt/mắt/miệng; ổn định nhãn bằng bỏ phiếu đa số N khung (`label_vote_n`) để
  tránh nhấp nháy open/closed — nhưng KHÔNG được làm chậm sự kiện nhắm mắt thật quá `max_added_latency_s` (kiểm bằng test).
- Reset khi mất track. Mặc định tắt.

## 9.4 Bỏ khung thích nghi: drowsy/scheduler.py
- Đo độ trễ suy luận (EMA); nếu vượt ngân sách (`target_fps`) thì bỏ detect một số khung, dùng lại Observation trước (`stale=True`, vị trí hộp dự đoán nếu có
  smoothing), tối đa `max_skip` khung liên tiếp. KHÔNG bỏ khung khi Level >= WARNING hoặc trạng thái mắt đang đổi.
- Monitor nhận timestamp thật (không đoán), xử lý khung stale đúng (không tăng thời lượng nhắm mắt chỉ vì lặp lại khung cũ quá lâu: giới hạn `max_stale_s`).
- `Observation` thêm `stale: bool = False`. Mặc định tắt.

## 9.5 Profiling và benchmark
- drowsy/profiler.py: đo từng chặng (capture, tiền xử lý, suy luận, hậu xử lý, monitor, vẽ), FPS, độ trễ p50/p95/p99; CPU%/RAM qua psutil (tùy chọn); nhiệt độ qua
  psutil hoặc /sys/class/thermal (Linux) nếu có. `--profile` in tóm tắt khi thoát và ghi `profile.json`. Overhead khi tắt = 0.
- scripts/benchmark.py: chạy các backend (mediapipe, yolo, onnx — cái nào có) trên một video N khung, in bảng so sánh FPS/độ trễ/RAM, xuất CSV;
  `--min-fps 15` thoát mã 1 nếu không đạt (để dùng khi nghiệm thu thiết bị đích).

## 9.6 Test bắt buộc
tests/test_yolo_common.py (đóng băng hành vi: chọn mặt, mắt trong mặt, so conf, None khi không có); tests/test_onnx_postprocess.py (letterbox và ánh xạ tọa độ ngược,
giải mã tensor đầu ra tổng hợp, NMS, cho Observation giống yolo_backend khi cùng danh sách Box; SKIP phần chạy session nếu thiếu onnxruntime);
tests/test_smoothing.py (giảm phương sai jitter, độ trễ <= max_added_latency_s, reset); tests/test_scheduler.py (đồng hồ giả: bỏ khung khi quá tải, không bỏ khi
WARNING, giới hạn max_skip/max_stale_s, monitor ra cùng level khi suy luận chậm giả lập); tests/test_profiler.py (đồng hồ giả: p50/p95 đúng; tắt thì không phát sinh chi phí);
tests/test_export_cli.py (tham số, thông báo thiếu ultralytics; SKIP phần xuất thật). Mọi test cũ PASS.

## 9.7 Tài liệu
README: "Triển khai nhẹ" (bảng chọn định dạng theo thiết bị), "Benchmark", "Làm mượt & bỏ khung". Ô FPS theo thiết bị để TRỐNG chờ người dùng điền sau khi chạy benchmark thật. CHANGELOG Giai đoạn 9.

## CỔNG NGHIỆM THU GIAI ĐOẠN 9
- [ ] `python tests/run_all.py` PASS toàn bộ.
- [ ] Mặc định (smoothing/scheduler/profiler tắt) hành vi và level giống hệt trước giai đoạn; backend yolo không đổi kết quả sau refactor.
- [ ] Backend onnx hoạt động end-to-end trên tensor tổng hợp; chưa có model thật thì ghi "chưa kiểm chứng với model thật".
- [ ] Có test chứng minh scheduler không làm mất cảnh báo DANGER.
- [ ] configs/default.yaml, README, CHANGELOG cập nhật.
Nộp báo cáo theo mẫu và DỪNG. Không bắt đầu Giai đoạn 10.
