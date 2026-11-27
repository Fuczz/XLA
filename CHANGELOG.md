# Lịch sử thay đổi (CHANGELOG)

## v1.0.0 — Giai đoạn 10 - Dịch vụ headless, đóng gói, thiết bị biên, phát hành
- Thêm `drowsy/service.py`, `ServiceCfg` và `requirements-service.txt`: dịch vụ FastAPI headless (`GET /health`, `/state`, `/events`, `/config`, `/metrics`, `POST /control/mute|ack|calibrate|reset`, `WS /ws`, `GET /video` chỉ mở khi có đủ `--serve-video` & `--i-consent`), bảo vệ bằng `DROWSY_API_TOKEN` (so sánh hằng thời gian), giới hạn kích thước/tần suất `POST`, và `CameraWatchdog` tự phục hồi theo backoff.
- Thêm `Dockerfile` (python:3.11-slim, non-root `USER drowsy`, `HEALTHCHECK`), `.dockerignore`, `docker-compose.yml`.
- Thêm `packaging/drowsy.spec` (PyInstaller one-folder + chế độ `--onnx-only`), `scripts/build_exe.py`, và `packaging/drowsy.service` (systemd unit cho Linux/Raspberry Pi).
- Thêm `docs/deploy_edge.md` và `docs/RELEASE_CHECKLIST.md`; cập nhật `drowsy/__init__.py` (`__version__ = "1.0.0"`), lời tuyên bố an toàn & bản đồ tài liệu trong `README.md`, `configs/default.yaml`.
- Thêm 4 file kiểm thử mới (`test_service_api.py`, `test_watchdog.py`, `test_docker_files.py`, `test_packaging_static.py`) và đóng gói `drowsy-detector.zip` sạch.

## Giai đoạn 9 - Hiệu năng và suy luận nhẹ: ONNX, làm mượt, bỏ khung thích nghi, profiling
- Tách `drowsy/detectors/yolo_common.py` dùng chung giữa `YoloDetector` và `OnnxDetector` (giữ nguyên hành vi YOLO cũ).
- Thêm `drowsy/detectors/onnx_backend.py` & `OnnxCfg`: tiền xử lý letterbox, giải mã tensor YOLOv8 + NMS thuần NumPy, suy luận qua `onnxruntime` (không cần torch/ultralytics), hỗ trợ `--backend onnx`.
- Thêm `scripts/export_model.py`: bọc `YOLO.export()` sang `onnx`/`openvino`/`tflite`/`engine`, ghi metadata `<model>.json` và kiểm tra tương đương hộp.
- Thêm `drowsy/smoothing.py` (`BoxSmoother`: EMA / Kalman + bỏ phiếu nhãn), `drowsy/scheduler.py` (`AdaptiveScheduler`: bỏ khung thích nghi khi quá tải, không bỏ lúc `WARNING`/`DANGER`, xử lý `obs.stale` an toàn trong `monitor.py`).
- Thêm `drowsy/profiler.py` (`StageProfiler`, chi phí = 0 khi tắt, cờ `--profile-perf`), `scripts/benchmark.py` (`--min-fps`) và `requirements-edge.txt`.
- Thêm 6 file kiểm thử mới (`test_yolo_common.py`, `test_onnx_postprocess.py`, `test_smoothing.py`, `test_scheduler.py`, `test_profiler.py`, `test_export_cli.py`).
- Cập nhật `configs/default.yaml` và `README.md`.

## Giai đoạn 8 - Ghi clip sự kiện, tiếng Việt có dấu, gợi ý nghỉ ngơi, kênh thông báo
- Thêm `drowsy/clip_recorder.py` & `ClipCfg`: bộ đệm vòng `pre_s`/`post_s` ghi clip `DANGER` ở luồng nền (bắt buộc đồng thời `--save-clips` và `--i-consent`), tùy chọn `--clip-blur-face`, dọn clip theo ngày/dung lượng, sidecar JSON không PII, lỗi writer không làm sập app.
- Thêm `drowsy/i18n.py` (bảng chuỗi `vi`/`en` đầy đủ) và `drowsy/text_render.py` (vẽ tiếng Việt có dấu bằng Pillow trong 1 lượt + fallback tự động `strip_accents` + `cv2.putText`).
- Thêm `drowsy/rest_advisor.py` & `RestCfg`: gợi ý nghỉ ngơi chủ động theo thời gian lái, tần suất ngáp, điểm cao lặp lại; đặt lại sau nghỉ giải lao; nhấn `r` bỏ qua.
- Thêm gói `drowsy/notify/` (`WebhookNotifier`, `TelegramNotifier` đọc token từ biến môi trường và tự che token khỏi log, `MqttNotifier` & `GpioNotifier` tùy chọn) cùng `NotifyManager` (`dedupe_s`, `max_per_hour`, `--notify-dry-run`) và `requirements-notify.txt`.
- Thêm 5 file kiểm thử mới (`test_clip_recorder.py`, `test_text_render.py`, `test_i18n.py`, `test_rest_advisor.py`, `test_notify.py`).
- Cập nhật `configs/default.yaml`, `README.md`, `.gitignore`.

## Giai đoạn 7 - Chất lượng đo lường: đường cong, regression/CI, báo cáo theo điều kiện, theo dõi thí nghiệm
- Mở rộng `scripts/evaluate_events.py`:
  - Đường cong FROC (FP/giờ – Recall) và PR (`--curves --param ... --grid a:b:n`), tính diện tích hình thang, đề xuất điểm làm việc theo `--max-fp-per-hour`, xuất CSV và HTML SVG tự chứa.
  - Báo cáo theo điều kiện (`--by-condition conditions.csv --min-events 5`), tô màu ô yếu nhất và cảnh báo mẫu ít; cập nhật `collect_data.py` hỗ trợ `--condition` và phím `5..8`.
- Thêm bộ regression & CI: `scripts/make_synthetic_logs.py`, `tests/regression/{data/,manifest.yaml,baseline.json}`, `scripts/run_regression.py` (chặn `--update-baseline` trong CI), và `.github/workflows/ci.yml` (Python 3.10 & 3.11 chỉ cài `numpy`, `opencv-python-headless`, `PyYAML`).
- Thêm đánh số phiên bản dữ liệu & theo dõi thí nghiệm: `scripts/dataset_manifest.py` (`MANIFEST.json`, `drowsy_v{N}_{YYYYmmdd}`, `dataset_hash`), tích hợp tự động vào `split_dataset.py`; nâng cấp `train.py` (`--tracker none|tensorboard|wandb`, ghi `run_info.json` & `models/best.json`), `tune_threshold.py` và `YoloDetector`.
- Thêm 5 file kiểm thử mới (`test_curves.py`, `test_regression_runner.py`, `test_by_condition.py`, `test_dataset_manifest.py`, `test_run_info.py`).
- Cập nhật `configs/default.yaml` và `README.md`.

## Giai đoạn 6 - Độ bền theo điều kiện: ban đêm/hồng ngoại, kính, chọn tài xế, hiệu chỉnh thích nghi
- Thêm `drowsy/lighting.py` & `LightingCfg`: nhận diện `DAY`/`LOW`/`IR` có hysteresis, tiền xử lý CLAHE, và ghi đè ngưỡng tạm thời (mặc định tắt).
- Thêm `drowsy/eyewear.py`, `EyewearCfg`, và `EXTENDED_CLASS_NAMES` (7 lớp trong `constants.py`, giữ nguyên 5 lớp cũ `CLASS_NAMES`): phát hiện kính râm heuristic (MediaPipe) hoặc theo lớp model (YOLO); vô hiệu hóa tín hiệu mắt khi `sunglasses` ổn định, giữ gật gù/ngáp, thêm `EYES_OCCLUDED_SUNGLASSES` và `EYES_NOT_MONITORED`. Hỗ trợ `--classes extended` trong `scripts/split_dataset.py`.
- Thêm `drowsy/driver_select.py` & `DriverSelectCfg`: chọn đúng khuôn mặt tài xế theo ROI, diện tích, bám dính IoU và giữ `switch_hold_s`; tích hợp vào `MediaPipeDetector`, `YoloDetector` và vẽ hành khách bằng viền xám mờ.
- Thêm `drowsy/adaptive.py` & `AdaptiveCfg`: hiệu chỉnh thích nghi chậm khi `OK`, chặn học lúc cảnh báo và giới hạn độ trôi `max_drift` (mặc định tắt).
- Thêm 5 file kiểm thử mới (`test_lighting.py`, `test_eyewear.py`, `test_driver_select.py`, `test_adaptive.py`, `test_split_extended.py`).
- Cập nhật `configs/default.yaml` và `README.md`.

## Giai đoạn 5 - Dấu hiệu bổ sung và điểm buồn ngủ tổng hợp
- Thêm `drowsy/frame_quality.py`: đo nhanh `brightness`, `contrast`, `sharpness` trên khung hình thu nhỏ.
- Thêm `drowsy/scoring.py` và `ScoreCfg`: tính điểm buồn ngủ tổng hợp 0–100 (chuẩn hóa từng đoạn, chuẩn hóa lại trọng số khi thiếu mắt, EMA, sàn cấp tính `>= 85`, hỗ trợ nạp trọng số logistic JSON không cần sklearn ở runtime) với 3 chế độ `rules` (mặc định) / `score` / `hybrid`.
- Nâng cấp `drowsy/monitor.py`: phân loại chớp mắt nhanh/chậm/dài (`SLOW_BLINK`), phân loại nguyên nhân mất mặt/che khuất (`OcclusionStatus`: `CAMERA_BLOCKED`, `FACE_TURNED_AWAY`, `FACE_LOST`, `MOUTH_OCCLUDED`) với reason `NO_FACE:<LOẠI>` giữ tiền tố tương thích.
- Cập nhật `drowsy/session.py`, `drowsy/app.py`, `dashboard/streamlit_app.py`, `drowsy/report.py`: điền `frame_brightness`/`frame_contrast`, hiển thị `Score` & `SlowBlinks`, mở rộng cột log CSV ở cuối (`slow_blinks,blink_dur_mean,occlusion,score`).
- Thêm `scripts/train_score_model.py` và `requirements-ml.txt` (tùy chọn sklearn): chia nhóm theo video, so sánh với baseline luật, xuất `models/score_weights.json`.
- Thêm 5 file kiểm thử mới (`test_blink_classes.py`, `test_occlusion.py`, `test_frame_quality.py`, `test_scoring.py`, `test_train_score_model.py`).
- Cập nhật `configs/default.yaml` và `README.md`.

## Giai đoạn 4 - Dashboard Streamlit, hồ sơ người dùng, báo cáo, cảnh báo thông minh
- Thêm `drowsy/session.py`: tách lớp `DetectionSession` và `FrameResult` dùng chung giữa CLI (`drowsy/app.py`) và Dashboard; bổ sung giám sát sức khỏe hệ thống (`SYSTEM FAULT: NO_FRAME` và `LOW_FPS`).
- Thêm `drowsy/profiles.py`: quản lý hồ sơ tài xế `profiles/<tên>.yaml` (list/load/save/delete), kiểm tra tên an toàn chặn path traversal; hỗ trợ CLI `--profile`.
- Thêm `drowsy/report.py`: ghi báo cáo chuyến đi `reports/<session>.json` (chỉ số liệu, không lưu ảnh/video) và xuất báo cáo HTML tự chứa có biểu đồ SVG.
- Nâng cấp `drowsy/alert.py` và `AlertCfg`: cảnh báo 3 bậc (WARNING / DANGER / ESCALATED + TTS tùy chọn), giới hạn `max_alerts_per_10min` cho WARNING, phím `a` tạm dừng âm `ack_pause_s` (DANGER mới phá tạm dừng), và âm báo riêng cho `SYSTEM FAULT`.
- Thêm `dashboard/streamlit_app.py` và `requirements-dashboard.txt`: giao diện tiếng Việt trực quan gồm tab Giám sát trực tiếp (video, banner màu, bảng chỉ số, biểu đồ cuộn) và tab Báo cáo.
- Thêm 5 file kiểm thử mới (`test_profiles.py`, `test_report.py`, `test_alert.py`, `test_session.py`, `test_dashboard_import.py`), nâng cấp `tests/run_all.py` hỗ trợ báo riêng `SKIP`.
- Cập nhật `configs/default.yaml`, `README.md` và đóng gói `drowsy-detector.zip`.

## Giai đoạn 3 - Công cụ thu thập dữ liệu và pseudo-label
- Thêm `CollectCfg` trong `drowsy/config.py` cho toàn bộ tham số thu dữ liệu, lọc khung trùng và active learning.
- Thêm `scripts/collect_data.py` với 3 chế độ (bắt buộc cờ `--i-consent`):
  - `--mode capture`: thu webcam/video kèm pseudo-label 5 lớp từ MediaPipe, lọc khung trùng, tùy chọn `--blur-background`, gắn nhãn khoảng phiên `sessions_<session>.csv`.
  - `--mode uncertain`: active learning chọn khung có độ tin cậy lưng chừng, xung đột `eye_open`/`eye_closed`, hoặc bất đồng YOLO–MediaPipe, giới hạn `--max-per-minute` và ghi `manifest_<session>.csv`.
  - `--mode falsealarm`: dùng `evaluate_events` trích các khung thuộc đoạn báo nhầm (FP) vào `datasets/raw/hard_negatives/`.
- Thêm `scripts/review_labels.py`: duyệt ảnh bằng OpenCV, chọn box bằng chuột, đổi lớp (`1..5`), lưu (`s`), xóa có xác nhận (`d` x2).
- Thêm `tests/test_collect_data.py` (8 test gồm test tích hợp đầu cuối với `split_dataset.py`).
- Cập nhật `configs/default.yaml` và `README.md` (mục "Quy trình thu dữ liệu").

## Giai đoạn 2 - Tư thế đầu: gật gù và mất tập trung
- Thêm `drowsy/head_pose.py`: ước lượng `(pitch, yaw, roll)` bằng `cv2.solvePnP` từ 6 điểm mốc khuôn mặt chuẩn, chuẩn hóa góc về `[-90, 90]` chống nhảy `±180`, và `AngleSmoother` (EMA).
- Mở rộng `Observation` (`head_pitch`, `head_yaw`, `head_roll`), `MediaPipeCfg` (`head_pose_alpha`, `pitch0`, `yaw0`), `TemporalCfg` (các ngưỡng `nod_*`, `head_down_*`, `distract_*`, `head_gap_tol_s`), và `State` (`nod_count`, `head_down_s`, `distracted_s`).
- Cập nhật `MediaPipeDetector` để tính & làm mượt góc đầu; cập nhật `Calibrator` để đo góc trung tính `pitch0`, `yaw0`.
- Cập nhật `DrowsinessMonitor`: phát hiện gật gù (`HEAD_NOD` — WARNING/DANGER) và mất tập trung (`DISTRACTED` — WARNING) theo góc tương đối, độc lập với trạng thái mắt.
- Cập nhật overlay trong `drowsy/app.py` (hiển thị `Head P/Y/R` và số lần gật) và log CSV (thêm cột `pitch,yaw` ở cuối hàng); mở rộng `scripts/evaluate_events.py` hỗ trợ nhãn `nod` và `distract`.
- Thêm `tests/test_head_pose.py` (6 test) và bổ sung 6 test tư thế đầu trong `tests/test_monitor.py`.
- Cập nhật `configs/default.yaml` và `README.md`.

## Giai đoạn 1 - Công cụ đánh giá theo sự kiện
- Thêm `tests/run_all.py`: chạy toàn bộ `tests/test_*.py` qua subprocess, in PASS/FAIL theo file và tổng kết.
- Mở rộng log CSV trong `drowsy/app.py`:
  - Thêm cột `reasons` (nối bằng `|`) ở cuối mỗi dòng, giữ nguyên thứ tự và tên các cột cũ.
  - Chuẩn hóa cột `eyes_closed` và `mouth_open` thành `1`, `0` hoặc rỗng (`""` khi `None`).
- Thêm `scripts/evaluate_events.py`:
  - Trích sự kiện cảnh báo dự đoán (`--min-level`, `--merge-gap`) và ghép tham lam 1-1 theo thời gian với nhãn thật (`--tolerance`).
  - Tính TP/FP/FN, Precision, Recall, F1, độ trễ phát hiện (mean/median/p90), báo nhầm mỗi giờ (FP/h) và tách theo từng loại sự kiện (`drowsy`, `yawn`, `microsleep`).
  - Hỗ trợ xuất JSON (`--out`), HTML tự chứa có timeline SVG (`--out-html`), quét lưới ngưỡng bằng `replay()` không gọi lại model (`--sweep`, `--max-fp-per-hour`), và so sánh hai log (`--compare`).
- Thêm bộ dữ liệu mẫu giả lập `tests/fixtures/log_example.csv`, `tests/fixtures/labels_example.csv` và 12 test tự động trong `tests/test_evaluate_events.py`.
- Cập nhật `README.md` (thêm mục "Đánh giá mô hình" và "Quyết định thiết kế") và `configs/default.yaml`.
