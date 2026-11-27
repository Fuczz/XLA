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
# GIAI ĐOẠN 7 - Chất lượng đo lường: đường cong, regression/CI, báo cáo theo điều kiện, theo dõi thí nghiệm
==================================================================
Mục tiêu: mọi thay đổi ngưỡng/model đều được đo, so sánh và chặn khi làm giảm chất lượng.
Điều kiện bắt đầu: `python tests/run_all.py` PASS (kết quả Giai đoạn 6).

## 7.1 Đường cong ROC/PR mức sự kiện (mở rộng evaluate_events)
- `--curves --param warn_closed_s|perclos_warn|yawn_min_s|score_warn ...` (một tham số quét trên lưới `--grid a:b:n`): với mỗi giá trị chạy `replay`,
  tính (FP/giờ, recall) và (recall, precision). Xuất CSV, SVG/HTML tự chứa (không CDN) cho đường FROC (FP/giờ - recall) và PR, kèm diện tích
  dưới đường (trapezoid) và điểm làm việc đề xuất thỏa `--max-fp-per-hour`.
- Hàm thuần import được (không dính CLI) để test.

## 7.2 Bộ regression + CI
- scripts/make_synthetic_logs.py: sinh log + nhãn xác định (seed cố định) cho các kịch bản: chớp bình thường, nhắm mắt dài, ngáp, nói chuyện,
  gật gù, nhìn ngang, mất mặt, ánh sáng tối. Ghi vào tests/regression/data/.
- tests/regression/manifest.yaml liệt kê (log, nhãn, chỉ số kỳ vọng và dung sai: F1 tối thiểu, FP/giờ tối đa, độ trễ tối đa) và
  tests/regression/baseline.json (chỉ số đã chốt).
- scripts/run_regression.py: replay từng log với cấu hình HIỆN TẠI (hoặc `--config`), so với baseline; in bảng khác biệt; thoát mã 1 nếu
  vượt dung sai. `--update-baseline` chỉ chạy khi người dùng gõ tường minh và in cảnh báo; CẤM tự cập nhật trong CI.
- .github/workflows/ci.yml: Python 3.10 & 3.11, chỉ cài numpy/opencv-python-headless/PyYAML (không cài mediapipe/ultralytics),
  chạy `python tests/run_all.py` và `python scripts/run_regression.py`. Test cần thư viện nặng phải SKIP êm.
- tests/test_regression_runner.py: nhồi một baseline cố tình khắt khe -> runner phải báo FAIL; baseline hiện tại -> PASS.

## 7.3 Báo cáo theo điều kiện (công bằng/độ bền)
- File `conditions.csv` (`start_s,end_s,condition`; condition tự do, ví dụ normal|night|glasses|sunglasses|angle|talking) đi kèm video.
  `evaluate_events --by-condition conditions.csv` tách chỉ số theo từng điều kiện (sự kiện thuộc điều kiện theo thời điểm bắt đầu), in bảng và
  HTML tô màu ô yếu nhất, nêu rõ khi mẫu quá ít (< `--min-events`, mặc định 5) để không kết luận sai.
- collect_data `--mode capture` cho phép gắn `--condition` mặc định và phím đổi điều kiện, ghi vào sessions/conditions.csv.

## 7.4 Theo dõi thí nghiệm và đánh số phiên bản dữ liệu
- scripts/dataset_manifest.py: tính MANIFEST.json cho datasets/drowsy (danh sách tệp, kích thước, băm nội dung nhãn, thống kê lớp theo tập, seed,
  tỉ lệ, băm tổng `dataset_hash`); tên phiên bản `drowsy_v{N}_{YYYYmmdd}`; split_dataset.py tự ghi manifest sau khi chia.
- train.py: `--tracker none|tensorboard|wandb` (tùy chọn, lazy import; không có thì cảnh báo và chạy tiếp), ghi `run_info.json` (git commit hoặc "unknown",
  dataset_hash, tham số, phiên bản ultralytics/torch, chỉ số val/test) vào thư mục run và cạnh `models/best.json`.
  tune_threshold.py ghi ngưỡng đã chọn và `dataset_hash` vào cùng `best.json`.
- Khi chạy `python -m drowsy --backend yolo`, đọc `models/best.json` (nếu có) và in phiên bản model/dữ liệu lúc khởi động.

## 7.5 Test bắt buộc
tests/test_curves.py (đơn điệu hợp lý, diện tích tính đúng trên ví dụ tay, điểm làm việc đúng ràng buộc);
tests/test_regression_runner.py (như trên); tests/test_by_condition.py (tách đúng theo điều kiện, cảnh báo mẫu ít, điều kiện không có sự kiện);
tests/test_dataset_manifest.py (xác định/đúng seed -> cùng băm; đổi một nhãn -> băm đổi; thêm tệp -> đổi); tests/test_run_info.py (tạo run_info,
thiếu git vẫn chạy, thiếu wandb chỉ cảnh báo). Mọi test cũ PASS.

## 7.6 Tài liệu
README: "Quy trình đánh giá đầy đủ" (log -> evaluate -> curves -> by-condition -> regression -> cập nhật baseline có chủ đích), cách xem TensorBoard/W&B,
đặt tên phiên bản dữ liệu/model. CHANGELOG Giai đoạn 7.

## CỔNG NGHIỆM THU GIAI ĐOẠN 7
- [ ] `python tests/run_all.py` PASS và `python scripts/run_regression.py` thoát mã 0 trên cấu hình mặc định.
- [ ] Đổi thử `warn_closed_s` thành giá trị rất thấp -> regression FAIL (bằng chứng trong báo cáo).
- [ ] CI chạy được trong môi trường chỉ có numpy/opencv-headless/PyYAML (mô phỏng bằng venv sạch nếu có thể, nếu không ghi là chưa kiểm chứng).
- [ ] configs/default.yaml, README, CHANGELOG cập nhật.
Nộp báo cáo theo mẫu và DỪNG. Không bắt đầu Giai đoạn 8.
