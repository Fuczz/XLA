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
# GIAI ĐOẠN 6 - Độ bền theo điều kiện: ban đêm/hồng ngoại, kính, chọn tài xế, hiệu chỉnh thích nghi
==================================================================
Mục tiêu: giữ chất lượng khi ánh sáng yếu, đeo kính/kính râm, có hành khách, và khi người lái thay đổi theo thời gian.
Điều kiện bắt đầu: `python tests/run_all.py` PASS (kết quả Giai đoạn 5).

## 6.1 Ánh sáng / hồng ngoại: drowsy/lighting.py
- Ước lượng độ sáng ổn định (median kênh V hoặc xám, thu nhỏ ảnh cho nhanh) và nhận diện camera IR (kênh B,G,R gần như bằng nhau
  -> `IR`). `LightingMode`: DAY / LOW / IR, chuyển chế độ có hysteresis (cần ổn định `mode_hold_s` giây) để không nhấp nháy.
- Tiền xử lý CLAHE trên kênh L (hoặc xám) khi LOW/IR trước khi đưa vào detector; tham số trong `LightingCfg`
  (`clip_limit`, `tile_grid`, `low_threshold`...).
- Ghi đè ngưỡng theo chế độ (`LightingCfg.overrides`: ví dụ offset cho `ear_thresh`, offset cho `yolo.conf`); không sửa trực tiếp
  cấu hình gốc (áp dụng bản "hiệu lực" tạm thời, trả lại khi đổi chế độ). Overlay hiển thị chế độ. Mặc định tắt (`enabled: false`).

## 6.2 Kính và kính râm
- constants.py: thêm `EXTENDED_CLASS_NAMES = CLASS_NAMES + ["glasses", "sunglasses"]` (KHÔNG đổi `CLASS_NAMES`, để model cũ vẫn dùng được).
  `split_dataset.py --classes extended` và collect_data/review_labels hỗ trợ bộ lớp mở rộng.
- `Observation` thêm `eyewear` ("none" | "glasses" | "sunglasses" | None) và `eyes_reliable` (bool, mặc định True).
  YoloDetector suy ra từ lớp glasses/sunglasses nếu model có (đọc `model.names`, không giả định). MediaPipeDetector dùng heuristic
  `detect_sunglasses(frame, eye_boxes)` (độ sáng/độ biến thiên vùng mắt so với vùng má cùng khuôn mặt) với ngưỡng trong config.
- Khi `sunglasses` ổn định >= `eyewear_hold_s` (3): `eyes_reliable=False`. Monitor bỏ qua tín hiệu dựa vào mắt (EYES_CLOSED, PERCLOS,
  chớp, chớp chậm) nhưng GIỮ tín hiệu đầu/miệng/ngáp; thêm reason informational "EYES_OCCLUDED_SUNGLASSES" và `State.eyes_reliable`.
  Scorer (Giai đoạn 5) chuẩn hóa lại trọng số. Kính thường (glasses) KHÔNG làm mất độ tin cậy.
- An toàn: nếu mắt không tin cậy kéo dài mà cũng không có dấu hiệu đầu/miệng, hiển thị cảnh báo hệ thống nhẹ "EYES_NOT_MONITORED"
  (không im lặng).

## 6.3 Chọn đúng tài xế: drowsy/driver_select.py
- `DriverSelector.select(faces, frame_shape, t) -> index | None`: ưu tiên mặt nằm trong `driver_roi` (chuẩn hóa [x1,y1,x2,y2], mặc định
  toàn khung), rồi diện tích lớn nhất; "dính" tài xế cũ theo IoU và chỉ đổi khi ứng viên khác tốt hơn liên tục >= `switch_hold_s` (2.0).
- MediaPipe: `max_num_faces` cấu hình được (mặc định 1 -> hành vi cũ); YOLO: dùng selector thay cho "mặt lớn nhất" (kết quả cũ khi chỉ 1 mặt).
- Overlay vẽ mặt tài xế khác với mặt khác (mờ/viền xám). Monitor chỉ nhận Observation của tài xế.

## 6.4 Hiệu chỉnh thích nghi: drowsy/adaptive.py
- `AdaptiveBaseline`: cập nhật chậm khi Level == OK, mắt mở ổn định, mặt nhìn thẳng (|yaw| nhỏ): EMA của EAR mắt-mở (mediapipe) để nới/siết
  `ear_thresh`; với YOLO điều chỉnh ngưỡng `eye_closed`/`yawn` dựa trên phân bố conf thu được lúc trạng thái bình thường (vd p95 + biên).
- Ràng buộc an toàn: không học khi WARNING/DANGER hoặc `eyes_reliable=False`; chặn trôi (`max_drift` quanh giá trị hiệu chỉnh gốc, ngưỡng
  min/max tuyệt đối); có `learn_s` khởi động; lệnh reset; ghi giá trị học được vào hồ sơ người dùng khi lưu (Giai đoạn 4). Mặc định tắt.

## 6.5 Test bắt buộc
tests/test_lighting.py (ảnh tối -> LOW; ảnh xám 3 kênh bằng nhau -> IR; hysteresis; CLAHE tăng tương phản; override áp dụng và hoàn trả);
tests/test_eyewear.py (kính râm giả lập -> eyes_reliable False sau hold; kính thường không đổi; monitor không báo EYES_CLOSED khi mắt
không tin cậy nhưng vẫn báo gật gù/ngáp; EYES_NOT_MONITORED xuất hiện đúng lúc); tests/test_driver_select.py (ROI; mặt lớn nhất; dính theo
IoU; chuyển sau hold; một mặt cho kết quả y hệt cũ); tests/test_adaptive.py (học khi OK; không học khi cảnh báo; chặn trôi; reset);
tests/test_split_extended.py (split với bộ lớp mở rộng sinh data.yaml 7 lớp). Mọi test cũ PASS.

## 6.6 Tài liệu
README: "Điều kiện ánh sáng", "Kính & kính râm" (kèm cách thu dữ liệu), "Chọn tài xế", "Hiệu chỉnh thích nghi" và hạn chế. CHANGELOG Giai đoạn 6.

## CỔNG NGHIỆM THU GIAI ĐOẠN 6
- [ ] `python tests/run_all.py` PASS toàn bộ.
- [ ] Mọi tính năng mới mặc định tắt/tương đương cũ; level trên chuỗi mô phỏng cũ không đổi.
- [ ] Model YOLO 5 lớp cũ vẫn chạy (không phụ thuộc lớp glasses/sunglasses).
- [ ] Có test chứng minh adaptive không học khi đang cảnh báo và không trôi quá `max_drift`.
- [ ] configs/default.yaml, README, CHANGELOG cập nhật.
Nộp báo cáo theo mẫu và DỪNG. Không bắt đầu Giai đoạn 7.
