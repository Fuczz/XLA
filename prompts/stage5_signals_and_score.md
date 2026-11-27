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
# GIAI ĐOẠN 5 - Dấu hiệu bổ sung và điểm buồn ngủ tổng hợp
==================================================================
Mục tiêu: chớp mắt chậm, phân loại nguyên nhân mất mặt/che khuất, điểm buồn ngủ 0-100 (và tùy chọn bộ phân loại học từ log).
Điều kiện bắt đầu: `python tests/run_all.py` PASS (kết quả Giai đoạn 4).

## 5.0 Hạ tầng
Nâng `tests/run_all.py`: nhận diện dòng `SKIP:` trong output, báo riêng PASS/FAIL/SKIP, thoát mã 1 chỉ khi có FAIL.

## 5.1 Chớp mắt chậm (slow blink)
- Mỗi lần nhắm mắt kết thúc, phân loại theo thời lượng (tham số TemporalCfg): chớp nhanh [`blink_min_s`, `fast_blink_max_s`=0.30];
  chớp chậm [`fast_blink_max_s`, `slow_blink_max_s`=1.0]; nhắm dài >= `slow_blink_max_s` (vi ngủ). Giữ nguyên bộ đếm
  `blinks` cũ (0.05-0.5 s) để tương thích.
- Thống kê trong cửa sổ `window_s`: số chớp chậm, thời lượng chớp trung bình. WARNING (reason "SLOW_BLINK") nếu số chớp chậm
  >= `slow_blink_warn_count` (3) hoặc thời lượng trung bình > `blink_dur_warn_s` (0.35) với tối thiểu `blink_dur_min_samples` (5) mẫu.
- `State` thêm `slow_blink_count`, `blink_dur_mean`. Log thêm cột ở cuối.

## 5.2 Phân loại che khuất / mất mặt
- drowsy/frame_quality.py: `compute_frame_stats(frame) -> FrameStats(brightness, contrast, sharpness)` (grayscale mean, std,
  phương sai Laplacian), nhanh (có thể thu nhỏ ảnh trước khi tính).
- `Observation` thêm `frame_brightness`, `frame_contrast` (Optional). Session/app điền; detector không đụng tới.
- Monitor phân loại khi mất mặt >= `no_face_warn_s`:
  CAMERA_BLOCKED (tối/đồng nhất: brightness < `blocked_brightness` hoặc contrast < `blocked_contrast`),
  FACE_TURNED_AWAY (mất mặt ngay sau khi |yaw| gần nhất > `turned_yaw_deg`=50),
  FACE_LOST (còn lại). Thêm MOUTH_OCCLUDED (informational, KHÔNG tăng mức): có mặt + mắt xác định nhưng mouth_open = None
  liên tục >= `mouth_occl_s` (5); khi đó không tính ngáp.
- reason thay cho "NO_FACE" chung: giữ "NO_FACE" làm tiền tố tương thích (vd "NO_FACE:CAMERA_BLOCKED") hoặc thêm trường
  `State.occlusion` (enum). Chọn một cách, ghi vào README, và đảm bảo evaluate_events/report cũ vẫn đọc được.

## 5.3 Điểm tổng hợp: drowsy/scoring.py
- `DrowsinessScorer.update(state_features) -> score 0-100`: mỗi đặc trưng (PERCLOS, closed_s, chớp chậm, ngáp, gật, tốc độ chớp
  bất thường, thời lượng chớp) chuẩn hóa tuyến tính từng đoạn về [0,1] (ngưỡng warn -> 0.5, danger -> 1.0), cộng có trọng số trong
  config (`ScoreCfg.weights`, tổng chuẩn hóa), làm mượt EMA (`alpha`), thêm "sàn cấp tính": closed_s >= danger -> score >= 85.
- Khi một nhóm đặc trưng không khả dụng (vd mắt không tin cậy) chuẩn hóa lại trọng số trên phần còn lại.
- `ScoreCfg.decision_mode`: `rules` (mặc định, hành vi cũ), `score` (Level theo ngưỡng `score_warn`=40, `score_danger`=70 + hysteresis),
  `hybrid` (lấy max của hai cách). `State.score` luôn được tính; overlay và log (cột `score`) hiển thị.
- Dashboard/report hiển thị score nếu có (thay đổi nhỏ, không phá giao diện).

## 5.4 Bộ phân loại học từ log (TÙY CHỌN, sklearn)
- scripts/train_score_model.py: đầu vào các log CSV + file nhãn sự kiện; tạo mẫu theo cửa sổ trượt (đặc trưng: PERCLOS, closed_s max,
  số ngáp, số gật, slow blink, blink rate, mean blink dur; nhãn = có sự kiện drowsy trong cửa sổ kế tiếp `horizon_s`).
- Huấn luyện LogisticRegression (mặc định) hoặc GradientBoosting (`--model gbdt`); chia train/val/test THEO NHÓM (video/người);
  in precision/recall, ROC-AUC và so sánh với baseline luật bằng hàm của evaluate_events.
- Xuất trọng số logistic ra JSON (`models/score_weights.json`) để runtime KHÔNG cần sklearn; ScoreCfg có `learned_weights_path`.
- Cảnh báo trong README: dữ liệu ít sẽ overfit; chỉ bật `decision_mode: score|hybrid` khi vượt baseline trên test theo FP/giờ và recall.

## 5.5 Test bắt buộc
tests/test_blink_classes.py (chớp nhanh/chậm/dài đúng ngưỡng biên; trung bình thời lượng; warn đúng; chớp bình thường không báo);
tests/test_occlusion.py (camera tối -> CAMERA_BLOCKED; quay ngang rồi mất mặt -> FACE_TURNED_AWAY; mất mặt thường -> FACE_LOST;
MOUTH_OCCLUDED không tăng mức và không đếm ngáp); tests/test_frame_quality.py (ảnh đen, ảnh nhiễu, ảnh mờ);
tests/test_scoring.py (đơn điệu theo từng đặc trưng; sàn cấp tính; chuẩn hóa lại trọng số; EMA; decision_mode rules cho cùng Level
như trước trên chuỗi mô phỏng của test_monitor); tests/test_train_score_model.py (dữ liệu tổng hợp tách được -> AUC cao; xuất JSON
nạp lại cho cùng điểm; SKIP nếu thiếu sklearn). Mọi test cũ vẫn PASS.

## 5.6 Tài liệu
README: mục "Điểm buồn ngủ & chế độ quyết định", "Phân loại mất mặt", "Chớp mắt chậm". CHANGELOG thêm Giai đoạn 5.

## CỔNG NGHIỆM THU GIAI ĐOẠN 5
- [ ] `python tests/run_all.py` PASS toàn bộ (SKIP chỉ khi thiếu sklearn).
- [ ] Mặc định `decision_mode: rules` cho kết quả level giống hệt trước giai đoạn này trên các chuỗi mô phỏng cũ.
- [ ] Log CSV cũ vẫn đọc được; cột mới ở cuối; evaluate_events chạy được trên log cũ và mới.
- [ ] Runtime chạy bình thường khi không cài sklearn.
- [ ] configs/default.yaml, README, CHANGELOG cập nhật.
Nộp báo cáo theo mẫu và DỪNG. Không bắt đầu Giai đoạn 6.
