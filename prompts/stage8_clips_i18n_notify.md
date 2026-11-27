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
# GIAI ĐOẠN 8 - Ghi clip sự kiện, tiếng Việt có dấu, gợi ý nghỉ ngơi, kênh thông báo
==================================================================
Mục tiêu: xem lại sự kiện nguy hiểm, giao diện tiếng Việt đầy đủ, nhắc nghỉ chủ động và đẩy cảnh báo ra thiết bị/dịch vụ khác.
Điều kiện bắt đầu: `python tests/run_all.py` PASS (kết quả Giai đoạn 7).

## 8.1 Ghi clip sự kiện: drowsy/clip_recorder.py
- Bộ đệm vòng giữ `pre_s` (mặc định 5) giây gần nhất (thu nhỏ khung, JPEG nén nếu cần, giới hạn bộ nhớ `max_buffer_mb`).
  Khi lên DANGER (tối đa 1 clip mỗi `clip_cooldown_s`=60) ghi tiếp `post_s` (5) giây rồi xuất mp4 vào `clips/<session>/<ts>_<reasons>.mp4`
  kèm sidecar JSON (thời điểm, reasons, State, băm cấu hình; KHÔNG chứa thông tin cá nhân).
- BẮT BUỘC `--save-clips` VÀ `--i-consent`; thiếu một trong hai thì không bật và in lý do. In rõ thư mục lưu khi bật.
- `--clip-blur-face` làm mờ vùng mặt (dùng box face của Observation, có lề); `--clip-retention-days` (dọn clip cũ khi khởi động) và `--clip-max-gb`.
- Ghi video chạy ở luồng riêng, không chặn vòng suy luận; lỗi ghi (đầy đĩa, codec) chỉ log cảnh báo, KHÔNG làm sập app (quy tắc 8).
- Tiêm "writer" giả và đồng hồ giả để test, không ghi file thật trong test.

## 8.2 Tiếng Việt có dấu: drowsy/text_render.py + drowsy/i18n.py
- Vẽ chữ bằng Pillow (một lượt PIL cho mọi dòng chữ mỗi khung, cache theo nội dung để không chậm). Tìm font: `ui.font_path` rồi các font hệ thống
  thường gặp (DejaVuSans, Arial, Noto Sans, Segoe UI). Không có Pillow/font -> TỰ ĐỘNG bỏ dấu (hàm `strip_accents`) và dùng cv2.putText; không lỗi.
- i18n: bảng chuỗi vi/en cho nhãn mức cảnh báo, các reason (EYES_CLOSED, PERCLOS, YAWNING, BLINK_RATE, SLOW_BLINK, HEAD_NOD, DISTRACTED,
  NO_FACE:*, CAMERA_BLOCKED, SYSTEM FAULT, ...), nút/hướng dẫn phím. `ui.language: vi|en` (mặc định en để giữ hành vi cũ); dashboard dùng chung bảng chuỗi.

## 8.3 Gợi ý nghỉ ngơi: drowsy/rest_advisor.py
- Theo dõi thời gian lái liên tục (tính từ lúc bắt đầu phiên; nghỉ >= `break_reset_min` thì đặt lại, đo bằng thời gian phiên bị dừng
  hoặc không thấy mặt kéo dài). Gợi ý khi: lái >= `suggest_after_min` (120), hoặc số ngáp trong `rest_yawn_window_min` (10) >= `rest_yawn_count` (3),
  hoặc score cao lặp lại (`rest_score_events` lần trong 30 phút nếu Giai đoạn 5 bật). Mỗi lần gợi ý có cooldown `rest_cooldown_min` (20).
- Thông điệp vi/en, hiển thị banner riêng (không phải mức cảnh báo, không bíp dồn dập) và TTS tùy chọn qua cơ chế đã có; phím `r` bỏ qua gợi ý.
- Hàm thuần nhận "đồng hồ" để test, không phụ thuộc thời gian thật.

## 8.4 Kênh thông báo: drowsy/notify/
- `Notifier` (base): `send(event: dict)` không chặn; hàng đợi + luồng nền, timeout, retry với backoff (giới hạn số lần), không bao giờ ném ngoại lệ ra vòng chính.
- Cài đặt: `WebhookNotifier` (urllib, POST JSON), `TelegramNotifier` (token từ biến môi trường `DROWSY_TELEGRAM_TOKEN`, chat id từ biến môi trường),
  `MqttNotifier` (paho-mqtt tùy chọn), `GpioNotifier` (gpiozero tùy chọn, mẫu còi/LED; mô phỏng khi không phải Raspberry Pi).
- `NotifyCfg`: danh sách kênh bật/tắt, mức tối thiểu (WARNING/DANGER), `dedupe_s` chống trùng, `max_per_hour`. Payload chỉ gồm: thời điểm, level, reasons, score,
  id thiết bị/tài xế TÙY CHỌN (do người dùng đặt); KHÔNG kèm ảnh/clip (trừ khi cờ riêng `--notify-attach-clip` được bật tường minh — nếu chưa làm được thì
  không cài đặt, ghi vào "Hạn chế").
- `--notify-dry-run` chỉ in payload ra màn hình. Bí mật không bao giờ xuất hiện trong log/YAML/báo cáo.

## 8.5 Test bắt buộc
tests/test_clip_recorder.py (bộ đệm vòng giữ đúng pre_s; cooldown; hậu kỳ post_s; thiếu consent không bật; làm mờ chỉ ở vùng mặt; dọn theo ngày/dung lượng;
lỗi writer không làm sập); tests/test_text_render.py (strip_accents; fallback khi thiếu font/Pillow; cache; SKIP phần Pillow nếu thiếu);
tests/test_i18n.py (mọi reason hiện có đều có chuỗi vi và en; thiếu khóa -> dùng khóa gốc, không lỗi); tests/test_rest_advisor.py (đủ điều kiện, cooldown,
đặt lại sau nghỉ, bỏ qua bằng phím); tests/test_notify.py (hàng đợi không chặn, retry/backoff với transport giả, dedupe, max_per_hour, dry-run, bí mật không bị lộ
trong chuỗi log, thiếu thư viện tùy chọn -> SKIP/vô hiệu êm). Mọi test cũ PASS.

## 8.6 Tài liệu
README: "Clip sự kiện & quyền riêng tư", "Giao diện tiếng Việt", "Gợi ý nghỉ ngơi", "Thông báo" (ví dụ cấu hình từng kênh, cách đặt biến môi trường, sơ đồ nối GPIO bằng chữ).
CHANGELOG Giai đoạn 8.

## CỔNG NGHIỆM THU GIAI ĐOẠN 8
- [ ] `python tests/run_all.py` PASS toàn bộ.
- [ ] Mặc định: không lưu clip, không gửi thông báo ra ngoài, ngôn ngữ en, hành vi cũ giữ nguyên.
- [ ] Không có đường đi nào lưu video khi thiếu `--save-clips` và `--i-consent`; kiểm bằng test.
- [ ] Tìm trong mã/log/YAML mẫu: không có token hay bí mật nào được ghi cứng.
- [ ] configs/default.yaml, README, CHANGELOG cập nhật.
Nộp báo cáo theo mẫu và DỪNG. Không bắt đầu Giai đoạn 9.
