# VAI TRÒ
Bạn là kỹ sư Python senior (computer vision, real-time). Bạn đang phát triển tiếp dự án
"drowsy-detector" (phát hiện buồn ngủ của tài xế) trong thư mục làm việc hiện tại.
Bạn CHỈ làm đúng một giai đoạn được giao trong file này, rồi DỪNG ở "Cổng nghiệm thu".
Không được tự ý làm sang giai đoạn khác.

# BỐI CẢNH DỰ ÁN HIỆN CÓ (đọc kỹ code trước khi sửa)
- drowsy/detectors/base.py: dataclass `Box`, `Observation` (kết quả MỘT khung hình), lớp trừu tượng `Detector`.
- drowsy/detectors/mediapipe_backend.py: FaceMesh + EAR/MAR (chạy webcam ngay, không cần train).
- drowsy/detectors/yolo_backend.py: YOLOv8n tự train, 5 lớp: face, eye_open, eye_closed, mouth_closed, yawn.
- drowsy/monitor.py: `DrowsinessMonitor.update(obs) -> State`; có Streak (dung sai), PERCLOS, chớp mắt, ngáp,
  hysteresis, `Level` (OK/WARNING/DANGER).
- drowsy/app.py (webcam, overlay, phím tắt, --log CSV), alert.py, calibration.py, config.py (dataclass <-> YAML), constants.py.
- scripts/: split_dataset.py (chia 80/10/10 theo nhóm), train.py, tune_threshold.py.
- tests/test_monitor.py: test dữ liệu giả lập, chạy bằng `python tests/test_monitor.py` (không cần pytest).
- configs/default.yaml sinh từ `Config` trong config.py.

# QUY TẮC CHUNG
1. Tương thích ngược: trường mới trong `Observation`, `State`, `Config` phải có giá trị mặc định.
   Test cũ và lệnh `python -m drowsy --backend mediapipe` phải tiếp tục chạy.
2. Mọi ngưỡng/tham số mới đưa vào dataclass trong config.py, không hard-code. Cuối giai đoạn
   cập nhật configs/default.yaml bằng `save_config(Config(), ...)`.
3. Mỗi tính năng có test tự động trong tests/ (dữ liệu giả lập, không cần camera/GPU/mạng), chạy được bằng
   `python tests/<file>.py` và in PASS/FAIL, thoát mã khác 0 nếu có test hỏng.
4. Overlay OpenCV chỉ dùng chữ không dấu (cv2.putText không vẽ được tiếng Việt có dấu).
5. Chú thích, docstring, README bằng tiếng Việt; tên biến/hàm bằng tiếng Anh. Có type hints.
6. Thư viện mới ghi vào requirements.txt (phần tùy chọn tách riêng, ví dụ requirements-dashboard.txt).
7. Quyền riêng tư: không lưu ảnh/video người dùng trừ khi người dùng bật tường minh (cờ CLI/cấu hình);
   khi lưu phải in thông báo rõ ràng.
8. Không thêm tính năng ngoài giai đoạn hiện tại. Gặp điểm mơ hồ: chọn phương án đơn giản nhất, ghi giả định
   vào README mục "Quyết định thiết kế", không dừng lại hỏi.
9. CẤM sửa, xóa hoặc nới lỏng test đã có để làm cho test qua. Nếu một test cũ thực sự sai, phải nêu rõ lý do
   trong báo cáo và giữ lại phiên bản đã sửa kèm giải thích.
10. Bạn không có webcam thật. Phần nào chưa thể kiểm chứng bằng camera phải nêu rõ trong báo cáo, không được
    khẳng định "đã hoạt động" khi chỉ mới chạy test giả lập.

# QUY TRÌNH BẮT BUỘC CHO MỌI GIAI ĐOẠN
Bước A - Khảo sát: đọc code liên quan, tóm tắt kế hoạch tối đa 10 dòng.
Bước B - Baseline: chạy `python tests/run_all.py` (nếu chưa có file này thì tạo ở Giai đoạn 1) và ghi lại kết quả
         TRƯỚC khi sửa. Nếu baseline đã hỏng, báo ngay và DỪNG.
Bước C - Cài đặt theo từng mục, viết test cùng lúc với code (không để test đến cuối).
Bước D - Qua Cổng nghiệm thu bên dưới. Test hỏng thì sửa code cho đến khi qua. Nếu sau 3 vòng sửa vẫn hỏng,
         DỪNG và báo rõ nguyên nhân, đừng xóa/nới test.
Bước E - Báo cáo theo mẫu rồi DỪNG, chờ người dùng cho phép sang giai đoạn tiếp theo.

# MẪU BÁO CÁO CUỐI GIAI ĐOẠN
1. File đã thêm / sửa (liệt kê).
2. Cách chạy tính năng mới (lệnh cụ thể).
3. Kết quả `python tests/run_all.py` (dán nguyên văn: số test PASS/FAIL).
4. Đối chiếu từng tiêu chí nghiệm thu: [x] đạt / [ ] chưa đạt kèm lý do.
5. Những gì CHƯA kiểm chứng được (cần người dùng thử bằng webcam/dữ liệu thật).
6. Giả định và hạn chế còn lại.
7. Xác nhận: "Tôi dừng ở đây, chưa bắt đầu giai đoạn tiếp theo."

==================================================================
# GIAI ĐOẠN 4 - Dashboard Streamlit, hồ sơ người dùng, báo cáo, cảnh báo thông minh
==================================================================
Mục tiêu: giao diện dễ dùng, quản lý nhiều tài xế, báo cáo chuyến đi, cảnh báo ít làm phiền.
Điều kiện bắt đầu: `python tests/run_all.py` đang PASS (kết quả Giai đoạn 3). Nếu chưa thì DỪNG và báo.

## 4.1 Tách logic: drowsy/session.py
Lớp `DetectionSession` (mở nguồn, chạy detector, monitor, alerter, sinh `FrameResult` gồm frame đã vẽ, obs, state).
`app.py` dùng lại lớp này; hành vi CLI hiện tại không đổi (kiểm tra bằng test dùng detector giả).

## 4.2 Hồ sơ người dùng: drowsy/profiles.py
- `profiles/<tên>.yaml` (cùng schema Config, chỉ phần ngưỡng/hiệu chỉnh). API list/load/save/delete.
- Tên an toàn: chỉ chữ, số, gạch dưới, gạch ngang, độ dài giới hạn; chặn path traversal (`..`, `/`, `\`, tên rỗng, tên tuyệt đối).
- CLI `--profile ten`; phím `s` lưu vào hồ sơ đang dùng (nếu không có hồ sơ thì lưu như cũ).

## 4.3 Báo cáo chuyến đi: drowsy/report.py
Ghi sự kiện (thời điểm, level, reasons) vào `reports/<session>.json`; tóm tắt: tổng thời lượng, số cảnh báo theo mức,
khung giờ nhiều cảnh báo nhất, thời lượng từng mức, chuỗi PERCLOS lấy mẫu mỗi 5 giây. Xuất HTML tự chứa có biểu đồ SVG.
Chỉ lưu số liệu, KHÔNG lưu ảnh/video.

## 4.4 Cảnh báo theo bậc và giới hạn làm phiền (nâng cấp alert.py, tham số trong AlertCfg)
- Bậc 1 WARNING: tiếng nhẹ; bậc 2 DANGER: tiếng to lặp; bậc 3 DANGER kéo dài >= `escalate_s` (10): thêm TTS nếu có
  (pyttsx3 tùy chọn, không có thì bỏ qua êm).
- Tối đa `max_alerts_per_10min` (8) cho WARNING; DANGER không bị giới hạn số lần nhưng có cooldown.
- Phím `a` (acknowledge): tạm dừng âm `ack_pause_s` (30); DANGER mới vẫn kêu lại.
- Tự kiểm tra hệ thống: không đọc được khung > 3 giây hoặc FPS < `min_fps` (5) kéo dài -> hiển thị "SYSTEM FAULT" và
  phát một tiếng báo lỗi riêng (nếu bật âm) thay vì im lặng.
- Tiêm đồng hồ (`now` truyền vào) và hàm phát âm (callback) để test không phát âm thanh thật.

## 4.5 Dashboard: dashboard/streamlit_app.py (phụ thuộc trong requirements-dashboard.txt)
- Sidebar: nguồn (webcam index / tải video lên), backend, hồ sơ; thanh trượt ngưỡng chính (EAR/MAR hoặc conf theo backend;
  warn/danger_closed_s; perclos; nod; yaw); nút Hiệu chỉnh, Lưu hồ sơ, Bắt đầu/Dừng, Tắt âm.
- Khu chính: khung video trực tiếp, banner mức cảnh báo có màu, biểu đồ cuộn thời gian thực cho EAR, PERCLOS, pitch
  (deque vài trăm điểm, cập nhật nhẹ để không giật), bảng số liệu (closed_s, blink/phút, số ngáp, FPS).
- Tab "Báo cáo": liệt kê reports/*.json, xem tóm tắt, tải HTML.
- Tiếng Việt có dấu trên giao diện. Dùng st.session_state đúng cách; giải phóng camera sạch khi Dừng/đóng tab.
- Không có camera -> thông báo thân thiện, không crash. Import lỗi do thiếu streamlit -> hướng dẫn cài.

## 4.6 Test bắt buộc
- tests/test_profiles.py: tên hợp lệ/không hợp lệ, lưu-nạp khứ hồi, chặn path traversal (ít nhất 6 tên độc hại).
- tests/test_report.py: tóm tắt đúng trên chuỗi sự kiện dựng sẵn; HTML sinh ra không rỗng và không chứa URL ngoài.
- tests/test_alert.py: cooldown, giới hạn số lần/10 phút, acknowledge, leo thang, DANGER mới phá acknowledge, SYSTEM FAULT.
- tests/test_session.py: DetectionSession chạy trên chuỗi khung giả với detector giả, cho cùng State như gọi monitor trực tiếp.
- tests/test_dashboard_import.py: import được các hàm thuần của dashboard (tách logic khỏi mã Streamlit); bỏ qua êm nếu
  chưa cài streamlit (in SKIP, không FAIL).

## 4.7 Tài liệu
README: mục lục chức năng, quy trình đầu-cuối (thu dữ liệu -> chia 80/10/10 -> train -> tune ngưỡng -> evaluate_events
-> dashboard), bố cục dashboard mô tả bằng chữ, hướng dẫn hồ sơ và báo cáo. CHANGELOG thêm Giai đoạn 4.

## CỔNG NGHIỆM THU GIAI ĐOẠN 4 (tất cả phải đạt)
- [ ] `python tests/run_all.py` PASS toàn bộ (SKIP chỉ hợp lệ khi thiếu streamlit).
- [ ] `python -m drowsy --backend mediapipe` hành vi y như trước khi tách session.
- [ ] `streamlit run dashboard/streamlit_app.py` khởi động không lỗi import; không camera thì hiện thông báo.
- [ ] Không có đường đi nào lưu ảnh/video ngoài các cờ đã bật tường minh ở Giai đoạn 3.
- [ ] configs/default.yaml, README, CHANGELOG cập nhật; đóng gói `drowsy-detector.zip` (không __pycache__, datasets, models, profiles, reports).
Sau đó nộp báo cáo cuối theo mẫu (kèm kết quả toàn bộ test). Dự án hoàn tất, DỪNG.
