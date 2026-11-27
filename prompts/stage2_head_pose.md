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
# GIAI ĐOẠN 2 - Tư thế đầu: gật gù và mất tập trung
==================================================================
Mục tiêu: thêm dấu hiệu thứ tư (đầu), bổ trợ khi mắt bị kính che.
Điều kiện bắt đầu: `python tests/run_all.py` đang PASS (kết quả Giai đoạn 1). Nếu chưa có thì DỪNG và báo.

## 2.1 drowsy/head_pose.py
- `estimate_head_pose(landmarks_px, frame_w, frame_h) -> (pitch, yaw, roll) | None` bằng cv2.solvePnP với mô hình mặt 3D
  chuẩn 6 điểm (mũi 1, cằm 152, khóe mắt ngoài 33 & 263, khóe miệng 61 & 291 của FaceMesh), camera matrix xấp xỉ
  (focal = chiều rộng ảnh, tâm ảnh). Góc theo độ. Quy ước dấu ghi rõ trong docstring: pitch dương = cúi xuống,
  yaw dương = quay sang phải của người dùng (hoặc quy ước khác nhưng phải nhất quán và có test).
- Chuẩn hóa góc về [-90, 90] (xử lý nhảy quanh ±180). Có lớp `AngleSmoother` (EMA, tham số alpha trong config).
- Hàm thuần numpy/cv2, test được bằng landmark giả lập, không cần mediapipe.

## 2.2 Quan sát
- `Observation` thêm `head_pitch`, `head_yaw`, `head_roll` (Optional[float], mặc định None).
- MediaPipeDetector điền các giá trị. YoloDetector để None; README ghi rõ backend YOLO chưa có tư thế đầu.

## 2.3 Hiệu chỉnh
- Calibrator thu thêm median pitch/yaw khi nhìn thẳng làm tư thế trung tính (`pitch0`, `yaw0`) lưu trong MediaPipeCfg.
- Monitor dùng góc TƯƠNG ĐỐI so với trung tính. Nếu chưa hiệu chỉnh thì dùng 0.

## 2.4 Monitor (tham số trong TemporalCfg)
- HEAD_NOD: pitch tương đối >= `nod_pitch_deg` (20) liên tục >= `nod_min_s` (0.4) tính là 1 lần gật; đếm trong
  `nod_window_s` (60). WARNING nếu >= `nod_warn_count` (3) hoặc cúi liên tục >= `head_down_warn_s` (2.0);
  DANGER nếu cúi liên tục >= `head_down_danger_s` (4.0).
- DISTRACTED: |yaw tương đối| >= `distract_yaw_deg` (35) liên tục >= `distract_warn_s` (3.0) -> WARNING, reason "DISTRACTED"
  (loại cảnh báo riêng, không tính là buồn ngủ).
- Dấu hiệu đầu hoạt động độc lập với mắt (kể cả khi eyes_closed là None kéo dài).
- Dùng Streak có dung sai; giữ nguyên hysteresis; không phá hành vi cũ khi head_* là None.
- `State` thêm `nod_count`, `head_down_s`, `distracted_s` (có mặc định).

## 2.5 Hiển thị & log
- Overlay hiện pitch/yaw/roll và reason mới. Log CSV thêm cột `pitch,yaw` ở CUỐI hàng.
- evaluate_events hỗ trợ event mới `nod` và `distract` trong file nhãn.

## 2.6 Test bắt buộc
tests/test_head_pose.py: sinh landmark bằng cv2.projectPoints từ mô hình 3D với các góc biết trước (ít nhất 5 tổ hợp
gồm pitch/yaw/roll khác nhau); ước lượng phải đúng trong sai số <= 3 độ; kiểm tra chuẩn hóa quanh ±180; EMA hội tụ.
tests/test_monitor.py bổ sung: gật đầu lặp lại -> WARNING; cúi lâu -> DANGER; nhìn ngang 5 giây -> DISTRACTED;
quay đầu thoáng 1 giây -> không cảnh báo; head_* = None -> hành vi y hệt trước; toàn bộ test cũ vẫn PASS.

## 2.7 Tài liệu
README mục "Tư thế đầu": quy ước dấu, ngưỡng, cách chỉnh, hạn chế (camera đặt lệch, đeo mũ). CHANGELOG thêm Giai đoạn 2.

## CỔNG NGHIỆM THU GIAI ĐOẠN 2 (tất cả phải đạt)
- [ ] `python tests/run_all.py` PASS toàn bộ (test Giai đoạn 1 + test cũ + test mới).
- [ ] Sai số góc <= 3 độ trên test chiếu giả lập.
- [ ] Log CSV cũ vẫn đọc được bởi evaluate_events (cột mới ở cuối, không đổi thứ tự cột cũ).
- [ ] `python -m drowsy --backend mediapipe` vẫn chạy; backend yolo không lỗi khi head_* là None.
- [ ] configs/default.yaml, README, CHANGELOG cập nhật.
Sau đó nộp báo cáo theo mẫu và DỪNG. Không bắt đầu Giai đoạn 3.
