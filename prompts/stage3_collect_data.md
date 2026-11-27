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
# GIAI ĐOẠN 3 - Công cụ thu thập dữ liệu và pseudo-label
==================================================================
Mục tiêu: rút ngắn công gán nhãn để train YOLO.
Điều kiện bắt đầu: `python tests/run_all.py` đang PASS (kết quả Giai đoạn 2). Nếu chưa thì DỪNG và báo.

## 3.1 scripts/collect_data.py --mode capture (thu từ webcam/video bằng MediaPipe)
- Lưu khung hình vào `datasets/raw/images/<session>/` và nhãn YOLO tự sinh (pseudo-label) vào
  `datasets/raw/labels/<session>/` theo 5 lớp trong constants.py: face = bbox landmark; eye_open/eye_closed theo EAR;
  mouth_closed/yawn theo MAR. Định dạng `class cx cy w h` chuẩn hóa [0,1], kẹp biên, bỏ box suy biến.
- Tên file `<session>_frame<000123>.jpg` để khớp `--group-regex "^(.+?)_frame"` của split_dataset.py.
  session = `--session` hoặc `<tên>_<YYYYmmdd_HHMMSS>`.
- Chỉ lưu mỗi `--every` khung (5) và bỏ khung quá giống khung đã lưu liền trước (ngưỡng chênh lệch ảnh nhỏ trong config).
- Phím: `space` bật/tắt ghi, `1..4` đặt nhãn trạng thái phiên (alert/drowsy/yawn/talk) và ghi khoảng thời gian vào
  `sessions.csv` (cột start_s,end_s,event — cùng định dạng file nhãn của evaluate_events), `q` thoát.
- BẮT BUỘC cờ `--i-consent`; thiếu cờ thì thoát mã khác 0 kèm giải thích. Tùy chọn `--blur-background` làm mờ ngoài vùng mặt.
  In thông báo rõ ràng về nơi lưu ảnh khi bắt đầu.

## 3.2 --mode uncertain (active learning với YOLO)
- Lưu khung khi: (a) có lớp với conf trong [`--low`, `--high`] mặc định [0.30, 0.55]; hoặc (b) eye_open và eye_closed cùng conf
  > 0.3 trong một mặt; hoặc (c) YOLO và MediaPipe bất đồng trạng thái mắt/miệng.
- Lưu ảnh + nhãn dự đoán của YOLO để chỉ cần sửa; ghi lý do chọn vào `manifest.csv`. Giới hạn `--max-per-minute` (mặc định 30).

## 3.3 scripts/review_labels.py
Duyệt ảnh trong datasets/raw bằng OpenCV, vẽ nhãn; `d` xóa ảnh+nhãn (có xác nhận), `n/p` ảnh kế/trước, `1..5` đổi lớp của
box đang chọn bằng chuột, `s` lưu. Đơn giản, đủ dùng. Logic đọc/ghi/đổi lớp nhãn tách thành hàm thuần để test.

## 3.4 --mode falsealarm
`--log out.csv --labels labels.csv --video clip.mp4`: dùng lại hàm của evaluate_events để lấy các đoạn FP, trích khung hình
trong các đoạn đó vào `datasets/raw/hard_negatives/` (kèm nhãn rỗng hoặc nhãn pseudo tùy `--keep-pseudo`).

## 3.5 Test bắt buộc: tests/test_collect_data.py (không cần camera)
- Landmark/EAR/MAR giả -> nhãn YOLO: class id đúng, tọa độ trong [0,1], không box suy biến.
- Hàm lọc khung trùng (hai ảnh gần giống bị bỏ, hai ảnh khác nhau được giữ).
- Hàm chọn khung "không chắc" đúng với các trường hợp dựng sẵn (a)(b)(c) và các trường hợp KHÔNG chọn.
- Thiếu `--i-consent` -> thoát mã khác 0 (chạy bằng subprocess).
- Test tích hợp: sinh vài chục ảnh/nhãn giả theo quy ước tên file, chạy `split_dataset.py --group-regex`, kiểm tra có đủ 3 tập,
  tỉ lệ ~80/10/10, data.yaml hợp lệ và các khung cùng session nằm cùng một tập.
- Test review_labels: đổi lớp, xóa, đọc/ghi nhãn khứ hồi.

## 3.6 Tài liệu
README mục "Quy trình thu dữ liệu": thu thập -> sửa nhãn -> chia 80/10/10 -> train Colab/Kaggle -> tune ngưỡng -> evaluate.
Nhắc rõ về sự đồng ý của người được ghi hình và lưu trữ an toàn. CHANGELOG thêm Giai đoạn 3.

## CỔNG NGHIỆM THU GIAI ĐOẠN 3 (tất cả phải đạt)
- [ ] `python tests/run_all.py` PASS toàn bộ.
- [ ] Đầu ra capture chạy được qua split_dataset.py không cần chỉnh tay.
- [ ] Không có đường đi nào lưu ảnh khi thiếu `--i-consent`.
- [ ] Các chế độ chạy không lỗi import khi không có camera; báo lỗi thân thiện thay vì crash.
- [ ] configs/default.yaml, README, CHANGELOG cập nhật.
Sau đó nộp báo cáo theo mẫu và DỪNG. Không bắt đầu Giai đoạn 4.
