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
# GIAI ĐOẠN 1 - Công cụ đánh giá theo sự kiện
==================================================================
Mục tiêu: có số đo định lượng chất lượng cảnh báo để mọi cải tiến sau kiểm chứng được.
Điều kiện bắt đầu: `python tests/test_monitor.py` đang PASS (7 test).

## 1.0 Hạ tầng test (làm đầu tiên)
- Tạo `tests/run_all.py`: tìm mọi `tests/test_*.py`, chạy từng file bằng subprocess (cùng interpreter), in
  PASS/FAIL theo file kèm tổng kết, thoát mã 1 nếu có file hỏng. Đây là lệnh kiểm tra duy nhất của mọi giai đoạn.

## 1.1 Mở rộng log
- `app.py --log` thêm cột `reasons` (các lý do cảnh báo, ngăn cách bằng `|`) ở CUỐI hàng; không đổi thứ tự/tên cột cũ.
- Cột `eyes_closed`, `mouth_open` ghi nhất quán: `1`, `0` hoặc rỗng (None).

## 1.2 scripts/evaluate_events.py
Đầu vào:
- File log CSV (cột: t, face, eyes_closed, mouth_open, eye_score, level, perclos, closed_s, yawns, reasons).
- File nhãn sự kiện CSV: cột `start_s,end_s,event`, event thuộc {drowsy, yawn, microsleep}.
  Cung cấp mẫu `tests/fixtures/labels_example.csv` và `tests/fixtures/log_example.csv` (sinh bằng dữ liệu giả lập).

Việc cần làm:
1. Trích "sự kiện cảnh báo dự đoán": đoạn liên tục có level >= `--min-level warning|danger` (mặc định warning),
   gộp các đoạn cách nhau < `--merge-gap` (mặc định 2.0 giây).
2. Ghép với nhãn: dự đoán là TP nếu giao với nhãn đã nở rộng `--tolerance` giây (mặc định 2.0) hai phía.
   Mỗi nhãn ghép tối đa một dự đoán (tham lam theo thời gian); dự đoán không ghép được là FP; nhãn không ai ghép là FN.
3. In bảng: TP/FP/FN, precision, recall, F1 (theo sự kiện); độ trễ phát hiện (giây từ start_s của nhãn đến cảnh báo
   đầu tiên: trung bình, trung vị, p90); báo nhầm mỗi giờ (FP / tổng thời lượng * 3600). Tách theo từng loại event.
   Chia cho 0 phải xử lý an toàn (in "n/a").
4. `--out report.json` và `--out-html report.html` (HTML tự chứa, không CDN; timeline SVG: dải nhãn thật phía trên,
   dải dự đoán phía dưới, tô màu TP/FP/FN).
5. `--sweep`: lưới ngưỡng cho `warn_closed_s`, `danger_closed_s`, `perclos_warn`, `perclos_danger`, `yawn_min_s`.
   Viết `replay(log_rows, temporal_cfg) -> list[State]` dựng lại Observation từ cột face/eyes_closed/mouth_open
   và chạy lại DrowsinessMonitor, KHÔNG gọi lại model. Xuất bảng CSV tổ hợp kèm F1 và FP/giờ; in Top 5 theo F1 với
   ràng buộc FP/giờ <= `--max-fp-per-hour` (mặc định 2).
6. `--compare a.csv b.csv`: so sánh hai log trên cùng nhãn, in bảng cạnh nhau.
7. Đặt logic thuần (trích sự kiện, ghép, tính chỉ số, replay) thành hàm import được, CLI chỉ là lớp mỏng.

## 1.3 Test bắt buộc: tests/test_evaluate_events.py (>= 8 test)
Không có nhãn & không có cảnh báo; 1 TP hoàn hảo; FN; FP; gộp đoạn gần nhau; dung sai thời gian (đúng biên);
mỗi nhãn chỉ ghép một dự đoán; replay cho CÙNG chuỗi level như chạy trực tiếp monitor trên dữ liệu giả lập;
chia cho 0; đọc fixtures mẫu cho ra số liệu mong đợi đã tính tay.

## 1.4 Tài liệu
README thêm mục "Đánh giá mô hình": quay video -> gán nhãn sự kiện (cách ghi file nhãn) -> chạy log -> evaluate -> sweep.
CHANGELOG.md tạo mới với mục Giai đoạn 1.

## CỔNG NGHIỆM THU GIAI ĐOẠN 1 (tất cả phải đạt)
- [ ] `python tests/run_all.py` PASS toàn bộ, gồm 7 test monitor cũ + test mới.
- [ ] `python scripts/evaluate_events.py --log tests/fixtures/log_example.csv --labels tests/fixtures/labels_example.csv` in bảng hợp lý.
- [ ] `--sweep` chạy trên fixtures và ghi được CSV; `--out-html` mở được, không phụ thuộc mạng.
- [ ] `python -m drowsy --backend mediapipe` vẫn khởi động đúng (nếu không có camera, ít nhất import không lỗi).
- [ ] configs/default.yaml, README, CHANGELOG cập nhật.
Sau đó nộp báo cáo theo mẫu và DỪNG. Không bắt đầu Giai đoạn 2.
