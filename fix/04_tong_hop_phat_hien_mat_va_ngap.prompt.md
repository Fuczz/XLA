# Prompt 4 — Rà soát tổng hợp YOLO thành trạng thái mắt/miệng

Bạn đang làm việc với `drowsy-detector` tại `E:\Tài Liệu\VAA\HK7\Xử Lý Ảnh\drowsy-detector`. Mục tiêu là sửa tối thiểu pipeline hiện hữu nếu logic hiện tại có thể kết luận sai; không thay kiến trúc tổng thể.

## Tệp cần đọc trước

`drowsy/detectors/yolo_common.py`, `drowsy/detectors/yolo_backend.py`, `drowsy/detectors/base.py`, `drowsy/constants.py`, `drowsy/driver_select.py`, `drowsy/monitor.py`, cùng các test hiện có liên quan.

## Mục tiêu kỹ thuật

Hiện `detections_to_observation` chọn confidence lớn nhất của `eye_open` và `eye_closed` trong vùng mặt rồi so sánh hai giá trị. Xác định bằng code và dữ liệu nhãn xem quy tắc này có thể coi một mắt nhắm/che khuất là cả hai mắt nhắm hay không; đề xuất và chỉ triển khai quy tắc an toàn nhất tương thích với `Observation` hiện tại.

## Ràng buộc

- Không đổi schema `Observation`, tên lớp, model YOLOv8n, backend ONNX/MediaPipe hoặc luồng cảnh báo ngoài mức tối thiểu cần thiết.
- Không giả định detector luôn tìm thấy đúng hai mắt, không tự suy ra trái/phải nếu code/nhãn hiện tại không cung cấp thông tin đó.
- Khi bằng chứng không đủ hoặc mâu thuẫn, ưu tiên giữ trạng thái chưa xác định (`None`) thay vì khẳng định mắt nhắm/mở. Kiểm tra tác động của `None` trong `monitor.py` trước khi chốt.
- Chỉ dùng detections đã được lọc theo ngưỡng hiện có; không điều chỉnh các ngưỡng confidence tùy tiện trong prompt này.
- Sửa test hiện có nếu phù hợp với quy ước repository; không tạo bộ test/framework mới hoặc thay đổi tính năng không liên quan.

## Cách làm

1. Lần theo dữ liệu từ box YOLO qua `detections_to_observation` tới `DrowsinessMonitor`.
2. Nêu rõ các trường hợp thiếu một mắt, hai lớp cùng xuất hiện, box ngoài mặt, hoặc không có detections.
3. Chọn logic bảo thủ mà không cần thông tin trái/phải không tồn tại; giữ tương thích cho ONNX vì dùng chung `yolo_common.py`.
4. Sửa đúng phần cần thiết và cập nhật test hiện có tương ứng.

## Kết quả mong muốn

Báo cáo trước/sau bằng ví dụ các detections và trạng thái sinh ra. Nêu rõ giới hạn còn lại nếu muốn xác nhận nhắm cả hai mắt thì nhãn/model hiện tại không phân biệt mắt trái/phải. Không thay YOLO, không thêm tracker, không chạy train.
## Cổng kiểm tra và chờ duyệt — bắt buộc

- Chỉ thực hiện giai đoạn của prompt này. Không tự chuyển sang giai đoạn tiếp theo, kể cả khi các giai đoạn sau được nhắc trong tài liệu hoặc hội thoại.
- Sau khi chỉnh sửa, rà soát diff và chạy các kiểm tra/lệnh kiểm lỗi sẵn có trong repository có liên quan trực tiếp đến phần vừa đổi (ví dụ compile/lint và test hiện có). Không cài thêm công cụ, không tạo test/framework mới, không chạy huấn luyện, benchmark dài, webcam hoặc đánh giá tốn tài nguyên trừ khi prompt này nói rõ và người dùng đã yêu cầu.
- Nếu kiểm tra thất bại, hãy sửa lỗi phát sinh trong phạm vi giai đoạn này rồi chạy lại kiểm tra liên quan. Nếu không thể chạy vì thiếu môi trường/dữ liệu, ghi rõ lệnh và lý do; không được báo là đã kiểm tra thành công.
- Kết thúc bằng báo cáo ngắn: thay đổi, tệp bị ảnh hưởng, kiểm tra đã chạy và kết quả, giới hạn/chỗ cần người dùng quyết định. Giữ nguyên kết quả chưa chắc chắn, không khẳng định quá mức.
- Sau báo cáo, dừng và chờ người dùng kiểm tra, phản hồi rõ ràng. Chỉ tiếp tục giai đoạn kế tiếp khi người dùng yêu cầu; không tự chạy prompt kế tiếp hoặc gộp nhiều giai đoạn trong một lượt.
