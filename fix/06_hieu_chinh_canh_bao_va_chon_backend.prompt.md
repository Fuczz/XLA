# Prompt 6 — Hiệu chỉnh cảnh báo và làm rõ backend YOLO

Bạn đang làm việc với `drowsy-detector` tại `E:\Tài Liệu\VAA\HK7\Xử Lý Ảnh\drowsy-detector`. Bám theo CLI, cấu hình và monitor hiện hữu; không dựng luồng ứng dụng mới.

## Mục tiêu

Giúp người vận hành biết chính xác backend đang chạy và cung cấp quy trình hiệu chỉnh cảnh báo trên video có nhãn. Cấu hình hiện tại mặc định `backend: mediapipe`; YOLO dùng weights tự huấn luyện qua `drowsy/detectors/yolo_backend.py`. Không được âm thầm đổi mặc định làm thay đổi cách chạy hiện tại.

## Tệp cần đọc trước

`configs/default.yaml`, `drowsy/__main__.py` hoặc entry point CLI hiện tại, `drowsy/session.py`, `drowsy/detectors/yolo_backend.py`, `drowsy/detectors/mediapipe_backend.py`, `drowsy/monitor.py`, `scripts/evaluate_events.py`, `scripts/tune_threshold.py`, README và tests hiện có.

## Ràng buộc

- Giữ MediaPipe là mặc định trừ khi repository đã có quyết định khác được ghi rõ. Không đổi ngầm sang YOLO.
- Không đổi ngưỡng cảnh báo, thời gian PERCLOS, hoặc threshold confidence chỉ dựa trên phỏng đoán.
- Tận dụng `scripts/evaluate_events.py` và `scripts/tune_threshold.py` hiện có; không tạo dashboard, service, loại event hoặc hệ thống đánh giá mới.
- Không coi fixture/regression logic là chứng minh độ chính xác YOLO ngoài thực tế.
- Không tự tạo nhãn sự kiện, không dùng tập test để chọn ngưỡng. Hiệu chỉnh trên validation/video hiệu chỉnh riêng, giữ test độc lập để đánh giá cuối.

## Cách làm

1. Xác nhận cách chọn backend CLI/config và vị trí hiển thị thông tin model/backend lúc khởi động.
2. Nếu log hiện có chưa nói đủ rõ, bổ sung thông tin ngắn vào luồng khởi động hiện hữu: backend, đường dẫn weights và metadata model/dataset nếu có; không in thông tin nhạy cảm.
3. Cập nhật phần README hiện hữu với lệnh chạy YOLO đúng theo CLI thật và lệnh chạy MediaPipe, kèm cách kiểm tra backend đã chọn.
4. Mô tả quy trình tạo log video có nhãn rồi dùng `evaluate_events.py` để xem precision/recall/F1, độ trễ và false positives/hour; chỉ đề xuất ngưỡng thay đổi khi có dữ liệu hiệu chỉnh.
5. Nếu sửa code, giữ cấu hình cũ tương thích và không thêm lựa chọn CLI trùng chức năng.

## Kết quả mong muốn

Người dùng có thể phân biệt rõ đang chạy MediaPipe hay YOLO, và biết cách hiệu chỉnh cảnh báo bằng dữ liệu có nhãn mà không rò rỉ tập test. Báo cáo các tệp sửa và lệnh thủ công cần chủ dự án chạy. Không train, không đổi weights, không đổi mặc định backend.
## Cổng kiểm tra và chờ duyệt — bắt buộc

- Chỉ thực hiện giai đoạn của prompt này. Không tự chuyển sang giai đoạn tiếp theo, kể cả khi các giai đoạn sau được nhắc trong tài liệu hoặc hội thoại.
- Sau khi chỉnh sửa, rà soát diff và chạy các kiểm tra/lệnh kiểm lỗi sẵn có trong repository có liên quan trực tiếp đến phần vừa đổi (ví dụ compile/lint và test hiện có). Không cài thêm công cụ, không tạo test/framework mới, không chạy huấn luyện, benchmark dài, webcam hoặc đánh giá tốn tài nguyên trừ khi prompt này nói rõ và người dùng đã yêu cầu.
- Nếu kiểm tra thất bại, hãy sửa lỗi phát sinh trong phạm vi giai đoạn này rồi chạy lại kiểm tra liên quan. Nếu không thể chạy vì thiếu môi trường/dữ liệu, ghi rõ lệnh và lý do; không được báo là đã kiểm tra thành công.
- Kết thúc bằng báo cáo ngắn: thay đổi, tệp bị ảnh hưởng, kiểm tra đã chạy và kết quả, giới hạn/chỗ cần người dùng quyết định. Giữ nguyên kết quả chưa chắc chắn, không khẳng định quá mức.
- Sau báo cáo, dừng và chờ người dùng kiểm tra, phản hồi rõ ràng. Chỉ tiếp tục giai đoạn kế tiếp khi người dùng yêu cầu; không tự chạy prompt kế tiếp hoặc gộp nhiều giai đoạn trong một lượt.
