# Prompt 5 — Làm rõ đánh giá model trên test và theo từng lớp

Bạn đang làm việc với `drowsy-detector` tại `E:\Tài Liệu\VAA\HK7\Xử Lý Ảnh\drowsy-detector`. Hãy giữ workflow YOLOv8n và công cụ Ultralytics hiện hữu.

## Mục tiêu

Làm cho kết quả train/evaluate trong `scripts/train.py` dễ kiểm chứng hơn, nhất là chỉ số theo từng lớp. Hiện metadata `models/best.json` ghi `test_map50` và `test_map50_95`; chỉ số tổng hợp không cho biết lớp `yawn` hoặc `eye_closed` yếu đến đâu.

## Ràng buộc

- Đọc `scripts/train.py`, `scripts/tune_threshold.py`, `scripts/dataset_manifest.py`, `models/best.json`, data.yaml và phiên bản Ultralytics trong môi trường trước khi sửa.
- Không đổi model gốc `yolov8n.pt`, hyperparameters, dataset, weights đã có hoặc cách chọn test split nếu chưa xác định lỗi cụ thể.
- Chỉ lấy metric từ đối tượng kết quả thật do Ultralytics trả về; không suy diễn precision/recall từ mAP và không ghi giá trị mẫu.
- Nếu phiên bản API không cung cấp một chỉ số, ghi `null`/không khả dụng kèm lý do thay vì đoán tên thuộc tính.
- Giữ tương thích metadata hiện có; bổ sung trường theo cách không làm mất `dataset_version`, `dataset_hash`, params và metric cũ.
- Không chạy train hoặc đánh giá dài trên dữ liệu thật trong khi thực hiện prompt này. Không tạo báo cáo có số liệu giả.

## Cách làm

1. Xác minh API metric của phiên bản Ultralytics cài trong môi trường.
2. Nếu có thể làm an toàn, bổ sung precision/recall/AP theo lớp vào metadata đang ghi bởi `scripts/train.py`.
3. Ghi rõ tên lớp theo `data.yaml`/model, không chỉ class ID; xử lý trường hợp metric không đủ lớp hoặc dữ liệu thiếu.
4. Bảo đảm tập test chỉ được đánh giá sau train và không dùng để tune threshold; việc tune tiếp tục dùng validation như thiết kế hiện tại.
5. Bổ sung hướng dẫn ngắn vào README hiện hữu về cách đọc chỉ số và giới hạn khi lớp có ít mẫu.

## Kết quả mong muốn

Thay đổi nhỏ ở script/README hiện tại, metadata cũ vẫn đọc được. Báo cáo metric nào được lưu thật, phiên bản API đã kiểm tra, và lệnh đánh giá thủ công để chủ dự án chạy khi sẵn sàng. Không tự tuyên bố model chính xác hơn chỉ vì metric tổng hợp cao.
## Cổng kiểm tra và chờ duyệt — bắt buộc

- Chỉ thực hiện giai đoạn của prompt này. Không tự chuyển sang giai đoạn tiếp theo, kể cả khi các giai đoạn sau được nhắc trong tài liệu hoặc hội thoại.
- Sau khi chỉnh sửa, rà soát diff và chạy các kiểm tra/lệnh kiểm lỗi sẵn có trong repository có liên quan trực tiếp đến phần vừa đổi (ví dụ compile/lint và test hiện có). Không cài thêm công cụ, không tạo test/framework mới, không chạy huấn luyện, benchmark dài, webcam hoặc đánh giá tốn tài nguyên trừ khi prompt này nói rõ và người dùng đã yêu cầu.
- Nếu kiểm tra thất bại, hãy sửa lỗi phát sinh trong phạm vi giai đoạn này rồi chạy lại kiểm tra liên quan. Nếu không thể chạy vì thiếu môi trường/dữ liệu, ghi rõ lệnh và lý do; không được báo là đã kiểm tra thành công.
- Kết thúc bằng báo cáo ngắn: thay đổi, tệp bị ảnh hưởng, kiểm tra đã chạy và kết quả, giới hạn/chỗ cần người dùng quyết định. Giữ nguyên kết quả chưa chắc chắn, không khẳng định quá mức.
- Sau báo cáo, dừng và chờ người dùng kiểm tra, phản hồi rõ ràng. Chỉ tiếp tục giai đoạn kế tiếp khi người dùng yêu cầu; không tự chạy prompt kế tiếp hoặc gộp nhiều giai đoạn trong một lượt.
