# Hướng dẫn dùng bộ prompt theo giai đoạn

Mỗi file `stageN_*.md` đã **tự chứa đủ** (vai trò + bối cảnh + quy tắc + nhiệm vụ + cổng nghiệm thu).
Bạn chỉ cần đưa MỘT file cho trợ lý lập trình tại một thời điểm. `00_common_reference.md` chỉ để tham khảo/chỉnh sửa
phần chung (nếu sửa, nhớ chép lại vào đầu các file stage).

| Thứ tự | File | Kết quả chính |
|---|---|---|
| 1 | stage1_evaluate_events.md | `tests/run_all.py`, `scripts/evaluate_events.py` (precision/recall, độ trễ, FP/giờ, sweep ngưỡng) |
| 2 | stage2_head_pose.md | Tư thế đầu: gật gù, mất tập trung |
| 3 | stage3_collect_data.md | Thu dữ liệu, pseudo-label, active learning, duyệt nhãn |
| 4 | stage4_dashboard_profiles.md | Dashboard Streamlit, hồ sơ người dùng, báo cáo chuyến đi, cảnh báo theo bậc |
| 5 | stage5_signals_and_score.md | Chớp mắt chậm, phân loại che camera/quay đi, điểm buồn ngủ 0–100, bộ phân loại học từ log (tùy chọn) |
| 6 | stage6_robustness.md | Ban đêm/hồng ngoại, kính & kính râm, chọn đúng tài xế, hiệu chỉnh thích nghi |
| 7 | stage7_quality_and_ci.md | Đường cong ROC/PR, bộ regression + CI, báo cáo theo điều kiện, theo dõi thí nghiệm, phiên bản dữ liệu |
| 8 | stage8_clips_i18n_notify.md | Clip sự kiện (có đồng ý), tiếng Việt có dấu, gợi ý nghỉ ngơi, kênh thông báo (webhook/Telegram/MQTT/GPIO) |
| 9 | stage9_performance_edge.md | Export ONNX/OpenVINO/TFLite/TensorRT, backend ONNX, làm mượt, bỏ khung thích nghi, profiling/benchmark |
| 10 | stage10_service_packaging.md | Dịch vụ FastAPI headless, Docker, PyInstaller, systemd, tài liệu thiết bị biên, checklist phát hành |

Giai đoạn 5–10 dùng bối cảnh chung riêng (`00_common_reference_stage5plus.md`) vì dự án đã có thêm module của giai đoạn 1–4.
**Chỉ bắt đầu giai đoạn 5 khi giai đoạn 4 đã được bạn tự kiểm tra và commit.**

### Đối chiếu với danh sách gợi ý ban đầu

| Gợi ý | Giai đoạn |
|---|---|
| Gật gù/tư thế đầu, mất tập trung | 2 |
| Nhắm mắt chậm, phát hiện che mặt/che camera, điểm tổng hợp, bộ phân loại học từ log | 5 |
| Hiệu chỉnh cho YOLO, ban đêm/IR, kính/kính râm, nhiều khuôn mặt | 6 |
| Kalman/EMA, bỏ khung thích nghi | 9 |
| evaluate_events, quét ngưỡng, so sánh backend | 1 |
| ROC/PR, regression set + CI, báo cáo theo điều kiện | 7 |
| Dashboard, hồ sơ, báo cáo chuyến đi, cảnh báo theo bậc, giới hạn làm phiền, tự kiểm tra hệ thống | 4 |
| Ghi clip sự kiện, tiếng Việt có dấu, gợi ý nghỉ ngơi, kênh khác (MQTT/HTTP/Telegram/GPIO) | 8 |
| Thu dữ liệu, pseudo-label, active learning, hard-negative | 3 |
| Theo dõi thí nghiệm, phiên bản dữ liệu | 7 |
| Export ONNX/OpenVINO/TFLite/TensorRT, đo hiệu năng | 9 |
| Docker, PyInstaller, service/API headless | 10 |
| Quyền riêng tư và an toàn | xuyên suốt (quy tắc 7–8), kiểm tra riêng ở 8 và 10 |

## Quy trình cho mỗi giai đoạn

1. **Commit trước khi bắt đầu** (để quay lui được): `git add -A && git commit -m "before stage N"`.
2. Đưa file stage cho trợ lý (Claude Code: `Làm theo prompts/stageN_*.md`; chat thường: dán nội dung kèm zip hiện tại).
3. Trợ lý phải: khảo sát -> chạy baseline test -> cài đặt kèm test -> qua cổng nghiệm thu -> nộp báo cáo -> **dừng**.
4. **Bạn tự kiểm tra** (bảng bên dưới). Chỉ khi đạt mới `git commit -m "stage N done"` và `git tag stageN`.
5. Mới chuyển sang file stage kế tiếp. Nếu chưa đạt: gửi lại lỗi cụ thể cho trợ lý, yêu cầu sửa trong cùng giai đoạn.

Lệnh kiểm tra chung ở mọi giai đoạn: `python tests/run_all.py` (phải thoát mã 0, không có FAIL).

## Bạn tự kiểm tra bằng tay sau mỗi giai đoạn

**Giai đoạn 1**
- [ ] `python tests/run_all.py` toàn PASS.
- [ ] Quay một video ngắn của chính bạn (chớp mắt bình thường, nhắm mắt 3 giây, ngáp), ghi file nhãn sự kiện, chạy:
      `python -m drowsy --source clip.mp4 --no-display --log out.csv` rồi `python scripts/evaluate_events.py ...`.
      Số TP/FN có khớp với những gì bạn thấy khi xem video không?
- [ ] Mở `report.html`: timeline hiển thị đúng chỗ.

**Giai đoạn 2**
- [ ] `python -m drowsy --backend mediapipe`, nhấn `c` hiệu chỉnh rồi: cúi đầu, ngẩng, quay trái/phải.
      Giá trị pitch/yaw trên overlay có đổi đúng chiều và hợp lý (cúi = pitch dương)?
- [ ] Gật đầu 3 lần -> WARNING; quay ngang 5 giây -> DISTRACTED; quay thoáng qua -> không báo.
- [ ] Đeo kính (nếu có): các dấu hiệu đầu vẫn hoạt động.

**Giai đoạn 3**
- [ ] `python scripts/collect_data.py --mode capture --i-consent --session test_me`: ảnh và nhãn xuất hiện đúng thư mục.
- [ ] Mở vài ảnh bằng `review_labels.py`: box mặt/mắt/miệng có nằm đúng chỗ không?
- [ ] Chạy `split_dataset.py` trên dữ liệu vừa thu: đủ train/val/test, `data.yaml` hợp lệ.
- [ ] Bỏ `--i-consent`: chương trình phải từ chối.

**Giai đoạn 4**
- [ ] `pip install -r requirements-dashboard.txt` rồi `streamlit run dashboard/streamlit_app.py`: video chạy mượt, thanh trượt đổi ngưỡng có tác dụng.
- [ ] Tạo hai hồ sơ khác nhau, chuyển qua lại, ngưỡng được nạp đúng.
- [ ] Dừng phiên: báo cáo xuất hiện ở tab "Báo cáo".
- [ ] Gây vài cảnh báo: âm thanh không dồn dập; phím `a` tạm dừng âm; che camera -> "SYSTEM FAULT"/NO_FACE.

**Giai đoạn 5**
- [ ] Chớp mắt thật chậm vài lần (nhắm ~0,5–0,8 giây): có reason SLOW_BLINK sau vài lần, chớp bình thường không báo.
- [ ] Che camera bằng tay: báo CAMERA_BLOCKED; quay hẳn đầu sang một bên rồi mất mặt: FACE_TURNED_AWAY.
- [ ] Bật `decision_mode: hybrid`: điểm 0–100 tăng khi bạn làm các hành vi buồn ngủ và hạ xuống khi tỉnh táo; bật lại `rules` thì hành vi như cũ.
- [ ] (Nếu train bộ phân loại) so sánh với luật bằng `evaluate_events` trên video bạn quay, chỉ dùng khi tốt hơn rõ ràng.

**Giai đoạn 6**
- [ ] Tắt đèn phòng/bật đèn bàn yếu: overlay chuyển LOW, nhận diện vẫn ổn hơn so với tắt chế độ ánh sáng.
- [ ] Đeo kính thường: không đổi hành vi. Đeo kính râm: báo EYES_OCCLUDED_SUNGLASSES, vẫn bắt được gật gù/ngáp.
- [ ] Nhờ người đứng sau vào khung hình: hệ thống vẫn theo đúng tài xế, không đổi qua lại liên tục.
- [ ] Bật adaptive vài phút rồi giả vờ buồn ngủ: ngưỡng không trôi theo để "quen" với việc nhắm mắt.

**Giai đoạn 7**
- [ ] `python scripts/run_regression.py` xanh; đổi thử một ngưỡng quá thấp và xem nó đỏ, rồi trả lại.
- [ ] Mở HTML đường cong và chọn điểm làm việc phù hợp với giới hạn FP/giờ của bạn.
- [ ] Chạy `--by-condition` trên video có nhiều điều kiện, xem điều kiện nào yếu nhất (chú ý cảnh báo mẫu ít).
- [ ] Train thử vài epoch với `--tracker tensorboard`, mở TensorBoard thấy đường cong; `models/best.json` có băm dữ liệu.

**Giai đoạn 8**
- [ ] Không có cờ `--save-clips --i-consent` thì thư mục `clips/` không được tạo. Có cờ: gây một DANGER, clip ~10 giây xuất hiện, mờ mặt nếu bật `--clip-blur-face`.
- [ ] Đặt `ui.language: vi`: chữ có dấu hiển thị đúng; thử đổi tên font sai để chắc chắn tự rơi về không dấu.
- [ ] `--notify-dry-run` in payload đúng và không lộ token; thử webhook tới một địa chỉ thử nghiệm của bạn.
- [ ] Thu ngắn mốc `suggest_after_min` để thấy gợi ý nghỉ xuất hiện đúng một lần.

**Giai đoạn 9**
- [ ] `scripts/export_model.py` xuất ONNX từ `best.pt` thật và báo tương đương PyTorch; chạy `--backend onnx` trên webcam.
- [ ] `python scripts/benchmark.py --min-fps 15` trên thiết bị đích và điền FPS vào bảng trong README.
- [ ] Giả lập máy chậm (hạ độ phân giải/giới hạn CPU): scheduler bỏ khung nhưng DANGER vẫn kêu kịp.
- [ ] Bật smoothing: hộp ít rung, nhắm mắt thật vẫn được nhận gần như tức thì.

**Giai đoạn 10**
- [ ] `python -m drowsy.service` rồi `curl http://127.0.0.1:8000/health` và `/state`; rút camera: `/health` báo fault, cắm lại thì hồi phục.
- [ ] Đặt `DROWSY_API_TOKEN`: thiếu token thì bị từ chối. `/video` chỉ chạy khi có cả `--serve-video` và `--i-consent`.
- [ ] `docker build` và `docker compose up` trên máy có Docker (trợ lý chưa build thử được); kiểm tra healthcheck xanh.
- [ ] Build PyInstaller trên Windows và chạy thử; cài systemd unit trên Raspberry Pi nếu dùng.
- [ ] Làm theo `docs/RELEASE_CHECKLIST.md` trước khi dùng thật; thử nghiệm kỹ ngoài thực tế trước khi tin cậy trong xe.

## Mẹo

- Nếu trợ lý làm quá tay (thêm tính năng ngoài danh sách), nhắc: "Quy tắc 8: không thêm tính năng ngoài giai đoạn".
- Nếu trợ lý sửa test cho qua, nhắc: "Quy tắc 9: cấm nới lỏng test".
- Nếu ngữ cảnh quá dài, bắt đầu cuộc trò chuyện mới với đúng file stage kế tiếp và zip dự án đã commit.
