# Drowsiness Detector (v1.0.0 — MediaPipe / YOLOv8n / ONNX)

> [!CAUTION]
> **LỜI TUYÊN BỐ AN TOÀN**: Đây là **hệ thống hỗ trợ cảnh báo**, KHÔNG thay thế việc nghỉ ngơi và lái xe an toàn. Hệ thống chưa được kiểm chứng trên xe thật thì **không được dùng làm biện pháp an toàn duy nhất**.

Phát hiện buồn ngủ và mất tập trung của tài xế theo thời gian thực từ webcam/video: nhắm mắt kéo dài, PERCLOS, chớp mắt chậm, ngáp, gật gù/quay đầu, che camera/kính râm, điểm buồn ngủ 0–100, Dashboard Streamlit, dịch vụ FastAPI headless và triển khai thiết bị biên.

### Bản đồ tài liệu
- [configs/default.yaml](configs/default.yaml): toàn bộ ngưỡng và bật/tắt tính năng.
- [docs/deploy_edge.md](docs/deploy_edge.md): hướng dẫn triển khai Raspberry Pi, Jetson, mini-PC x86, sơ đồ GPIO và lắp đặt camera.
- [docs/RELEASE_CHECKLIST.md](docs/RELEASE_CHECKLIST.md): danh sách kiểm tra trước khi phát hành / thử nghiệm thực tế.
- [CHANGELOG.md](CHANGELOG.md): lịch sử phát triển đầy đủ Giai đoạn 1–10.

### Dịch vụ Headless FastAPI & Docker (Giai đoạn 10)
```bash
pip install -r requirements-service.txt
python -m drowsy.service --host 127.0.0.1 --port 8000 --source 0 --backend mediapipe
# Kiểm tra sức khỏe và trạng thái:
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/state
```
- Mặc định chỉ lắng nghe `127.0.0.1`, tắt `/video` (cần đủ `--serve-video --i-consent`), hỗ trợ bảo mật bằng biến môi trường `DROWSY_API_TOKEN` (`Authorization: Bearer ...`).
- Docker: `docker compose up --build` (dùng `Dockerfile` user không root + `HEALTHCHECK`).
- Windows PyInstaller: `python scripts/build_exe.py --onnx-only`.

## Cấu trúc

```
configs/default.yaml        # toàn bộ ngưỡng (có thể sửa tay hoặc lưu từ giao diện bằng phím s)
drowsy/
  app.py                    # vòng lặp webcam, overlay, phím tắt, log CSV
  monitor.py                # LÕI: streak, PERCLOS, chớp mắt, ngáp, mức cảnh báo + hysteresis
  alert.py                  # âm thanh không chặn luồng + cooldown
  calibration.py            # hiệu chỉnh EAR/MAR theo từng người (backend mediapipe)
  detectors/
    base.py                 # Observation: giao diện chung giữa các backend
    mediapipe_backend.py    # baseline EAR/MAR - chạy webcam NGAY, chưa cần train
    yolo_backend.py         # YOLOv8n tự train (5 lớp)
scripts/
  split_dataset.py          # chia 80/10/10 + sinh data.yaml
  train.py                  # train + đánh giá test + chép best.pt -> models/best.pt
  tune_threshold.py         # chọn ngưỡng conf theo lớp (F1 cao nhất trên val)
notebooks/train_colab.ipynb # chạy train trên Colab/Kaggle
tests/test_monitor.py       # kiểm thử logic thời gian bằng dữ liệu giả lập
```

## Bước 1 - Chạy webcam ngay (chưa cần dữ liệu)

```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python tests/test_monitor.py                          # kiểm tra lõi logic
python -m drowsy --backend mediapipe                  # mặc định (MediaPipe); nhấn c để hiệu chỉnh 6 giây
python -m drowsy --backend yolo                       # chạy YOLOv8n (dùng weights trong configs/default.yaml: models/best.pt)
```

- **Kiểm tra backend đang chạy**: mặc định `configs/default.yaml` dùng `backend: mediapipe` (không tự đổi sang YOLO). Khi khởi động CLI, dòng `[backend] ...` in rõ tên backend, đường dẫn weights và metadata dataset (`dataset_version`, `dataset_hash` từ `.json` cạnh weights nếu có); trên cửa sổ video cũng hiển thị nhãn `[MEDIAPIPE]` / `[YOLO]` / `[ONNX]`.

YOLOv8n pretrained (COCO) **không có** lớp mắt/miệng, nên mặc định dùng MediaPipe FaceMesh
(EAR/MAR) để chạy ngay. Toàn bộ phần theo dõi, cảnh báo, giao diện, cấu hình dùng chung
cho các backend nên khi đã có `models/best.pt` chỉ cần chạy với `--backend yolo`.

Phím: `q` thoát · `c` hiệu chỉnh · `s` lưu cấu hình · `x` tắt/bật âm · `j/k` ngưỡng mắt −/+ · `u/i` ngưỡng miệng −/+

Đánh giá trên video có sẵn (không mở cửa sổ): `python -m drowsy --source clip.mp4 --no-display --log out.csv`

## Bước 2 - Chuẩn bị dữ liệu & Quy trình gán nhãn

5 lớp YOLO chuẩn (xem `drowsy/constants.py`, **không đổi thứ tự/ID**): `0: face`, `1: eye_open`, `2: eye_closed`, `3: mouth_closed`, `4: yawn`.

### 1. Quy tắc phân biệt nhãn nhất quán
- **`0: face`**: bao trọn khuôn mặt tài xế (trán tới cằm, hai bên tai/má). Chỉ gán khuôn mặt nhìn thấy rõ phần lớn đặc trưng; nếu chỉ thấy sau gáy hoặc bị che hoàn toàn thì không gán.
- **`1: eye_open` vs `2: eye_closed`**: gán riêng từng mắt nhìn thấy rõ. `eye_open` khi thấy rõ tròng mắt/mí mở; `eye_closed` khi mí mắt khép kín hoặc gần kín hoàn toàn. Nếu mắt bị tay/kính râm che khuất hoàn toàn không xác định được trạng thái thì **bỏ trống** (không đoán).
- **`3: mouth_closed` vs `4: yawn`**: `yawn` **chỉ** dùng khi miệng há rộng rõ rệt theo kiểu ngáp (hàm hạ sâu, kéo dài); miệng khép, mỉm cười, hoặc há nhỏ khi nói chuyện bình thường đều gán là `mouth_closed`. Nếu miệng bị khẩu trang/tay che khuất thì bỏ trống.
- **Ảnh không có đối tượng (ảnh nền)**: ảnh không có tài xế hoặc camera bị che hoàn toàn có thể giữ với tệp nhãn `.txt` rỗng (hoặc ảnh không nhãn nếu truyền `--include-unlabeled` khi chia tập) để giảm báo nhầm; phải tách biệt có chủ đích với ảnh thiếu nhãn do lỗi.

### 2. Thu thập theo chủ thể/video & điều kiện thực tế
- Đặt tên phiên gắn liền với **mã chủ thể** (vd `--session subj01_day`, `--session subj01_night`, `--session subj02_glasses`) để mọi khung hình của cùng một người có thể gom chung nhóm khi chia tập.
- Bao phủ đủ điều kiện thực tế: ánh sáng ban ngày / thiếu sáng / hồng ngoại (IR), không kính / kính cận / kính râm, góc đầu thẳng và hơi lệch, che khuất một phần, và phân biệt rõ **nói chuyện** với **ngáp thật**.
- Ghi rõ nguồn dữ liệu và điều kiện quay (ví dụ trong `datasets/raw/conditions_<session>.csv` hoặc sổ theo dõi dataset). Không sinh ảnh tổng hợp và không dùng nhãn tự động chưa qua người duyệt làm ground truth.

### 3. Rà soát bounding box & class ID trước khi train
- Nhãn sinh từ `scripts/collect_data.py` (MediaPipe/YOLO) chỉ là **nhãn nháp**, **chưa phải ground truth**.
- Bắt buộc duyệt và sửa tay bằng công cụ hiện có (hoặc Roboflow / CVAT / Label Studio, xuất định dạng YOLO):
  ```bash
  python scripts/review_labels.py --images datasets/raw/images --labels datasets/raw/labels
  ```
  Kiểm tra: đúng class ID (`0..4`), box ôm sát mắt/miệng/mặt, không còn box thừa ngoài mặt, không gán nhầm nói chuyện thành `yawn`.
- Kiểm toán định dạng, class ID, tọa độ và đối chiếu ảnh–nhãn hai chiều trước khi chia tập/train:
  ```bash
  python scripts/dataset_manifest.py --dir datasets/drowsy --validate
  ```

### 4. Tăng mẫu cho lớp thiếu (đặc biệt `yawn`) mà không rò rỉ dữ liệu
- Khi lớp thiếu mẫu (như `yawn` hoặc `eye_closed`), thu bổ sung **dữ liệu thật** từ các chủ thể/video mới (các phiên diễn tập ngáp/nhắm mắt an toàn, có sự đồng ý `--i-consent`, kèm ghi nguồn và điều kiện).
- Chia tập vào **thư mục `--out` mới** (không ghi đè âm thầm dataset cũ) và luôn dùng `--group-regex` theo **chủ thể** (hoặc video độc lập) để các khung hình gần nhau không lọt sang nhiều split:
  ```bash
  python scripts/split_dataset.py --images datasets/raw/images --labels datasets/raw/labels \
      --out datasets/drowsy_v2 --ratios 0.8 0.1 0.1 --group-regex "^(subj\d+)"
  ```

### 5. Tiêu chí dừng & giới hạn kết luận
- Nếu một lớp (vd `yawn`) hoặc một điều kiện (vd đeo kính, thiếu sáng) chưa có đủ mẫu thật từ nhiều chủ thể/video độc lập trong `val` và `test`, **dừng việc kết luận chất lượng** cho lớp/điều kiện đó và ghi rõ trong báo cáo: *"chưa đủ dữ liệu độc lập để kết luận"*. Không dùng số liệu tổng hợp hay chia ngẫu nhiên theo ảnh để thay thế.

## Bước 3 - Train trên Colab / Kaggle

Mở `notebooks/train_colab.ipynb` (zip dự án + zip dữ liệu lên Drive), hoặc chạy trực tiếp:

```bash
python scripts/train.py --data datasets/drowsy/data.yaml --epochs 100 --imgsz 640 --batch 32 --device 0
python scripts/tune_threshold.py --weights models/best.pt --data datasets/drowsy/data.yaml
```
Tải `models/best.pt` và `configs/default.yaml` về máy, rồi: `python -m drowsy --backend yolo`.

**Đọc chỉ số đánh giá theo lớp (`models/best.json` / `run_info.json`)**:
- `scripts/train.py` chỉ đánh giá tập `test` **một lần sau khi train xong** (không dùng tập `test` để chọn ngưỡng; `scripts/tune_threshold.py` luôn dùng tập `val`), và lưu cả chỉ số tổng (`test_map50`, `test_map50_95`, `test_precision`, `test_recall`) lẫn chi tiết từng lớp trong `metrics.per_class.<tên_lớp>` (`precision`, `recall`, `ap50`, `ap50_95`, `images`, `instances`).
- **Lưu ý quan trọng**: không đánh giá chất lượng model chỉ qua `mAP50` tổng hợp. Khi một lớp an toàn như `yawn` hoặc `eye_closed` có rất ít mẫu trên tập `test` (vd `< 20` mẫu hoặc chỉ từ 1 người/video), chỉ số của lớp đó có phương sai cao và dễ che giấu recall kém ngoài thực tế.
- Đánh giá thủ công theo từng lớp trên tập test khi sẵn sàng:
  ```bash
  yolo val model=models/best.pt data=datasets/drowsy/data.yaml split=test
  ```

## Ngưỡng tham khảo (chỉnh trong configs/default.yaml)

| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `yolo.conf.*` | 0.4–0.5 | Ngưỡng tin cậy từng lớp; `tune_threshold.py` sẽ ghi đè theo F1 trên val |
| `temporal.warn_closed_s` / `danger_closed_s` | 1.0 / 2.0 s | Nhắm mắt liên tục |
| `temporal.perclos_warn` / `perclos_danger` | 15% / 30% | Tỉ lệ thời gian nhắm trong 60 s |
| `temporal.yawn_min_s`, `yawn_warn_count` | 1.5 s, 2 lần/5 phút | Ngáp |
| `temporal.clear_s` | 3 s | Chỉ hạ mức cảnh báo sau khi ổn định ngần này giây |
| `alert.warn_cooldown_s` / `danger_cooldown_s` | 6 / 2.5 s | Giới hạn làm phiền tài xế |

Các ngưỡng thời gian là điểm khởi đầu theo kinh nghiệm chung, **cần hiệu chỉnh trên video có nhãn của bạn**.

## Triển khai nhẹ, Benchmark, Làm mượt & Bỏ khung

### Chọn định dạng model theo thiết bị biên
| Thiết bị | Định dạng khuyến nghị | Lệnh xuất |
|---|---|---|
| Laptop / PC CPU | ONNX (`--backend onnx`) | `python scripts/export_model.py --weights models/best.pt --format onnx` |
| Intel CPU / NUC | OpenVINO | `python scripts/export_model.py --weights models/best.pt --format openvino` |
| Raspberry Pi 4/5 | ONNX (CPU) hoặc TFLite | `python scripts/export_model.py --weights models/best.pt --format onnx --imgsz 320` |
| NVIDIA Jetson | TensorRT (`engine`) | `python scripts/export_model.py --weights models/best.pt --format engine --half` |

Cài runtime nhẹ (không cần PyTorch/ultralytics): `pip install -r requirements-edge.txt`, sau đó chạy `python -m drowsy --backend onnx`.

### Benchmark & Profiling
```bash
# Đo hiệu năng các backend khả dụng (thoát mã 1 nếu không đạt >= 15 FPS)
python scripts/benchmark.py --frames 100 --min-fps 15 --out bench.csv

# Bật profiler từng chặng khi chạy CLI
python -m drowsy --backend mediapipe --profile-perf profile.json
```

| Thiết bị | Backend | Độ phân giải | FPS (đo thực tế) | p95 (ms) |
|---|---|---|---|---|
| PC / Laptop CPU | mediapipe | 640×480 | *(điền sau khi chạy benchmark)* | |
| PC / Laptop CPU | onnx | 640×480 | *(điền sau khi chạy benchmark)* | |
| Raspberry Pi 5 | onnx | 320×320 | *(điền sau khi chạy benchmark)* | |

### Làm mượt & Bỏ khung thích nghi (mặc định tắt)
- `smoothing.enabled: true` (`ema` hoặc `kalman`): giảm rung hộp và ổn định nhãn qua bỏ phiếu đa số, giới hạn độ trễ thêm `<= max_added_latency_s`.
- `scheduler.enabled: true`: tự bỏ tối đa `max_skip` khung khi suy luận chậm hơn `target_fps`, **không bao giờ bỏ khung khi `Level >= WARNING`** và giới hạn khung cũ trong `max_stale_s`.

## Clip sự kiện, Tiếng Việt có dấu, Gợi ý nghỉ ngơi & Kênh thông báo

### Clip sự kiện & quyền riêng tư (`ClipCfg`, mặc định tắt)
- Bắt buộc truyền **đồng thời** `--save-clips` và `--i-consent`; thiếu một trong hai hệ thống sẽ từ chối ghi video.
  ```bash
  python -m drowsy --backend mediapipe --save-clips --i-consent --clip-blur-face --clip-retention-days 7
  ```
- Lưu `5s` trước + `5s` sau sự kiện `DANGER` (cooldown 60s) vào `clips/<session>/` kèm sidecar `.json` (không chứa PII). Tự động dọn clip quá hạn / vượt `--clip-max-gb`.

### Giao diện tiếng Việt có dấu (`UiCfg`)
- Mặc định `ui.language: en` để giữ hành vi cũ. Bật tiếng Việt bằng `--lang vi` hoặc `ui.language: vi` trong `configs/default.yaml`.
- Dùng Pillow để vẽ font hệ thống (hoặc `ui.font_path`); nếu thiếu Pillow hoặc font sẽ tự động rơi về chữ không dấu (`strip_accents` + `cv2.putText`), không lỗi.

### Gợi ý nghỉ ngơi (`RestCfg`)
- Theo dõi thời gian lái liên tục (mặc định gợi ý sau `120` phút, tự đặt lại khi nghỉ `>= 10` phút), ngáp liên tục (`>= 3` lần/10 phút) hoặc điểm buồn ngủ cao lặp lại. Hiển thị banner nhẹ (không bíp dồn dập), nhấn **`r`** để bỏ qua.

### Kênh thông báo (`NotifyCfg`, mặc định tắt)
- Chạy trên luồng nền không chặn, có `dedupe_s`, `max_per_hour`, retry + backoff. Payload chỉ gồm `t`, `level`, `reasons`, `score`, `device_id` tùy chọn (**không** gửi ảnh/clip).
- Thử trước không gửi ra ngoài: `python -m drowsy --backend mediapipe --notify-dry-run`.
- **Biến môi trường cho bí mật (KHÔNG ghi vào YAML/log)**:
  - Webhook: `DROWSY_WEBHOOK_URL`
  - Telegram: `DROWSY_TELEGRAM_TOKEN`, `DROWSY_TELEGRAM_CHAT_ID`
- **MQTT / GPIO** (tùy chọn `pip install -r requirements-notify.txt`):
  - Sơ đồ nối dây Raspberry Pi (BCM): `GPIO 17` -> điện trở 220Ω -> cực dương LED -> `GND`; `GPIO 27` -> chân dương còi chủ động (active buzzer) -> `GND`.

## Quy trình đánh giá đầy đủ, Regression & Theo dõi thí nghiệm

1. **Đánh giá & vẽ đường cong FROC/PR**:
   ```bash
   python scripts/evaluate_events.py --log out.csv --labels labels.csv \
       --curves --param warn_closed_s --grid 0.5:2.0:7 --max-fp-per-hour 2 \
       --curves-csv curves.csv --curves-html curves.html
   ```
2. **Báo cáo công bằng theo điều kiện** (`conditions.csv`: `start_s,end_s,condition`):
   ```bash
   python scripts/evaluate_events.py --log out.csv --labels labels.csv \
       --by-condition conditions.csv --min-events 5 --condition-html by_cond.html
   ```
3. **Kiểm thử hồi quy (Regression) & CI**:
   ```bash
   python scripts/run_regression.py
   ```
   - Mọi thay đổi ngưỡng hoặc logic làm giảm F1 hoặc tăng FP/giờ vượt dung sai trong `tests/regression/manifest.yaml` sẽ khiến `run_regression.py` thoát mã 1.
   - Chỉ cập nhật `tests/regression/baseline.json` có chủ đích bằng `python scripts/run_regression.py --update-baseline` (bị chặn tự động trong môi trường `CI=true`).
   - GitHub Actions CI (`.github/workflows/ci.yml`) chạy trên Python 3.10 & 3.11 với bộ thư viện nhẹ (`numpy`, `opencv-python-headless`, `PyYAML`).
4. **Đánh số phiên bản dữ liệu & theo dõi thí nghiệm**:
   - `split_dataset.py` tự động sinh `MANIFEST.json` (`version: drowsy_v{N}_{YYYYmmdd}`, `dataset_hash`).
   - Huấn luyện kèm theo dõi tùy chọn:
     ```bash
     python scripts/train.py --data datasets/drowsy/data.yaml --tracker tensorboard
     # Xem TensorBoard: tensorboard --logdir runs/drowsy
     ```
   - `train.py` và `tune_threshold.py` ghi `models/best.json`; khi chạy `--backend yolo`, hệ thống sẽ tự in phiên bản dataset/model lúc khởi động.

## Độ bền theo điều kiện (Ánh sáng, Kính, Chọn tài xế, Hiệu chỉnh thích nghi)

### Điều kiện ánh sáng (`LightingCfg`, mặc định tắt)
- Khi bật `lighting.enabled: true`, `LightingManager` phân loại khung hình thành `DAY` / `LOW` / `IR` (có hysteresis `mode_hold_s = 2.0s`), áp dụng tiền xử lý **CLAHE** khi thiếu sáng/hồng ngoại và tạm thời dịch ngưỡng `ear_thresh` / `yolo.conf` mà không làm thay đổi cấu hình gốc.

### Kính & kính râm (`EyewearCfg`)
- **Kính thường (`glasses`)**: giữ nguyên `eyes_reliable = True`, không ảnh hưởng phát hiện nhắm mắt.
- **Kính râm (`sunglasses`)**: MediaPipe dùng heuristic so sánh độ sáng/độ biến thiên vùng mắt với vùng má; YOLO tự nhận nếu model được train với bộ 7 lớp mở rộng (`EXTENDED_CLASS_NAMES`: chạy `scripts/split_dataset.py --classes extended`).
- Khi kính râm ổn định `>= eyewear_hold_s` (`3.0s`): đặt `eyes_reliable = False`, tạm bỏ qua tín hiệu mắt (`EYES_CLOSED`, `PERCLOS`, chớp mắt), giữ nguyên gật gù/ngáp, hiển thị `EYES_OCCLUDED_SUNGLASSES`. Nếu kéo dài không có cả tín hiệu đầu lẫn miệng, hiển thị cảnh báo nhẹ `EYES_NOT_MONITORED`.

### Chọn đúng tài xế (`DriverSelectCfg`)
- `DriverSelector` ưu tiên khuôn mặt nằm trong `driver_roi`, sau đó diện tích lớn nhất, và bám dính tài xế cũ theo IoU (chỉ chuyển sang người khác khi tốt hơn liên tục `>= switch_hold_s = 2.0s`). Các khuôn mặt hành khách được vẽ viền xám mờ; chỉ đặt `mediapipe.max_num_faces > 1` khi muốn theo dõi nhiều mặt.

### Hiệu chỉnh thích nghi (`AdaptiveCfg`, mặc định tắt)
- Khi bật `adaptive.enabled: true`, `AdaptiveBaseline` cập nhật chậm ngưỡng EAR (hoặc `yolo.conf` p95) **chỉ khi** tài xế đang `OK`, mắt mở ổn định, `eyes_reliable = True` và nhìn thẳng (`|yaw| <= 15°`). Không bao giờ học lúc đang cảnh báo và luôn chặn độ trôi trong `±max_drift` (`0.05`).

## Chớp mắt chậm, Phân loại mất mặt & Điểm buồn ngủ

### Chớp mắt chậm (Slow Blink)
- Mỗi lần nhắm mắt kết thúc được phân loại theo thời lượng (`TemporalCfg`): chớp nhanh `[0.05, 0.30s)`, chớp chậm `[0.30, 1.00s)`, nhắm dài `>= 1.00s` (vi ngủ).
- Cảnh báo `WARNING` (`SLOW_BLINK`) khi có `>= 3` lần chớp chậm trong 60s hoặc thời lượng chớp trung bình `> 0.35s` (tối thiểu 5 mẫu).

### Phân loại mất mặt & che khuất
- Khi mất mặt `>= no_face_warn_s`, hệ thống phân loại vào `State.occlusion` và lý do `NO_FACE:<LOẠI>`:
  - `CAMERA_BLOCKED`: khung hình tối (`brightness < 25`) hoặc đồng nhất (`contrast < 10`).
  - `FACE_TURNED_AWAY`: mất mặt ngay sau khi góc quay đầu `|yaw| > 50°`.
  - `FACE_LOST`: các trường hợp mất mặt còn lại.
- `MOUTH_OCCLUDED`: có mặt và mắt nhưng không xác định được miệng liên tục `>= 5s` (chỉ mang tính thông tin, **không** nâng mức cảnh báo và tạm bỏ qua đếm ngáp).

### Điểm buồn ngủ & chế độ quyết định (`ScoreCfg`)
- `DrowsinessScorer` tổng hợp các dấu hiệu (PERCLOS, `closed_s`, chớp chậm, ngáp, gật đầu, tần suất & thời lượng chớp) thành điểm **0–100**, có làm mượt EMA và **sàn cấp tính >= 85** khi nhắm mắt/cúi đầu đạt ngưỡng `DANGER`.
- `score.decision_mode`:
  - `rules` (**mặc định**): giữ nguyên hành vi luật cũ.
  - `score`: quyết định `WARNING`/`DANGER` theo ngưỡng `score_warn=40` / `score_danger=70` kèm hysteresis.
  - `hybrid`: lấy mức cao hơn giữa `rules` và `score`.
- Huấn luyện trọng số từ log (tùy chọn `pip install -r requirements-ml.txt`):
  ```bash
  python scripts/train_score_model.py --logs log1.csv log2.csv --labels lbl1.csv lbl2.csv --out models/score_weights.json
  ```
  > **Cảnh báo**: dữ liệu ít rất dễ bị overfit. Chỉ nên bật `decision_mode: score|hybrid` hoặc nạp `learned_weights_path` khi đã kiểm chứng trên tập test vượt baseline luật theo cả FP/giờ và recall.

## Dashboard Streamlit, Hồ sơ tài xế & Báo cáo chuyến đi

### Cài đặt & khởi chạy Dashboard
```bash
pip install -r requirements-dashboard.txt
streamlit run dashboard/streamlit_app.py
```

### Bố cục Dashboard
- **Thanh bên (Sidebar)**: chọn nguồn đầu vào (chỉ số Webcam hoặc tải video lên), chọn backend (`mediapipe`/`yolo`), quản lý hồ sơ tài xế (chọn/nạp/lưu/xóa), thanh trượt chỉnh ngưỡng theo thời gian thực (EAR/MAR hoặc conf YOLO, thời gian nhắm mắt, PERCLOS, góc gật đầu/mất tập trung), nút **Bắt đầu**, **Dừng**, **Hiệu chỉnh 6s**, **Tắt âm**, **Tạm dừng âm (Ack)**.
- **Tab "Giám sát trực tiếp"**: thanh banner trạng thái có màu (`OK` xanh / `WARNING` cam / `DANGER` đỏ / `SYSTEM FAULT` tím), khung video trực tiếp có vẽ hộp nhận diện, bảng chỉ số (`Nhắm mắt`, `PERCLOS`, `Chớp mắt/phút`, `Số ngáp`, `Số lần gật`, `FPS`) và biểu đồ đường cuộn thời gian thực cho EAR, PERCLOS, Pitch.
- **Tab "Báo cáo"**: danh sách các file `reports/*.json`, chỉ số tổng hợp chuyến đi, bảng sự kiện cảnh báo và nút tải báo cáo HTML tự chứa (có biểu đồ SVG).

### Hồ sơ người dùng (`profiles/<tên>.yaml`)
- Mỗi tài xế có thể lưu riêng bộ ngưỡng EAR/MAR/tư thế đầu sau khi hiệu chỉnh. Tên hồ sơ chỉ cho phép chữ cái, số, `_`, `-` (tối đa 40 ký tự, tự động chặn path traversal).
- Chạy qua CLI với hồ sơ riêng:
  ```bash
  python -m drowsy --backend mediapipe --profile tai_xe_01 --report
  ```
  Nhấn phím `s` sẽ lưu trực tiếp vào `profiles/tai_xe_01.yaml`; nhấn phím `a` tạm dừng âm thanh trong `ack_pause_s` giây (cảnh báo `DANGER` mới vẫn kích hoạt ngay).

### Quy trình đầu-cuối (End-to-End)
1. **Thu dữ liệu** (`scripts/collect_data.py --mode capture --i-consent`) & duyệt nhãn (`scripts/review_labels.py`).
2. **Chia tập 80/10/10 theo phiên** (`scripts/split_dataset.py --group-regex "^(.+?)_frame"`).
3. **Huấn luyện YOLOv8n** (`scripts/train.py` hoặc `notebooks/train_colab.ipynb`) & tinh chỉnh ngưỡng (`scripts/tune_threshold.py`).
4. **Đánh giá theo sự kiện & quét ngưỡng** (`scripts/evaluate_events.py --sweep`).
5. **Vận hành trên CLI hoặc Dashboard** (`streamlit run dashboard/streamlit_app.py`) kèm hồ sơ tài xế và báo cáo chuyến đi.

## Quy trình thu dữ liệu

> **Quyền riêng tư & đồng ý**: Chỉ thu thập hình ảnh khi người được ghi hình đã đồng ý rõ ràng. Mọi chế độ của `scripts/collect_data.py` đều **bắt buộc** cờ `--i-consent`; ảnh lưu cục bộ trong `datasets/raw/` (được loại khỏi git) và có thể bật `--blur-background` để làm mờ bối cảnh xung quanh khuôn mặt.

1. **Thu thập & sinh pseudo-label bằng MediaPipe**:
   ```bash
   python scripts/collect_data.py --mode capture --i-consent --session subject01
   ```
   Phím tắt: `space` bật/tắt ghi · `1..4` gắn nhãn phiên (`alert`/`drowsy`/`yawn`/`talk`, ghi vào `sessions_<session>.csv`) · `q` thoát.
2. **Duyệt và sửa nhanh nhãn**:
   ```bash
   python scripts/review_labels.py --images datasets/raw/images --labels datasets/raw/labels
   ```
   Phím tắt: `n/p` chuyển ảnh · click chuột chọn box · `1..5` đổi lớp · `s` lưu · `d` (2 lần) xóa ảnh+nhãn · `q` thoát.
3. **Chia tập train/val/test (80/10/10 theo nhóm phiên)**:
   ```bash
   python scripts/split_dataset.py --images datasets/raw/images --labels datasets/raw/labels \
       --out datasets/drowsy --ratios 0.8 0.1 0.1 --group-regex "^(.+?)_frame"
   ```
4. **Huấn luyện trên Colab/Kaggle & tinh chỉnh ngưỡng**:
   ```bash
   python scripts/train.py --data datasets/drowsy/data.yaml --epochs 100 --imgsz 640 --batch 32 --device 0
   python scripts/tune_threshold.py --weights models/best.pt --data datasets/drowsy/data.yaml
   ```
5. **Đánh giá & thu bổ sung dữ liệu khó (Active Learning / Hard Negative)**:
   - Chọn khung hình model YOLO không chắc chắn hoặc bất đồng với MediaPipe:
     ```bash
     python scripts/collect_data.py --mode uncertain --i-consent --source clip.mp4
     ```
   - Trích khung hình từ các đoạn báo nhầm (FP) sau khi chạy `evaluate_events.py`:
     ```bash
     python scripts/collect_data.py --mode falsealarm --i-consent --log out.csv --labels labels.csv --video clip.mp4
     ```

## Tư thế đầu (Gật gù & Mất tập trung)

Backend `mediapipe` ước lượng 3 góc `(pitch, yaw, roll)` theo độ bằng `cv2.solvePnP` từ 6 điểm mốc FaceMesh (mũi, cằm, khóe mắt ngoài, khóe miệng) kết hợp làm mượt EMA (`mediapipe.head_pose_alpha`). **Lưu ý**: backend `yolo` hiện chưa ước lượng tư thế đầu (`head_* = None`).

- **Quy ước dấu**:
  - `pitch > 0`: cúi đầu xuống; `pitch < 0`: ngẩng đầu lên.
  - `yaw > 0`: quay mặt sang phải của người dùng (theo góc nhìn thẳng camera); `yaw < 0`: quay sang trái.
  - `roll`: độ nghiêng đầu sang trái/phải.
- **Hiệu chỉnh tư thế trung tính**: nhấn phím `c` và nhìn thẳng trong 6 giây để lưu `pitch0`, `yaw0` (nhấn `s` để ghi vào `configs/default.yaml`). Bộ theo dõi luôn tính góc **tương đối** so với `(pitch0, yaw0)`.
- **Ngưỡng mặc định trong `configs/default.yaml`**:
  - `temporal.nod_pitch_deg` (`20°`), `nod_min_s` (`0.4s`), `nod_window_s` (`60s`), `nod_warn_count` (`3` lần -> `WARNING`, reason `HEAD_NOD`).
  - `temporal.head_down_warn_s` (`2.0s` -> `WARNING`), `head_down_danger_s` (`4.0s` -> `DANGER`, reason `HEAD_NOD`).
  - `temporal.distract_yaw_deg` (`35°`), `distract_warn_s` (`3.0s` -> `WARNING`, reason `DISTRACTED`, phân biệt với buồn ngủ).
- **Hạn chế**:
  - Camera đặt quá lệch (góc gắn > 25–30° so với mặt phẳng thẳng) làm giảm độ chính xác; luôn nên chạy hiệu chỉnh `c` sau khi cố định camera.
  - Đội mũ lưỡi trai sụp sâu, đeo khẩu trang hoặc che cằm/mắt có thể làm lệch 6 điểm mốc 2D và tăng nhiễu góc.

## Đánh giá mô hình

Quy trình đánh giá chất lượng cảnh báo ở mức **sự kiện** trên video có nhãn:

1. **Quay video kiểm thử** (diễn tập an toàn: chớp mắt bình thường, nhắm mắt kéo dài, ngáp, nói chuyện, đeo kính).
2. **Ghi file nhãn sự kiện** dạng CSV với 3 cột `start_s,end_s,event` (`event` thuộc `drowsy`, `yawn`, `microsleep`), ví dụ xem `tests/fixtures/labels_example.csv`:
   ```csv
   start_s,end_s,event
   10.0,13.0,microsleep
   25.0,27.5,drowsy
   40.0,42.0,yawn
   ```
3. **Chạy sinh log CSV trên video hiệu chỉnh (validation) — không dùng tập test để chọn ngưỡng**:
   ```bash
   python -m drowsy --backend mediapipe --source val_clip.mp4 --no-display --log out_mp.csv
   python -m drowsy --backend yolo --source val_clip.mp4 --no-display --log out_yolo.csv
   ```
4. **Đánh giá theo sự kiện (Precision / Recall / F1, độ trễ, FP/giờ) & xuất báo cáo**:
   ```bash
   python scripts/evaluate_events.py --log out_yolo.csv --labels val_labels.csv \
       --out report.json --out-html report.html
   ```
5. **Hiệu chỉnh ngưỡng trên tập validation/hiệu chỉnh (không đoán tay và không dùng tập test)**:
   - Quét lưới ngưỡng thời gian (`TemporalCfg`) bằng `replay` trên log validation:
     ```bash
     python scripts/evaluate_events.py --log out_yolo.csv --labels val_labels.csv \
         --sweep sweep_results.csv --max-fp-per-hour 2
     ```
   - Tinh chỉnh ngưỡng confidence YOLO theo từng lớp trên split `val` bằng `scripts/tune_threshold.py`.
   - Sau khi chốt ngưỡng, chỉ chạy `evaluate_events.py` **một lần cuối** trên tập video `test` độc lập để báo cáo. Lưu ý: các fixture/regression tổng hợp (`tests/regression/`) chỉ kiểm chứng logic `DrowsinessMonitor`, **không** chứng minh độ chính xác YOLO ngoài thực tế.
6. **So sánh hai backend hoặc hai cấu hình** trên cùng file nhãn:
   ```bash
   python scripts/evaluate_events.py --compare log_mediapipe.csv log_yolo.csv --labels labels.csv
   ```
7. **Chạy toàn bộ kiểm thử tự động**:
   ```bash
   python tests/run_all.py
   ```

## Quyết định thiết kế

- **Giai đoạn 1 (Đánh giá theo sự kiện)**:
  - Nhãn và dự đoán được ghép tham lam 1-1 theo thứ tự thời gian; độ trễ phát hiện tính bằng `pred.start_s - label.start_s` (có thể âm nếu cảnh báo kích hoạt sớm trong biên `tolerance`).
  - Các chỉ số tách theo từng loại `event` báo cáo `Count`, `TP`, `FN`, `Recall` và thống kê độ trễ (vì báo nhầm `FP` không gắn với loại sự kiện ground-truth cụ thể; `Precision`, `F1` và `FP/giờ` báo cáo ở mức tổng hợp).
  - Hàm `replay()` tái tạo `Observation` từ các cột `face`, `eyes_closed`, `mouth_open`, `eye_score` trong log CSV để quét lưới ngưỡng `TemporalCfg` nhanh mà không cần chạy lại detector.
- **Giai đoạn 2 (Tư thế đầu)**:
  - `Observation.head_pitch`/`head_yaw` lưu góc đã làm mượt theo hệ tọa độ camera, còn `DrowsinessMonitor` trừ đi `(pitch0, yaw0)` để tính góc tương đối; nhờ vậy có thể hiệu chỉnh lại nhiều lần mà không bị cộng dồn độ lệch.
  - Dấu hiệu tư thế đầu chạy độc lập với trạng thái mắt (vẫn phát hiện gật gù/mất tập trung ngay cả khi `eyes_closed` là `None` do kính che).
- **Giai đoạn 3 (Thu dữ liệu & pseudo-label)**:
  - Lọc khung trùng dùng sai khác trung bình tuyệt đối trên ảnh xám thu nhỏ `64x64` (`collect.min_frame_diff = 4.0`) để nhanh và ổn định theo độ phân giải.
  - Phím `d` trong `review_labels.py` yêu cầu nhấn 2 lần liên tiếp để xác nhận xóa nhằm tránh xóa nhầm ảnh.
- **Giai đoạn 4 (Dashboard, hồ sơ, báo cáo, cảnh báo thông minh)**:
  - Tách vòng đời xử lý khung hình vào `drowsy/session.py` (`DetectionSession`) để CLI và Dashboard dùng chung logic detector/monitor/alerter/báo cáo.
  - Báo cáo chuyến đi (`reports/*.json`) chỉ ghi số liệu sự kiện và chuỗi PERCLOS mỗi 5 giây, tuyệt đối không lưu ảnh hay video người dùng.
  - Cảnh báo bậc 3 dùng `pyttsx3` (lazy import) nên nếu chưa cài thì hệ thống vẫn phát tiếng bíp leo thang bình thường mà không lỗi.
- **Giai đoạn 9 (Hiệu năng & thiết bị biên)**:
  - Do cờ `--profile` đã dùng cho hồ sơ tài xế ở Giai đoạn 4, cờ bật đo hiệu năng trên CLI đặt là `--profile-perf [profile.json]` để giữ 100% tương thích ngược.

## Lộ trình nâng cấp

1. Thu video có nhãn (ngủ gật diễn tập an toàn, ngáp, nói chuyện, đeo kính) → viết script tính precision/recall ở mức *sự kiện* từ file `--log`.
2. Nếu phân biệt mở/nhắm mắt chưa đủ tốt: để YOLO chỉ phát hiện `face/eye/mouth`, cắt vùng mắt rồi dùng bộ phân loại nhỏ (mở/nhắm).
3. Thêm ước lượng tư thế đầu (gật gù) làm dấu hiệu thứ tư.
4. Đóng gói giao diện (PySide6/Streamlit) và chạy trên thiết bị biên (ONNX/TensorRT).

> Đây là hệ thống hỗ trợ, không thay thế việc nghỉ ngơi khi lái xe. Cần thử nghiệm kỹ trước khi dùng trong xe thật.
