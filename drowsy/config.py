from __future__ import annotations

import dataclasses as dc
from pathlib import Path

import yaml


@dc.dataclass
class YoloCfg:
    weights: str = "models/best.pt"
    imgsz: int = 640
    iou: float = 0.5
    device: str = ""  # "" = tự chọn, "cpu", "0" (GPU đầu tiên)
    head_pose: bool = False  # True = kết hợp ước lượng tư thế đầu (gật gù / quay đầu) bằng FaceMesh nhẹ
    # Ngưỡng tin cậy theo từng lớp. Chạy scripts/tune_threshold.py để tự tìm từ tập val.
    conf: dict = dc.field(default_factory=lambda: {
        "face": 0.50, "eye_open": 0.40, "eye_closed": 0.40,
        "mouth_closed": 0.40, "yawn": 0.50,
    })


@dc.dataclass
class MediaPipeCfg:
    ear_thresh: float = 0.21       # EAR < ngưỡng => mắt nhắm
    mar_thresh: float = 0.60       # MAR > ngưỡng => miệng há (ứng viên ngáp)
    calib_ear_ratio: float = 0.70  # ngưỡng EAR = median(EAR mắt mở) * tỉ lệ này
    calib_duration_s: float = 6.0
    head_pose_alpha: float = 0.40  # hệ số làm mượt EMA cho góc đầu
    pitch0: float = 0.0            # góc pitch trung tính sau hiệu chỉnh (độ)
    yaw0: float = 0.0              # góc yaw trung tính sau hiệu chỉnh (độ)
    max_num_faces: int = 1         # số mặt tối đa (mặc định 1 = hành vi cũ)


@dc.dataclass
class TemporalCfg:
    window_s: float = 60.0              # cửa sổ tính PERCLOS / tần suất chớp mắt
    perclos_min_window_s: float = 15.0  # chưa đủ dữ liệu thì chưa đánh giá PERCLOS
    eye_gap_tol_s: float = 0.15         # mắt "mở" thoáng qua < ngưỡng vẫn tính là nhắm liên tục
    blink_min_s: float = 0.05
    blink_max_s: float = 0.50           # nhắm lâu hơn mức này không còn là chớp mắt
    warn_closed_s: float = 1.0
    danger_closed_s: float = 2.0
    perclos_warn: float = 0.15
    perclos_danger: float = 0.30
    blink_rate_high: float = 35.0       # lần/phút
    mouth_gap_tol_s: float = 0.30
    yawn_min_s: float = 1.5             # há miệng liên tục tối thiểu để tính 1 cái ngáp
    yawn_window_s: float = 300.0
    yawn_warn_count: int = 2
    no_face_warn_s: float = 3.0
    clear_s: float = 3.0                # phải ổn định thấp hơn ngần này giây mới hạ mức cảnh báo
    # Tư thế đầu: gật gù & mất tập trung
    head_gap_tol_s: float = 0.25        # dung sai gián đoạn ngắn cho chuỗi cúi/quay đầu
    nod_pitch_deg: float = 20.0         # pitch tương đối >= ngưỡng => đang cúi đầu
    nod_min_s: float = 0.4              # cúi liên tục >= ngưỡng => tính 1 lần gật
    nod_window_s: float = 60.0          # cửa sổ đếm số lần gật đầu
    nod_warn_count: int = 3             # >= số lần gật trong cửa sổ => WARNING
    head_down_warn_s: float = 2.0       # cúi liên tục => WARNING
    head_down_danger_s: float = 4.0     # cúi liên tục => DANGER
    distract_yaw_deg: float = 35.0      # |yaw tương đối| >= ngưỡng => quay đi
    distract_warn_s: float = 3.0        # quay đi liên tục => WARNING (DISTRACTED)
    # Chớp mắt chậm (slow blink)
    fast_blink_max_s: float = 0.30      # chớp nhanh: [blink_min_s, fast_blink_max_s)
    slow_blink_max_s: float = 1.00      # chớp chậm: [fast_blink_max_s, slow_blink_max_s)
    slow_blink_warn_count: int = 3      # >= số chớp chậm trong window_s => WARNING
    blink_dur_warn_s: float = 0.35      # thời lượng chớp TB > ngưỡng => WARNING
    blink_dur_min_samples: int = 5      # tối thiểu số mẫu chớp để đánh giá thời lượng TB
    # Phân loại che khuất / mất mặt
    blocked_brightness: float = 25.0    # độ sáng trung bình < ngưỡng => CAMERA_BLOCKED
    blocked_contrast: float = 10.0      # độ tương phản (std) < ngưỡng => CAMERA_BLOCKED
    turned_yaw_deg: float = 50.0        # |yaw| ngay trước khi mất mặt > ngưỡng => FACE_TURNED_AWAY
    turned_yaw_memory_s: float = 3.0    # nhớ yaw gần nhất trong ngần này giây
    mouth_occl_s: float = 5.0           # mouth_open=None liên tục (có mặt+mắt) => MOUTH_OCCLUDED


@dc.dataclass
class ScoreCfg:
    decision_mode: str = "rules"        # "rules" (mặc định) | "score" | "hybrid"
    alpha: float = 0.35                 # hệ số làm mượt EMA cho điểm 0-100
    score_warn: float = 40.0
    score_danger: float = 70.0
    acute_danger_floor: float = 85.0    # sàn cấp tính khi closed_s >= danger_closed_s
    learned_weights_path: str = ""      # đường dẫn tùy chọn tới models/score_weights.json
    weights: dict = dc.field(default_factory=lambda: {
        "perclos": 0.25,
        "closed_s": 0.30,
        "slow_blink": 0.12,
        "yawn": 0.10,
        "nod": 0.13,
        "blink_rate": 0.05,
        "blink_dur": 0.05,
    })


@dc.dataclass
class AlertCfg:
    sound: bool = True
    warn_cooldown_s: float = 6.0
    danger_cooldown_s: float = 2.5
    escalate_s: float = 10.0          # DANGER kéo dài >= ngưỡng => leo thang bậc 3 (+ TTS nếu có)
    max_alerts_per_10min: int = 8     # giới hạn số lần WARNING trong 10 phút (DANGER không giới hạn)
    ack_pause_s: float = 30.0         # nhấn 'a' tạm dừng âm trong ngần này giây (DANGER mới phá tạm dừng)
    fault_no_frame_s: float = 3.0     # không đọc được khung > ngưỡng => SYSTEM FAULT
    min_fps: float = 5.0              # FPS < ngưỡng kéo dài => SYSTEM FAULT
    low_fps_fault_s: float = 5.0      # thời gian FPS thấp liên tục để báo SYSTEM FAULT
    fault_cooldown_s: float = 10.0    # giãn cách tiếng báo lỗi hệ thống
    tts_enabled: bool = True          # dùng pyttsx3 khi leo thang bậc 3 (bỏ qua êm nếu chưa cài)


@dc.dataclass
class CollectCfg:
    out_dir: str = "datasets/raw"
    every: int = 5                      # chỉ lưu mỗi N khung hình
    min_frame_diff: float = 4.0         # ngưỡng chênh lệch trung bình (0..255) để bỏ khung trùng
    uncertain_low: float = 0.30         # cận dưới độ tin cậy cho active learning
    uncertain_high: float = 0.55        # cận trên độ tin cậy cho active learning
    conflict_conf: float = 0.30         # ngưỡng mâu thuẫn khi eye_open và eye_closed cùng xuất hiện
    max_per_minute: int = 30            # giới hạn số khung lưu mỗi phút ở chế độ uncertain
    min_box_size_norm: float = 0.005    # bỏ box suy biến có kích thước chuẩn hóa nhỏ hơn ngưỡng


@dc.dataclass
class LightingCfg:
    enabled: bool = False               # mặc định tắt để giữ hành vi cũ
    low_threshold: float = 65.0         # median độ sáng < ngưỡng => LOW
    ir_channel_diff_max: float = 5.0    # độ lệch trung bình giữa các kênh B/G/R <= ngưỡng => IR
    mode_hold_s: float = 2.0            # thời gian ổn định tối thiểu để chuyển chế độ (hysteresis)
    clip_limit: float = 2.0             # tham số CLAHE
    tile_grid: int = 8                  # kích thước lưới CLAHE
    overrides: dict = dc.field(default_factory=lambda: {
        "LOW": {"ear_offset": -0.01, "yolo_conf_offset": -0.05},
        "IR": {"ear_offset": -0.015, "yolo_conf_offset": -0.05},
    })


@dc.dataclass
class EyewearCfg:
    eyewear_hold_s: float = 3.0                # kính râm ổn định >= ngưỡng => eyes_reliable=False
    sunglasses_brightness_ratio: float = 0.55  # tỉ lệ sáng vùng mắt / vùng má < ngưỡng => kính râm
    sunglasses_max_std: float = 25.0           # độ lệch chuẩn vùng mắt thấp (tối đều)
    not_monitored_s: float = 5.0               # mắt không tin cậy + không có đầu/miệng => EYES_NOT_MONITORED


@dc.dataclass
class DriverSelectCfg:
    driver_roi: list = dc.field(default_factory=lambda: [0.0, 0.0, 1.0, 1.0])  # [x1,y1,x2,y2] chuẩn hóa
    switch_hold_s: float = 2.0                 # ứng viên mới phải tốt hơn liên tục >= ngưỡng mới đổi
    iou_sticky_min: float = 0.25               # IoU tối thiểu để dính tài xế cũ


@dc.dataclass
class AdaptiveCfg:
    enabled: bool = False               # mặc định tắt
    alpha: float = 0.02                 # tốc độ học EMA chậm
    learn_s: float = 10.0               # thời gian khởi động trước khi áp dụng
    max_drift: float = 0.05             # chặn trôi tối đa quanh giá trị gốc
    ear_min: float = 0.12
    ear_max: float = 0.30
    yolo_conf_min: float = 0.20
    yolo_conf_max: float = 0.80
    max_yaw_deg: float = 15.0           # chỉ học khi tài xế nhìn thẳng
    yolo_margin: float = 0.05           # biên cộng thêm vào p95 của conf bình thường


@dc.dataclass
class ClipCfg:
    enabled: bool = False               # mặc định tắt; cần đồng thời --save-clips và --i-consent
    out_dir: str = "clips"
    pre_s: float = 5.0
    post_s: float = 5.0
    clip_cooldown_s: float = 60.0
    max_buffer_mb: float = 32.0
    blur_face: bool = False
    retention_days: int = 7
    max_gb: float = 1.0
    fps: float = 15.0


@dc.dataclass
class UiCfg:
    language: str = "en"                # "en" (mặc định giữ hành vi cũ) | "vi"
    font_path: str = ""                 # để trống = tự tìm font hệ thống
    font_size: int = 18


@dc.dataclass
class RestCfg:
    enabled: bool = True                # chỉ hiển thị banner gợi ý nhẹ, không thay đổi Level
    suggest_after_min: float = 120.0
    break_reset_min: float = 10.0
    rest_yawn_window_min: float = 10.0
    rest_yawn_count: int = 3
    rest_score_thresh: float = 60.0
    rest_score_events: int = 3
    rest_score_window_min: float = 30.0
    rest_cooldown_min: float = 20.0


@dc.dataclass
class NotifyCfg:
    enabled: bool = False               # mặc định tắt, không gửi dữ liệu ra ngoài
    min_level: str = "DANGER"           # "WARNING" | "DANGER"
    dedupe_s: float = 30.0
    max_per_hour: int = 12
    timeout_s: float = 5.0
    max_retries: int = 2
    device_id: str = ""                 # mã thiết bị/tài xế tùy chọn
    dry_run: bool = False
    webhook_url: str = ""               # hoặc đặt qua biến môi trường DROWSY_WEBHOOK_URL
    telegram_enabled: bool = False      # token/chat_id CHỈ lấy từ biến môi trường DROWSY_TELEGRAM_*
    mqtt_enabled: bool = False
    mqtt_broker: str = ""
    mqtt_port: int = 1883
    mqtt_topic: str = "drowsy/alerts"
    gpio_enabled: bool = False
    gpio_led_pin: int = 17
    gpio_buzzer_pin: int = 27


@dc.dataclass
class OnnxCfg:
    weights: str = "models/best.onnx"
    imgsz: int = 640
    iou: float = 0.5
    providers: list = dc.field(default_factory=lambda: ["cpu"])  # cpu|cuda|openvino|coreml|tensorrt
    num_threads: int = 0                # 0 = tự chọn bởi onnxruntime
    head_pose: bool = False             # True = kết hợp ước lượng tư thế đầu (gật gù / quay đầu)
    conf: dict = dc.field(default_factory=lambda: {
        "face": 0.50, "eye_open": 0.40, "eye_closed": 0.40,
        "mouth_closed": 0.40, "yawn": 0.50,
    })


@dc.dataclass
class SmoothingCfg:
    enabled: bool = False               # mặc định tắt
    method: str = "ema"                 # "ema" | "kalman"
    alpha: float = 0.50                 # hệ số EMA cho tọa độ hộp
    label_vote_n: int = 3               # số khung bỏ phiếu đa số ổn định nhãn
    max_added_latency_s: float = 0.20   # độ trễ tối đa cho phép thêm vào sự kiện nhắm mắt


@dc.dataclass
class SchedulerCfg:
    enabled: bool = False               # mặc định tắt
    target_fps: float = 15.0
    max_skip: int = 2                   # tối đa bỏ N khung liên tiếp khi quá tải
    max_stale_s: float = 0.40           # giới hạn thời gian dùng lại khung cũ
    ema_alpha: float = 0.30


@dc.dataclass
class ProfilerCfg:
    enabled: bool = False               # mặc định tắt (overhead = 0)
    out_path: str = "profile.json"


@dc.dataclass
class ServiceCfg:
    host: str = "127.0.0.1"             # mặc định chỉ lắng nghe nội bộ
    port: int = 8000
    ws_hz: float = 5.0
    watchdog_s: float = 5.0             # khung đứng quá ngưỡng -> báo fault và mở lại camera
    watchdog_backoff_base_s: float = 1.0
    watchdog_backoff_max_s: float = 30.0
    max_post_bytes: int = 4096
    max_post_per_min: int = 60
    serve_video: bool = False           # mặc định tắt; cần đồng thời --serve-video và --i-consent


@dc.dataclass
class Config:
    backend: str = "mediapipe"  # "mediapipe" | "yolo" | "onnx"
    source: int = 0
    frame_width: int = 640
    frame_height: int = 480
    mirror: bool = True
    yolo: YoloCfg = dc.field(default_factory=YoloCfg)
    onnx: OnnxCfg = dc.field(default_factory=OnnxCfg)
    mediapipe: MediaPipeCfg = dc.field(default_factory=MediaPipeCfg)
    temporal: TemporalCfg = dc.field(default_factory=TemporalCfg)
    alert: AlertCfg = dc.field(default_factory=AlertCfg)
    collect: CollectCfg = dc.field(default_factory=CollectCfg)
    score: ScoreCfg = dc.field(default_factory=ScoreCfg)
    lighting: LightingCfg = dc.field(default_factory=LightingCfg)
    eyewear: EyewearCfg = dc.field(default_factory=EyewearCfg)
    driver_select: DriverSelectCfg = dc.field(default_factory=DriverSelectCfg)
    adaptive: AdaptiveCfg = dc.field(default_factory=AdaptiveCfg)
    clip: ClipCfg = dc.field(default_factory=ClipCfg)
    ui: UiCfg = dc.field(default_factory=UiCfg)
    rest: RestCfg = dc.field(default_factory=RestCfg)
    notify: NotifyCfg = dc.field(default_factory=NotifyCfg)
    smoothing: SmoothingCfg = dc.field(default_factory=SmoothingCfg)
    scheduler: SchedulerCfg = dc.field(default_factory=SchedulerCfg)
    profiler: ProfilerCfg = dc.field(default_factory=ProfilerCfg)
    service: ServiceCfg = dc.field(default_factory=ServiceCfg)


def _update(obj, data) -> None:
    for k, v in (data or {}).items():
        if not hasattr(obj, k):
            continue
        cur = getattr(obj, k)
        if dc.is_dataclass(cur) and isinstance(v, dict):
            _update(cur, v)
        elif isinstance(cur, dict) and isinstance(v, dict):
            cur.update(v)
        else:
            setattr(obj, k, v)


def load_config(path) -> Config:
    cfg = Config()
    if path and Path(path).exists():
        with open(path, "r", encoding="utf-8") as f:
            _update(cfg, yaml.safe_load(f))
    return cfg


def save_config(cfg: Config, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(dc.asdict(cfg), f, sort_keys=False, allow_unicode=True)
