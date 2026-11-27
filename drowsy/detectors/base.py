from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class Box:
    label: str
    x1: int
    y1: int
    x2: int
    y2: int
    conf: float = 1.0


@dataclass
class Observation:
    """Kết quả của MỘT khung hình, độc lập backend. Monitor chỉ làm việc với lớp này."""
    t: float                           # giây
    face_found: bool
    eyes_closed: Optional[bool]        # None = không xác định được
    mouth_open: Optional[bool]         # True = há miệng kiểu ngáp
    eye_score: Optional[float] = None     # EAR (mediapipe) hoặc conf eye_closed (yolo)
    mouth_score: Optional[float] = None   # MAR (mediapipe) hoặc conf yawn (yolo)
    boxes: List[Box] = field(default_factory=list)
    head_pitch: Optional[float] = None    # độ, dương = cúi đầu xuống
    head_yaw: Optional[float] = None      # độ, dương = quay sang phải người dùng
    head_roll: Optional[float] = None     # độ, nghiêng đầu
    frame_brightness: Optional[float] = None  # độ sáng trung bình khung hình [0..255]
    frame_contrast: Optional[float] = None    # độ tương phản (std) khung hình
    eyewear: Optional[str] = None             # "none" | "glasses" | "sunglasses" | None
    eyes_reliable: bool = True                # False khi kính râm che mắt kéo dài
    other_faces: List[Box] = field(default_factory=list)  # các mặt khác (hành khách) để vẽ mờ/viền xám
    stale: bool = False                       # True khi khung được tái sử dụng do bỏ khung thích nghi


class Detector(ABC):
    supports_calibration = False

    @abstractmethod
    def detect(self, frame_bgr, t: float) -> Observation: ...

    def close(self) -> None:
        pass
