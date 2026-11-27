"""Đo chất lượng khung hình nhanh (độ sáng, độ tương phản, độ nét) bằng OpenCV/NumPy."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class FrameStats:
    """Các chỉ số chất lượng của một khung hình."""

    brightness: float  # trung bình mức xám [0..255]
    contrast: float    # độ lệch chuẩn mức xám
    sharpness: float   # phương sai Laplacian (càng nhỏ càng mờ)


def compute_frame_stats(frame: np.ndarray, max_dim: int = 160) -> FrameStats:
    """Tính brightness, contrast, sharpness nhanh trên ảnh đã thu nhỏ."""
    if frame is None or frame.size == 0:
        return FrameStats(0.0, 0.0, 0.0)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    h, w = gray.shape[:2]
    if max(h, w) > max_dim and max_dim > 0:
        scale = max_dim / float(max(h, w))
        gray = cv2.resize(gray, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    sharpness = float(lap.var())
    return FrameStats(brightness=brightness, contrast=contrast, sharpness=sharpness)
