"""Phát hiện kính râm heuristic (MediaPipe) và theo dõi độ tin cậy vùng mắt."""
from __future__ import annotations

from typing import Optional, Sequence

import cv2
import numpy as np

from .config import EyewearCfg
from .detectors.base import Box


def detect_sunglasses(
    frame_bgr: np.ndarray,
    face_box: Optional[Box],
    eye_boxes: Sequence[Box],
    cfg: EyewearCfg,
) -> Optional[str]:
    """Heuristic nhận diện kính râm dựa trên độ tối & độ biến thiên vùng mắt so với vùng má.

    Trả về `"sunglasses"` nếu cả 2 mắt tối hơn đáng kể so với vùng má và ít biến thiên;
    ngược lại trả về `"none"`.
    """
    if frame_bgr is None or frame_bgr.size == 0 or face_box is None or not eye_boxes:
        return None
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr
    h, w = gray.shape[:2]

    # Vùng má tham chiếu: dải giữa-dưới khuôn mặt (tránh mắt và nền ngoài)
    fh = max(1, face_box.y2 - face_box.y1)
    fw = max(1, face_box.x2 - face_box.x1)
    cy1 = max(0, min(h - 1, face_box.y1 + int(0.50 * fh)))
    cy2 = max(cy1 + 1, min(h, face_box.y1 + int(0.78 * fh)))
    cx1 = max(0, min(w - 1, face_box.x1 + int(0.18 * fw)))
    cx2 = max(cx1 + 1, min(w, face_box.x2 - int(0.18 * fw)))
    cheek = gray[cy1:cy2, cx1:cx2]
    if cheek.size == 0:
        return None
    cheek_mean = float(np.mean(cheek))
    if cheek_mean < 20.0:
        return None  # ảnh quá tối, không đủ căn cứ kết luận kính râm

    eye_means = []
    eye_stds = []
    for eb in eye_boxes:
        ex1, ey1 = max(0, eb.x1), max(0, eb.y1)
        ex2, ey2 = min(w, eb.x2), min(h, eb.y2)
        if ex2 <= ex1 or ey2 <= ey1:
            continue
        patch = gray[ey1:ey2, ex1:ex2]
        eye_means.append(float(np.mean(patch)))
        eye_stds.append(float(np.std(patch)))
    if not eye_means:
        return None

    ratio = (sum(eye_means) / len(eye_means)) / max(cheek_mean, 1.0)
    mean_std = sum(eye_stds) / len(eye_stds)
    if ratio < cfg.sunglasses_brightness_ratio and mean_std <= cfg.sunglasses_max_std:
        return "sunglasses"
    return "none"
