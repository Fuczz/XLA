"""Chọn đúng khuôn mặt tài xế khi có nhiều người trong khung hình."""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

from .config import DriverSelectCfg
from .detectors.base import Box


def box_iou(a: Box, b: Box) -> float:
    """Tính chỉ số giao trên hợp (IoU) giữa hai Box."""
    ix1, iy1 = max(a.x1, b.x1), max(a.y1, b.y1)
    ix2, iy2 = min(a.x2, b.x2), min(a.y2, b.y2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = max(0, a.x2 - a.x1) * max(0, a.y2 - a.y1)
    area_b = max(0, b.x2 - b.x1) * max(0, b.y2 - b.y1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _in_roi(face: Box, roi: Sequence[float], frame_w: int, frame_h: int) -> bool:
    if len(roi) != 4 or frame_w <= 0 or frame_h <= 0:
        return True
    cx = (face.x1 + face.x2) / 2.0 / frame_w
    cy = (face.y1 + face.y2) / 2.0 / frame_h
    return roi[0] <= cx <= roi[2] and roi[1] <= cy <= roi[3]


def _area(face: Box) -> int:
    return max(0, face.x2 - face.x1) * max(0, face.y2 - face.y1)


class DriverSelector:
    """Chọn khuôn mặt tài xế ưu tiên theo ROI, diện tích lớn nhất, và bám dính theo IoU."""

    def __init__(self, cfg: DriverSelectCfg):
        self.cfg = cfg
        self._tracked_box: Optional[Box] = None
        self._switch_since: Optional[float] = None

    def reset(self) -> None:
        self._tracked_box = None
        self._switch_since = None

    def select(
        self,
        faces: Sequence[Box],
        frame_shape: Tuple[int, int],
        t: float,
    ) -> Optional[int]:
        """Trả về chỉ số khuôn mặt tài xế trong `faces` (hoặc None nếu rỗng)."""
        if not faces:
            self._tracked_box = None
            self._switch_since = None
            return None
        if len(faces) == 1:
            self._tracked_box = faces[0]
            self._switch_since = None
            return 0

        fh, fw = frame_shape[0], frame_shape[1]

        def score_key(idx: int) -> Tuple[int, int]:
            f = faces[idx]
            return (1 if _in_roi(f, self.cfg.driver_roi, fw, fh) else 0, _area(f))

        best_idx = max(range(len(faces)), key=score_key)

        if self._tracked_box is None:
            self._tracked_box = faces[best_idx]
            self._switch_since = None
            return best_idx

        # Tìm khuôn mặt khớp tốt nhất với tài xế đang bám theo IoU
        sticky_idx = max(range(len(faces)), key=lambda i: box_iou(faces[i], self._tracked_box))
        sticky_iou = box_iou(faces[sticky_idx], self._tracked_box)

        if sticky_iou < self.cfg.iou_sticky_min:
            self._tracked_box = faces[best_idx]
            self._switch_since = None
            return best_idx

        if best_idx == sticky_idx:
            self._tracked_box = faces[sticky_idx]
            self._switch_since = None
            return sticky_idx

        # Ứng viên khác tốt hơn: chỉ chuyển khi duy trì liên tục >= switch_hold_s
        if self._switch_since is None:
            self._switch_since = t
        if t - self._switch_since >= self.cfg.switch_hold_s:
            self._tracked_box = faces[best_idx]
            self._switch_since = None
            return best_idx

        self._tracked_box = faces[sticky_idx]
        return sticky_idx
