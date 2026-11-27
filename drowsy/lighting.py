"""Nhận diện điều kiện ánh sáng (DAY / LOW / IR) có hysteresis và tiền xử lý CLAHE."""
from __future__ import annotations

from contextlib import contextmanager
from enum import Enum
from typing import Iterator, Optional

import cv2
import numpy as np

from .config import Config, LightingCfg


class LightingMode(str, Enum):
    DAY = "DAY"
    LOW = "LOW"
    IR = "IR"


def detect_raw_lighting_mode(frame: np.ndarray, cfg: LightingCfg) -> LightingMode:
    """Ước lượng nhanh chế độ ánh sáng từ ảnh thu nhỏ (median độ sáng & độ lệch giữa 3 kênh B,G,R)."""
    if frame is None or frame.size == 0:
        return LightingMode.DAY
    h, w = frame.shape[:2]
    if max(h, w) > 160:
        scale = 160.0 / max(h, w)
        small = cv2.resize(frame, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    else:
        small = frame

    if small.ndim == 2:
        return LightingMode.IR

    b, g, r = small[:, :, 0].astype(np.float32), small[:, :, 1].astype(np.float32), small[:, :, 2].astype(np.float32)
    ch_diff = max(float(np.mean(np.abs(b - g))), float(np.mean(np.abs(g - r))), float(np.mean(np.abs(b - r))))
    if ch_diff <= cfg.ir_channel_diff_max:
        return LightingMode.IR

    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    med_v = float(np.median(hsv[:, :, 2]))
    if med_v < cfg.low_threshold:
        return LightingMode.LOW
    return LightingMode.DAY


def apply_clahe(frame: np.ndarray, cfg: LightingCfg) -> np.ndarray:
    """Tăng cường tương phản cục bộ bằng CLAHE trên kênh L (Lab) hoặc ảnh xám."""
    grid = max(2, int(cfg.tile_grid))
    clahe = cv2.createCLAHE(clipLimit=float(cfg.clip_limit), tileGridSize=(grid, grid))
    if frame.ndim == 2:
        return clahe.apply(frame)
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_eq = clahe.apply(l_ch)
    return cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)


class LightingManager:
    """Quản lý chuyển chế độ DAY/LOW/IR có hysteresis và áp dụng ghi đè ngưỡng tạm thời."""

    def __init__(self, cfg: LightingCfg):
        self.cfg = cfg
        self.mode: LightingMode = LightingMode.DAY
        self._candidate: Optional[LightingMode] = None
        self._candidate_since: Optional[float] = None

    def reset(self) -> None:
        self.mode = LightingMode.DAY
        self._candidate = None
        self._candidate_since = None

    def update(self, frame: np.ndarray, t: float) -> LightingMode:
        """Cập nhật chế độ ánh sáng có hysteresis `mode_hold_s`."""
        if not self.cfg.enabled:
            self.mode = LightingMode.DAY
            return self.mode
        raw = detect_raw_lighting_mode(frame, self.cfg)
        if raw == self.mode:
            self._candidate = None
            self._candidate_since = None
        else:
            if self._candidate != raw:
                self._candidate = raw
                self._candidate_since = t
            elif self._candidate_since is not None and (t - self._candidate_since) >= self.cfg.mode_hold_s:
                self.mode = raw
                self._candidate = None
                self._candidate_since = None
        return self.mode

    def preprocess(self, frame: np.ndarray) -> np.ndarray:
        """Áp dụng CLAHE khi bật và đang ở chế độ LOW hoặc IR."""
        if not self.cfg.enabled or self.mode == LightingMode.DAY:
            return frame
        return apply_clahe(frame, self.cfg)

    @contextmanager
    def apply_overrides(self, cfg: Config) -> Iterator[None]:
        """Áp dụng tạm thời offset ngưỡng theo chế độ ánh sáng và hoàn trả nguyên trạng khi thoát khối."""
        if not self.cfg.enabled or self.mode == LightingMode.DAY:
            yield
            return
        ov = self.cfg.overrides.get(self.mode.value, {})
        orig_ear = cfg.mediapipe.ear_thresh
        orig_conf = dict(cfg.yolo.conf)
        try:
            ear_off = float(ov.get("ear_offset", 0.0))
            if ear_off:
                cfg.mediapipe.ear_thresh = round(max(0.05, min(0.40, orig_ear + ear_off)), 4)
            conf_off = float(ov.get("yolo_conf_offset", 0.0))
            if conf_off:
                for k, v in orig_conf.items():
                    cfg.yolo.conf[k] = round(max(0.05, min(0.95, float(v) + conf_off)), 4)
            yield
        finally:
            cfg.mediapipe.ear_thresh = orig_ear
            cfg.yolo.conf.clear()
            cfg.yolo.conf.update(orig_conf)
