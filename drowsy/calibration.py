"""Hiệu chỉnh tự động theo từng người / camera (backend mediapipe).

Người dùng nhìn thẳng, mắt mở tự nhiên (vẫn chớp bình thường), miệng ngậm trong vài giây.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from .config import MediaPipeCfg
from .detectors.base import Observation


class Calibrator:
    def __init__(self, cfg: MediaPipeCfg):
        self.cfg = cfg
        self.active = False
        self._start = 0.0
        self._ear: list = []
        self._mar: list = []
        self._pitch: list = []
        self._yaw: list = []

    def start(self, now: float) -> None:
        self.active, self._start = True, now
        self._ear.clear()
        self._mar.clear()
        self._pitch.clear()
        self._yaw.clear()

    def progress(self, now: float) -> float:
        return min(1.0, (now - self._start) / self.cfg.calib_duration_s)

    def feed(self, obs: Observation, now: float) -> Optional[dict]:
        """Trả None khi đang chạy; trả dict kết quả (hoặc {'error':...}) khi xong."""
        if obs.face_found and obs.eye_score is not None:
            self._ear.append(obs.eye_score)
            self._mar.append(obs.mouth_score)
            if obs.head_pitch is not None and obs.head_yaw is not None:
                self._pitch.append(obs.head_pitch)
                self._yaw.append(obs.head_yaw)
        if now - self._start < self.cfg.calib_duration_s:
            return None
        self.active = False
        if len(self._ear) < 30:
            return {"error": "Không đủ khung hình có mặt để hiệu chỉnh"}
        ear_med = float(np.median(self._ear))
        mar_med = float(np.median(self._mar))
        ear_thr = float(np.clip(ear_med * self.cfg.calib_ear_ratio, 0.12, 0.30))
        mar_thr = float(np.clip(mar_med + 0.30, 0.35, 0.80))
        pitch0 = float(np.median(self._pitch)) if self._pitch else 0.0
        yaw0 = float(np.median(self._yaw)) if self._yaw else 0.0
        return {
            "ear_thresh": round(ear_thr, 3),
            "mar_thresh": round(mar_thr, 3),
            "ear_median": round(ear_med, 3),
            "mar_median": round(mar_med, 3),
            "pitch0": round(pitch0, 2),
            "yaw0": round(yaw0, 2),
        }
