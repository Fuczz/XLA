"""Làm mượt tọa độ hộp (EMA / Kalman vận tốc không đổi) và ổn định nhãn mắt/miệng (mặc định tắt)."""
from __future__ import annotations

from collections import deque
from dataclasses import replace
from typing import Deque, Dict, List, Optional

import numpy as np

from .config import SmoothingCfg
from .detectors.base import Box, Observation


class _KalmanBox1D:
    """Bộ lọc Kalman vận tốc không đổi cho 4 tọa độ (x1, y1, x2, y2)."""

    def __init__(self, coords: np.ndarray):
        self.x = np.zeros(8, dtype=np.float64)  # [x1,y1,x2,y2, vx1,vy1,vx2,vy2]
        self.x[:4] = coords
        self.P = np.eye(8, dtype=np.float64) * 10.0
        self.Q = np.eye(8, dtype=np.float64) * 0.5
        self.R = np.eye(4, dtype=np.float64) * 4.0
        self.H = np.hstack([np.eye(4), np.zeros((4, 4))])

    def predict_and_update(self, z: np.ndarray, dt: float = 0.033) -> np.ndarray:
        F = np.eye(8, dtype=np.float64)
        for i in range(4):
            F[i, i + 4] = dt
        # Predict
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + self.Q
        # Update
        y = z - (self.H @ self.x)
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(8) - K @ self.H) @ self.P
        return self.x[:4].copy()


class BoxSmoother:
    """Làm mượt hộp mặt/mắt/miệng và bỏ phiếu đa số N khung cho trạng thái mắt/miệng."""

    def __init__(self, cfg: SmoothingCfg):
        self.cfg = cfg
        self.reset()

    def reset(self) -> None:
        self._ema_boxes: Dict[str, np.ndarray] = {}
        self._kf_boxes: Dict[str, _KalmanBox1D] = {}
        self._eye_votes: Deque[bool] = deque(maxlen=max(1, int(self.cfg.label_vote_n)))
        self._mouth_votes: Deque[bool] = deque(maxlen=max(1, int(self.cfg.label_vote_n)))
        self._prev_t: Optional[float] = None

    def _smooth_coords(self, key: str, coords: np.ndarray, dt: float) -> np.ndarray:
        if self.cfg.method == "kalman":
            if key not in self._kf_boxes:
                self._kf_boxes[key] = _KalmanBox1D(coords)
                return coords
            return self._kf_boxes[key].predict_and_update(coords, dt=dt)
        # EMA mặc định
        a = float(min(1.0, max(0.05, self.cfg.alpha)))
        if key not in self._ema_boxes:
            self._ema_boxes[key] = coords.copy()
        else:
            self._ema_boxes[key] = a * coords + (1.0 - a) * self._ema_boxes[key]
        return self._ema_boxes[key].copy()

    def smooth(self, obs: Observation) -> Observation:
        """Làm mượt Observation; trả nguyên trạng nếu tắt; tự reset khi mất mặt."""
        if not self.cfg.enabled:
            return obs
        if not obs.face_found:
            self.reset()
            return obs

        dt = 0.033 if self._prev_t is None else max(0.005, min(0.25, obs.t - self._prev_t))
        self._prev_t = obs.t

        # Ổn định nhãn bằng bỏ phiếu đa số N khung (giới hạn N để không trễ > max_added_latency_s)
        max_n_by_lat = max(1, int(self.cfg.max_added_latency_s / max(dt, 1e-3)) * 2 - 1)
        eff_n = max(1, min(int(self.cfg.label_vote_n), max_n_by_lat))
        if self._eye_votes.maxlen != eff_n:
            self._eye_votes = deque(list(self._eye_votes)[-eff_n:], maxlen=eff_n)
            self._mouth_votes = deque(list(self._mouth_votes)[-eff_n:], maxlen=eff_n)

        eyes_closed = obs.eyes_closed
        if eyes_closed is not None:
            self._eye_votes.append(bool(eyes_closed))
            eyes_closed = sum(self._eye_votes) * 2 >= len(self._eye_votes)

        mouth_open = obs.mouth_open
        if mouth_open is not None:
            self._mouth_votes.append(bool(mouth_open))
            mouth_open = sum(self._mouth_votes) * 2 >= len(self._mouth_votes)

        # Làm mượt từng hộp theo vai trò (face, eye_0, eye_1, mouth)
        role_counts: Dict[str, int] = {}
        new_boxes: List[Box] = []
        for b in obs.boxes:
            role = "eye" if b.label in ("eye_open", "eye_closed") else (
                "mouth" if b.label in ("mouth_closed", "yawn") else b.label
            )
            idx = role_counts.get(role, 0)
            role_counts[role] = idx + 1
            key = f"{role}_{idx}"
            sm = self._smooth_coords(key, np.array([b.x1, b.y1, b.x2, b.y2], dtype=np.float64), dt)
            new_boxes.append(Box(b.label, int(round(sm[0])), int(round(sm[1])), int(round(sm[2])), int(round(sm[3])), b.conf))

        return replace(obs, eyes_closed=eyes_closed, mouth_open=mouth_open, boxes=new_boxes)
