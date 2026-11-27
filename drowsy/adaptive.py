"""Hiệu chỉnh thích nghi chậm theo thời gian thực có ràng buộc chống trôi (mặc định tắt)."""
from __future__ import annotations

from collections import deque
from typing import Deque, Optional

import numpy as np

from .config import AdaptiveCfg, Config
from .detectors.base import Observation
from .monitor import Level, State


class AdaptiveBaseline:
    """Tự động điều chỉnh chậm ngưỡng EAR (MediaPipe) hoặc conf (YOLO) khi tài xế tỉnh táo ổn định.

    Ràng buộc an toàn:
      - KHÔNG học khi Level != OK, `eyes_reliable=False`, mắt đang nhắm, hoặc quay đầu (`|yaw| > max_yaw_deg`).
      - Chặn trôi tối đa `max_drift` quanh giá trị gốc và trong khoảng `[min, max]` tuyệt đối.
      - Chỉ áp dụng sau giai đoạn khởi động `learn_s` giây.
    """

    def __init__(self, cfg: AdaptiveCfg, base_cfg: Config):
        self.cfg = cfg
        self.base_ear_thresh = float(base_cfg.mediapipe.ear_thresh)
        self.calib_ear_ratio = float(base_cfg.mediapipe.calib_ear_ratio)
        self.base_yolo_eye_conf = float(base_cfg.yolo.conf.get("eye_closed", 0.40))
        self.base_yolo_yawn_conf = float(base_cfg.yolo.conf.get("yawn", 0.50))
        self.reset()

    def reset(self, base_cfg: Optional[Config] = None) -> None:
        if base_cfg is not None:
            self.base_ear_thresh = float(base_cfg.mediapipe.ear_thresh)
            self.calib_ear_ratio = float(base_cfg.mediapipe.calib_ear_ratio)
            self.base_yolo_eye_conf = float(base_cfg.yolo.conf.get("eye_closed", 0.40))
            self.base_yolo_yawn_conf = float(base_cfg.yolo.conf.get("yawn", 0.50))
        self._start_t: Optional[float] = None
        self._ear_ema: Optional[float] = None
        self._yolo_eye_scores: Deque[float] = deque(maxlen=300)
        self._yolo_yawn_scores: Deque[float] = deque(maxlen=300)
        self.current_ear_thresh: float = self.base_ear_thresh
        self.current_yolo_eye_conf: float = self.base_yolo_eye_conf
        self.current_yolo_yawn_conf: float = self.base_yolo_yawn_conf

    def _clamp(self, val: float, base: float, lo: float, hi: float) -> float:
        d = self.cfg.max_drift
        return float(max(lo, min(hi, max(base - d, min(base + d, val)))))

    def update(self, obs: Observation, state: State, cfg: Config, yaw0: float = 0.0) -> bool:
        """Cập nhật nền thích nghi; trả về True nếu có điều chỉnh ngưỡng trong `cfg`."""
        if not self.cfg.enabled:
            return False
        # Ràng buộc an toàn: chỉ học khi hoàn toàn tỉnh táo, mắt mở ổn định, nhìn thẳng
        if state.level != Level.OK or not state.eyes_reliable or not obs.face_found:
            return False
        if obs.eyes_closed is not False:
            return False
        if obs.head_yaw is not None and abs(obs.head_yaw - yaw0) > self.cfg.max_yaw_deg:
            return False

        t = obs.t
        if self._start_t is None:
            self._start_t = t

        if cfg.backend == "mediapipe" and obs.eye_score is not None:
            a = float(min(0.2, max(0.001, self.cfg.alpha)))
            if self._ear_ema is None:
                self._ear_ema = float(obs.eye_score)
            else:
                self._ear_ema = a * float(obs.eye_score) + (1.0 - a) * self._ear_ema

            if (t - self._start_t) >= self.cfg.learn_s:
                target = self._ear_ema * self.calib_ear_ratio
                clamped = round(self._clamp(target, self.base_ear_thresh, self.cfg.ear_min, self.cfg.ear_max), 4)
                self.current_ear_thresh = clamped
                cfg.mediapipe.ear_thresh = clamped
                return True

        elif cfg.backend == "yolo":
            if obs.eye_score is not None:
                self._yolo_eye_scores.append(float(obs.eye_score))
            if obs.mouth_score is not None:
                self._yolo_yawn_scores.append(float(obs.mouth_score))
            if (t - self._start_t) >= self.cfg.learn_s and len(self._yolo_eye_scores) >= 20:
                p95_eye = float(np.percentile(list(self._yolo_eye_scores), 95)) + self.cfg.yolo_margin
                c_eye = round(
                    self._clamp(p95_eye, self.base_yolo_eye_conf, self.cfg.yolo_conf_min, self.cfg.yolo_conf_max), 3
                )
                self.current_yolo_eye_conf = c_eye
                cfg.yolo.conf["eye_closed"] = c_eye
                if len(self._yolo_yawn_scores) >= 20:
                    p95_yawn = float(np.percentile(list(self._yolo_yawn_scores), 95)) + self.cfg.yolo_margin
                    c_yawn = round(
                        self._clamp(p95_yawn, self.base_yolo_yawn_conf, self.cfg.yolo_conf_min, self.cfg.yolo_conf_max), 3
                    )
                    self.current_yolo_yawn_conf = c_yawn
                    cfg.yolo.conf["yawn"] = c_yawn
                return True
        return False
