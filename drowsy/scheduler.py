"""Bộ lập lịch bỏ khung thích nghi khi CPU/GPU quá tải, luôn ưu tiên an toàn khi cảnh báo."""
from __future__ import annotations

from dataclasses import replace
from typing import Optional

from .config import SchedulerCfg
from .detectors.base import Observation
from .monitor import Level


class AdaptiveScheduler:
    """Quyết định có chạy suy luận ở khung hiện tại hay dùng lại Observation trước (`stale=True`)."""

    def __init__(self, cfg: SchedulerCfg):
        self.cfg = cfg
        self.reset()

    def reset(self) -> None:
        self._ema_infer_s: float = 0.0
        self._last_obs: Optional[Observation] = None
        self._last_detect_t: Optional[float] = None
        self._last_eyes_closed: Optional[bool] = None
        self.consecutive_skips: int = 0
        self.total_skips: int = 0
        self.total_runs: int = 0

    def should_detect(
        self,
        t: float,
        level: Level = Level.OK,
        eyes_changing: bool = False,
    ) -> bool:
        """Trả True nếu cần chạy detector; False nếu được phép bỏ khung và tái sử dụng khung cũ."""
        if not self.cfg.enabled or self._last_obs is None or self._last_detect_t is None:
            return True
        # Quy tắc an toàn: KHÔNG bao giờ bỏ khung khi đang cảnh báo hoặc mắt đang đổi trạng thái
        if level >= Level.WARNING or eyes_changing:
            return True
        if self.consecutive_skips >= self.cfg.max_skip:
            return True
        if (t - self._last_detect_t) >= self.cfg.max_stale_s:
            return True

        budget_s = 1.0 / max(1.0, float(self.cfg.target_fps))
        if self._ema_infer_s > budget_s:
            return False
        return True

    def record_detection(self, t: float, infer_s: float, obs: Observation) -> None:
        """Cập nhật độ trễ suy luận EMA và lưu lại Observation mới nhất."""
        a = float(min(1.0, max(0.05, self.cfg.ema_alpha)))
        if self._ema_infer_s <= 0.0:
            self._ema_infer_s = float(infer_s)
        else:
            self._ema_infer_s = a * float(infer_s) + (1.0 - a) * self._ema_infer_s
        self._last_obs = obs
        self._last_detect_t = t
        self._last_eyes_closed = obs.eyes_closed
        self.consecutive_skips = 0
        self.total_runs += 1

    def make_stale_observation(self, t: float) -> Observation:
        """Trả về bản sao của Observation trước với timestamp thật `t` và cờ `stale=True`."""
        if self._last_obs is None:
            return Observation(t, False, None, None, stale=True)
        self.consecutive_skips += 1
        self.total_skips += 1
        return replace(self._last_obs, t=t, stale=True)
