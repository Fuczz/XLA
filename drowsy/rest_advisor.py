"""Gợi ý nghỉ ngơi chủ động (banner nhẹ, không phải mức cảnh báo, không bíp dồn dập)."""
from __future__ import annotations

from collections import deque
from typing import Deque, Optional

from .config import RestCfg
from .i18n import t as tr
from .monitor import State


class RestAdvisor:
    """Theo dõi thời gian lái liên tục, ngáp và điểm buồn ngủ cao để gợi ý nghỉ ngơi."""

    def __init__(self, cfg: RestCfg):
        self.cfg = cfg
        self.reset()

    def reset(self) -> None:
        self._drive_start_t: Optional[float] = None
        self._no_face_since: Optional[float] = None
        self._last_suggest_t: float = -1e9
        self._prev_yawn_count: int = 0
        self._yawn_times: Deque[float] = deque()
        self._high_score_times: Deque[float] = deque()
        self._prev_high_score = False
        self.active_message: Optional[str] = None
        self.active_reason: Optional[str] = None

    def dismiss(self, now: float) -> None:
        """Người dùng nhấn 'r' để bỏ qua gợi ý nghỉ hiện tại và bắt đầu cooldown."""
        self.active_message = None
        self.active_reason = None
        self._last_suggest_t = now

    def update(self, now: float, state: State, face_found: bool, lang: str = "en") -> Optional[str]:
        """Cập nhật trạng thái lái xe bằng đồng hồ `now` (giây); trả về thông điệp gợi ý nếu đang hiện."""
        if not self.cfg.enabled:
            return None

        # Theo dõi nghỉ giải lao khi không có mặt kéo dài >= break_reset_min
        if not face_found:
            if self._no_face_since is None:
                self._no_face_since = now
            elif (now - self._no_face_since) >= self.cfg.break_reset_min * 60.0:
                self._drive_start_t = None
                self._yawn_times.clear()
                self._high_score_times.clear()
                self.active_message = None
                self.active_reason = None
        else:
            self._no_face_since = None
            if self._drive_start_t is None:
                self._drive_start_t = now

        # Ghi nhận ngáp mới
        if state.yawn_count > self._prev_yawn_count:
            for _ in range(state.yawn_count - self._prev_yawn_count):
                self._yawn_times.append(now)
        self._prev_yawn_count = state.yawn_count

        yawn_win_s = self.cfg.rest_yawn_window_min * 60.0
        while self._yawn_times and (now - self._yawn_times[0]) > yawn_win_s:
            self._yawn_times.popleft()

        # Ghi nhận lần score vượt ngưỡng
        is_high = state.score >= self.cfg.rest_score_thresh
        if is_high and not self._prev_high_score:
            self._high_score_times.append(now)
        self._prev_high_score = is_high

        score_win_s = self.cfg.rest_score_window_min * 60.0
        while self._high_score_times and (now - self._high_score_times[0]) > score_win_s:
            self._high_score_times.popleft()

        if self.active_message is not None:
            return self.active_message

        cooldown_s = self.cfg.rest_cooldown_min * 60.0
        if (now - self._last_suggest_t) < cooldown_s:
            return None

        reason: Optional[str] = None
        if self._drive_start_t is not None and (now - self._drive_start_t) >= self.cfg.suggest_after_min * 60.0:
            reason = "LONG_DRIVE"
        elif len(self._yawn_times) >= self.cfg.rest_yawn_count:
            reason = "FREQUENT_YAWN"
        elif len(self._high_score_times) >= self.cfg.rest_score_events:
            reason = "REPEATED_HIGH_SCORE"

        if reason is not None:
            self._last_suggest_t = now
            self.active_reason = reason
            self.active_message = tr("REST_SUGGESTION", lang=lang)
        return self.active_message
