"""Đánh giá theo thời gian: gom kết quả từng khung hình thành mức cảnh báo và điểm buồn ngủ 0-100.

Chống cảnh báo nhầm bằng 4 lớp:
  1. Streak có dung sai (gap tolerance): nhiễu 1-2 khung không làm đứt chuỗi nhắm mắt.
  2. Phân biệt chớp mắt nhanh/chậm với nhắm mắt kéo dài (vi ngủ).
  3. Nhiều dấu hiệu độc lập: nhắm mắt liên tục, PERCLOS, chớp chậm, ngáp, tần suất chớp, tư thế đầu, mất mặt/che khuất.
  4. Hysteresis: nâng mức ngay lập tức, nhưng chỉ hạ mức sau clear_s giây ổn định.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum, IntEnum
from typing import List, Optional

from .config import EyewearCfg, ScoreCfg, TemporalCfg
from .detectors.base import Observation
from .scoring import DrowsinessScorer


class Level(IntEnum):
    OK = 0
    WARNING = 1
    DANGER = 2


class OcclusionStatus(str, Enum):
    NONE = "NONE"
    CAMERA_BLOCKED = "CAMERA_BLOCKED"
    FACE_TURNED_AWAY = "FACE_TURNED_AWAY"
    FACE_LOST = "FACE_LOST"
    MOUTH_OCCLUDED = "MOUTH_OCCLUDED"


@dataclass
class State:
    level: Level = Level.OK
    reasons: List[str] = field(default_factory=list)
    closed_s: float = 0.0
    perclos: Optional[float] = None
    blink_rate: Optional[float] = None  # lần/phút
    yawn_count: int = 0
    yawning: bool = False
    no_face_s: float = 0.0
    nod_count: int = 0
    head_down_s: float = 0.0
    distracted_s: float = 0.0
    slow_blink_count: int = 0
    blink_dur_mean: Optional[float] = None
    occlusion: OcclusionStatus = OcclusionStatus.NONE
    score: float = 0.0
    eyes_reliable: bool = True
    eyewear: Optional[str] = None


class Streak:
    """Theo dõi một trạng thái bật/tắt liên tục, bỏ qua khoảng tắt ngắn < gap_tol."""

    def __init__(self, gap_tol: float):
        self.gap_tol = gap_tol
        self.start: Optional[float] = None
        self.last_active: Optional[float] = None

    @property
    def duration(self) -> float:
        return 0.0 if self.start is None else self.last_active - self.start

    def update(self, t: float, active: bool) -> Optional[float]:
        """Trả về độ dài chuỗi vừa kết thúc (nếu có)."""
        ended = None
        if active:
            if self.start is None:
                self.start = t
            self.last_active = t
        elif self.start is not None and t - self.last_active >= self.gap_tol:
            ended = self.last_active - self.start
            self.start = self.last_active = None
        return ended


class DrowsinessMonitor:
    def __init__(
        self,
        cfg: TemporalCfg,
        pitch0: float = 0.0,
        yaw0: float = 0.0,
        score_cfg: Optional[ScoreCfg] = None,
        eyewear_cfg: Optional[EyewearCfg] = None,
    ):
        self.c = cfg
        self.sc = score_cfg or ScoreCfg()
        self.ec = eyewear_cfg or EyewearCfg()
        self.pitch0 = float(pitch0)
        self.yaw0 = float(yaw0)
        self.scorer = DrowsinessScorer(self.sc, self.c)
        self.reset()

    def set_neutral_pose(self, pitch0: float, yaw0: float) -> None:
        """Cập nhật góc đầu trung tính sau hiệu chỉnh."""
        self.pitch0 = float(pitch0)
        self.yaw0 = float(yaw0)

    def reset(self) -> None:
        c = self.c
        self.eye = Streak(c.eye_gap_tol_s)
        self.mouth = Streak(c.mouth_gap_tol_s)
        self.head_down = Streak(c.head_gap_tol_s)
        self.distract = Streak(c.head_gap_tol_s)
        self.mouth_occl = Streak(c.mouth_gap_tol_s)
        self.sunglasses = Streak(c.mouth_gap_tol_s)
        self.unmonitored = Streak(c.mouth_gap_tol_s)
        self.samples: deque = deque()      # (t, dt, closed)
        self.blinks: deque = deque()       # chớp mắt cũ [blink_min_s, blink_max_s]
        self.blink_events: deque = deque() # (t, dur) cho [blink_min_s, slow_blink_max_s)
        self.slow_blinks: deque = deque()  # t cho [fast_blink_max_s, slow_blink_max_s)
        self.yawns: deque = deque()
        self.nods: deque = deque()
        self._prev_t: Optional[float] = None
        self._start_t: Optional[float] = None
        self._last_face_t: Optional[float] = None
        self._last_valid_yaw: Optional[float] = None
        self._last_valid_yaw_t: Optional[float] = None
        self._stale_since: Optional[float] = None
        self._yawn_counted = False
        self._nod_counted = False
        self.level = Level.OK
        self._below_since: Optional[float] = None
        self._held_reasons: List[str] = []
        self.scorer.reset()

    def update(self, obs: Observation) -> State:
        c, t = self.c, obs.t
        if self._start_t is None:
            self._start_t = t
        dt = 0.0 if self._prev_t is None else min(t - self._prev_t, 0.5)
        self._prev_t = t

        # --- mất mặt & ghi nhớ yaw gần nhất ---
        if obs.face_found:
            self._last_face_t = t
            no_face_s = 0.0
            if obs.head_yaw is not None:
                self._last_valid_yaw = obs.head_yaw
                self._last_valid_yaw_t = t
        else:
            ref = self._last_face_t if self._last_face_t is not None else self._start_t
            no_face_s = t - ref

        # --- kính râm & độ tin cậy vùng mắt ---
        self.sunglasses.update(t, bool(obs.face_found and obs.eyewear == "sunglasses"))
        sunglasses_active = self.sunglasses.duration >= self.ec.eyewear_hold_s
        eyes_reliable = bool(obs.eyes_reliable and not sunglasses_active)

        # --- xử lý khung stale (bỏ khung thích nghi): không kéo dài nhắm mắt quá max_stale_s ---
        stale_expired = False
        if obs.stale:
            if self._stale_since is None:
                self._stale_since = t
            elif (t - self._stale_since) > 0.40:
                stale_expired = True
        else:
            self._stale_since = None

        # --- mắt & phân loại chớp mắt nhanh/chậm/dài ---
        if not obs.face_found or not eyes_reliable:
            ended = self.eye.update(t, False)
        elif obs.eyes_closed is None or stale_expired:
            ended = None  # không có thông tin hoặc khung stale quá hạn: không kéo dài chuỗi
        else:
            ended = self.eye.update(t, bool(obs.eyes_closed))
            self.samples.append((t, dt, bool(obs.eyes_closed)))

        if ended is not None:
            if c.blink_min_s <= ended <= c.blink_max_s:
                self.blinks.append(t)
            if c.blink_min_s <= ended < c.slow_blink_max_s:
                self.blink_events.append((t, ended))
            if c.fast_blink_max_s <= ended < c.slow_blink_max_s:
                self.slow_blinks.append(t)

        while self.samples and t - self.samples[0][0] > c.window_s:
            self.samples.popleft()
        while self.blinks and t - self.blinks[0] > c.window_s:
            self.blinks.popleft()
        while self.blink_events and t - self.blink_events[0][0] > c.window_s:
            self.blink_events.popleft()
        while self.slow_blinks and t - self.slow_blinks[0] > c.window_s:
            self.slow_blinks.popleft()

        covered = sum(s[1] for s in self.samples)
        closed_time = sum(s[1] for s in self.samples if s[2])
        have_window = covered >= c.perclos_min_window_s
        perclos = closed_time / covered if have_window else None
        elapsed = min(c.window_s, t - self._start_t)
        blink_rate = len(self.blinks) * 60.0 / elapsed if elapsed >= c.perclos_min_window_s else None

        slow_blink_count = len(self.slow_blinks)
        blink_dur_mean = (
            sum(d for _, d in self.blink_events) / len(self.blink_events)
            if self.blink_events else None
        )

        # --- phát hiện che miệng (MOUTH_OCCLUDED) & ngáp ---
        mouth_missing = bool(obs.face_found and obs.eyes_closed is not None and obs.mouth_open is None)
        self.mouth_occl.update(t, mouth_missing)
        mouth_occluded = self.mouth_occl.duration >= c.mouth_occl_s

        if mouth_occluded:
            self.mouth.update(t, False)
            yawning = False
        else:
            self.mouth.update(t, bool(obs.face_found and obs.mouth_open))
            yawning = self.mouth.duration >= c.yawn_min_s
            if yawning and not self._yawn_counted:
                self.yawns.append(t)
                self._yawn_counted = True
        if self.mouth.start is None:
            self._yawn_counted = False
        while self.yawns and t - self.yawns[0] > c.yawn_window_s:
            self.yawns.popleft()

        # --- tư thế đầu (gật gù & mất tập trung, độc lập với mắt) ---
        if not obs.face_found:
            self.head_down.update(t, False)
            self.distract.update(t, False)
        else:
            if obs.head_pitch is not None:
                rel_pitch = obs.head_pitch - self.pitch0
                self.head_down.update(t, rel_pitch >= c.nod_pitch_deg)
            if obs.head_yaw is not None:
                rel_yaw = obs.head_yaw - self.yaw0
                self.distract.update(t, abs(rel_yaw) >= c.distract_yaw_deg)

        if self.head_down.duration >= c.nod_min_s and not self._nod_counted:
            self.nods.append(t)
            self._nod_counted = True
        if self.head_down.start is None:
            self._nod_counted = False
        while self.nods and t - self.nods[0] > c.nod_window_s:
            self.nods.popleft()

        head_down_s = self.head_down.duration
        distracted_s = self.distract.duration

        # --- phân loại che khuất / mất mặt ---
        occlusion = OcclusionStatus.NONE
        if no_face_s >= c.no_face_warn_s:
            is_dark = obs.frame_brightness is not None and obs.frame_brightness < c.blocked_brightness
            is_flat = obs.frame_contrast is not None and obs.frame_contrast < c.blocked_contrast
            if is_dark or is_flat:
                occlusion = OcclusionStatus.CAMERA_BLOCKED
            elif (
                self._last_valid_yaw is not None
                and self._last_valid_yaw_t is not None
                and (t - self._last_valid_yaw_t) <= c.turned_yaw_memory_s + no_face_s
                and abs(self._last_valid_yaw - self.yaw0) > c.turned_yaw_deg
            ):
                occlusion = OcclusionStatus.FACE_TURNED_AWAY
            else:
                occlusion = OcclusionStatus.FACE_LOST
        elif mouth_occluded:
            occlusion = OcclusionStatus.MOUTH_OCCLUDED

        # --- gộp dấu hiệu theo luật ---
        raw, reasons = Level.OK, []

        def bump(level: Level, reason: str) -> None:
            nonlocal raw
            raw = max(raw, level)
            if reason not in reasons:
                reasons.append(reason)

        closed_s = self.eye.duration if eyes_reliable else 0.0
        if eyes_reliable:
            if closed_s >= c.danger_closed_s:
                bump(Level.DANGER, "EYES_CLOSED")
            elif closed_s >= c.warn_closed_s:
                bump(Level.WARNING, "EYES_CLOSED")
            if perclos is not None:
                if perclos >= c.perclos_danger:
                    bump(Level.DANGER, "PERCLOS")
                elif perclos >= c.perclos_warn:
                    bump(Level.WARNING, "PERCLOS")
            if slow_blink_count >= c.slow_blink_warn_count or (
                blink_dur_mean is not None
                and len(self.blink_events) >= c.blink_dur_min_samples
                and blink_dur_mean > c.blink_dur_warn_s
            ):
                bump(Level.WARNING, "SLOW_BLINK")
            if blink_rate is not None and blink_rate > c.blink_rate_high:
                bump(Level.WARNING, "BLINK_RATE")
        else:
            if sunglasses_active or obs.eyewear == "sunglasses":
                if "EYES_OCCLUDED_SUNGLASSES" not in reasons:
                    reasons.append("EYES_OCCLUDED_SUNGLASSES")
        if len(self.yawns) >= c.yawn_warn_count:
            bump(Level.WARNING, "YAWNING")
        if head_down_s >= c.head_down_danger_s:
            bump(Level.DANGER, "HEAD_NOD")
        elif head_down_s >= c.head_down_warn_s or len(self.nods) >= c.nod_warn_count:
            bump(Level.WARNING, "HEAD_NOD")
        if distracted_s >= c.distract_warn_s:
            bump(Level.WARNING, "DISTRACTED")
        if no_face_s >= c.no_face_warn_s:
            bump(Level.WARNING, f"NO_FACE:{occlusion.value}")

        # An toàn: mắt không tin cậy kéo dài mà cũng không có tín hiệu đầu/miệng -> thông báo nhẹ không im lặng
        has_head_or_mouth = bool(obs.head_pitch is not None or obs.mouth_open is not None)
        self.unmonitored.update(t, bool(obs.face_found and not eyes_reliable and not has_head_or_mouth))
        if self.unmonitored.duration >= self.ec.not_monitored_s:
            if "EYES_NOT_MONITORED" not in reasons:
                reasons.append("EYES_NOT_MONITORED")

        # --- điểm tổng hợp 0-100 ---
        eyes_available = bool(obs.face_found and eyes_reliable and obs.eyes_closed is not None)
        score = self.scorer.update(
            perclos=perclos,
            closed_s=closed_s,
            slow_blink_count=slow_blink_count,
            yawn_count=len(self.yawns),
            nod_count=len(self.nods),
            head_down_s=head_down_s,
            blink_rate=blink_rate,
            blink_dur_mean=blink_dur_mean,
            eyes_available=eyes_available,
        )

        # --- chế độ quyết định: rules | score | hybrid ---
        mode = self.sc.decision_mode
        if mode == "score":
            if score >= self.sc.score_danger:
                final_raw = Level.DANGER
                if "SCORE" not in reasons:
                    reasons.append("SCORE")
            elif score >= self.sc.score_warn:
                final_raw = Level.WARNING
                if "SCORE" not in reasons:
                    reasons.append("SCORE")
            else:
                final_raw = Level.OK
        elif mode == "hybrid":
            score_lv = (
                Level.DANGER if score >= self.sc.score_danger
                else (Level.WARNING if score >= self.sc.score_warn else Level.OK)
            )
            final_raw = max(raw, score_lv)
            if score_lv > raw and "SCORE" not in reasons:
                reasons.append("SCORE")
        else:
            final_raw = raw

        # --- hysteresis ---
        if final_raw >= self.level:
            self.level = final_raw
            self._below_since = None
            self._held_reasons = list(reasons)
        else:
            if self._below_since is None:
                self._below_since = t
            if t - self._below_since >= c.clear_s:
                self.level, self._below_since = final_raw, None
                self._held_reasons = list(reasons)
        shown = reasons if self.level == final_raw else self._held_reasons

        return State(
            self.level, list(shown), closed_s, perclos, blink_rate,
            len(self.yawns), yawning, no_face_s,
            len(self.nods), head_down_s, distracted_s,
            slow_blink_count, blink_dur_mean, occlusion, score,
            eyes_reliable, obs.eyewear,
        )
