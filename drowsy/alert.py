"""Cảnh báo âm thanh theo bậc, giới hạn làm phiền, xác nhận (ack) và báo lỗi hệ thống.

- Bậc 1 (WARNING): tiếng nhẹ, có cooldown và giới hạn tối đa `max_alerts_per_10min` lần/10 phút.
- Bậc 2 (DANGER): tiếng to lặp, không giới hạn số lần nhưng có cooldown.
- Bậc 3 (DANGER kéo dài >= escalate_s): leo thang + phát giọng nói TTS nếu cài pyttsx3.
- Acknowledge (`a`): tạm dừng âm `ack_pause_s` giây; DANGER mới phá tạm dừng ngay lập tức.
- SYSTEM FAULT: phát một tiếng báo lỗi riêng khi camera treo hoặc FPS thấp kéo dài.
"""
from __future__ import annotations

import subprocess
import sys
import threading
from collections import deque
from typing import Callable, Deque, Optional

from .config import AlertCfg
from .monitor import Level


class Alerter:
    def __init__(
        self,
        cfg: AlertCfg,
        sound_fn: Optional[Callable[[str], None]] = None,
        tts_fn: Optional[Callable[[str], None]] = None,
    ):
        self.cfg = cfg
        self.muted = False
        self._sound_fn = sound_fn
        self._tts_fn = tts_fn
        self._last = {Level.WARNING: -1e9, Level.DANGER: -1e9}
        self._last_fault = -1e9
        self._warn_times: Deque[float] = deque()
        self._ack_until: float = -1e9
        self._prev_level: Level = Level.OK
        self._danger_since: Optional[float] = None
        self._escalated_active = False
        self.last_alert_kind: Optional[str] = None

    def acknowledge(self, now: float) -> None:
        """Tài xế xác nhận cảnh báo (phím 'a'): tạm dừng âm thanh trong `ack_pause_s` giây."""
        self._ack_until = now + self.cfg.ack_pause_s

    def is_acknowledged(self, now: float) -> bool:
        return now < self._ack_until

    def notify(self, level: Level, now: float) -> bool:
        """Đánh giá và phát cảnh báo phù hợp theo bậc; trả về True nếu có phát âm thanh."""
        self.last_alert_kind = None
        entered_new_danger = (level == Level.DANGER and self._prev_level != Level.DANGER)

        if level == Level.DANGER:
            if self._danger_since is None:
                self._danger_since = now
        else:
            self._danger_since = None
            self._escalated_active = False

        # DANGER mới phá trạng thái tạm dừng acknowledge
        if entered_new_danger and now < self._ack_until:
            self._ack_until = -1e9

        self._prev_level = level

        if self.muted or not self.cfg.sound or level == Level.OK:
            return False
        if now < self._ack_until:
            return False

        # Lọc cửa sổ 10 phút cho WARNING
        while self._warn_times and (now - self._warn_times[0]) > 600.0:
            self._warn_times.popleft()

        if level == Level.WARNING:
            if now - self._last[Level.WARNING] < self.cfg.warn_cooldown_s:
                return False
            if len(self._warn_times) >= self.cfg.max_alerts_per_10min:
                return False
            self._last[Level.WARNING] = now
            self._warn_times.append(now)
            self._emit("WARNING")
            return True

        # Level.DANGER (bậc 2 hoặc leo thang bậc 3)
        if now - self._last[Level.DANGER] < self.cfg.danger_cooldown_s:
            return False
        self._last[Level.DANGER] = now

        escalated = (
            self._danger_since is not None
            and (now - self._danger_since) >= self.cfg.escalate_s
        )
        if escalated:
            self._emit("ESCALATED")
            if not self._escalated_active and self.cfg.tts_enabled:
                self._escalated_active = True
                self._speak("Canh bao nguy hiem, tai xe buon ngu, hay dung xe nghi ngoi")
        else:
            self._emit("DANGER")
        return True

    def notify_fault(self, reason: str, now: float) -> bool:
        """Phát một tiếng báo lỗi riêng cho SYSTEM FAULT (tuân theo fault_cooldown_s)."""
        self.last_alert_kind = None
        if self.muted or not self.cfg.sound:
            return False
        if now - self._last_fault < self.cfg.fault_cooldown_s:
            return False
        self._last_fault = now
        self._emit("FAULT")
        return True

    def _emit(self, kind: str) -> None:
        self.last_alert_kind = kind
        if self._sound_fn is not None:
            self._sound_fn(kind)
            return
        threading.Thread(target=self._beep, args=(kind,), daemon=True).start()

    def _speak(self, text: str) -> None:
        if self._tts_fn is not None:
            self._tts_fn(text)
            return
        threading.Thread(target=self._tts_say, args=(text,), daemon=True).start()

    @staticmethod
    def _tts_say(text: str) -> None:
        try:
            import pyttsx3  # thư viện tùy chọn
            eng = pyttsx3.init()
            eng.say(text)
            eng.runAndWait()
        except Exception:
            pass

    @staticmethod
    def _beep(kind: str) -> None:
        try:
            if sys.platform == "win32":
                import winsound
                if kind == "ESCALATED":
                    for _ in range(4):
                        winsound.Beep(2400, 140)
                elif kind == "DANGER":
                    for _ in range(3):
                        winsound.Beep(2000, 150)
                elif kind == "FAULT":
                    winsound.Beep(600, 400)
                else:
                    winsound.Beep(1000, 250)
            elif sys.platform == "darwin":
                name = "Sosumi" if kind in ("DANGER", "ESCALATED") else ("Basso" if kind == "FAULT" else "Funk")
                subprocess.run(["afplay", f"/System/Library/Sounds/{name}.aiff"], check=False)
            else:
                print("\a", end="", flush=True)
        except Exception:
            pass
