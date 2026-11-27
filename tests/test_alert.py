"""Kiểm thử hệ thống cảnh báo thông minh (drowsy/alert.py) với đồng hồ và âm thanh tiêm vào.

Chạy:
    python tests/test_alert.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from drowsy.alert import Alerter
from drowsy.config import AlertCfg
from drowsy.monitor import Level


def _make_alerter(**kwargs):
    sounds = []
    speeches = []
    cfg = AlertCfg(**kwargs)
    al = Alerter(cfg, sound_fn=sounds.append, tts_fn=speeches.append)
    return al, sounds, speeches


def test_warning_cooldown_and_10min_cap() -> None:
    al, sounds, _ = _make_alerter(warn_cooldown_s=5.0, max_alerts_per_10min=3)
    assert al.notify(Level.WARNING, 0.0) is True
    assert al.notify(Level.WARNING, 3.0) is False   # trong cooldown
    assert al.notify(Level.WARNING, 6.0) is True
    assert al.notify(Level.WARNING, 12.0) is True
    assert al.notify(Level.WARNING, 20.0) is False  # vượt quá giới hạn 3 lần/10 phút
    assert sounds == ["WARNING", "WARNING", "WARNING"]
    # Sau 10 phút (> 600s) cửa sổ trượt giải phóng -> kêu lại được
    assert al.notify(Level.WARNING, 601.0) is True


def test_danger_not_capped_and_escalates() -> None:
    al, sounds, speeches = _make_alerter(danger_cooldown_s=2.0, max_alerts_per_10min=2, escalate_s=6.0)
    # 4 lần DANGER liên tiếp (> max_alerts_per_10min=2) vẫn kêu theo cooldown
    assert al.notify(Level.DANGER, 0.0) is True
    assert al.notify(Level.DANGER, 2.5) is True
    assert al.notify(Level.DANGER, 5.0) is True
    assert sounds == ["DANGER", "DANGER", "DANGER"]
    assert speeches == []
    # Tới t=7.5s (>= escalate_s=6.0) -> leo thang bậc 3 + TTS
    assert al.notify(Level.DANGER, 7.5) is True
    assert sounds[-1] == "ESCALATED"
    assert len(speeches) == 1


def test_acknowledge_pauses_and_new_danger_breaks_ack() -> None:
    al, sounds, _ = _make_alerter(warn_cooldown_s=1.0, danger_cooldown_s=1.0, ack_pause_s=30.0)
    assert al.notify(Level.WARNING, 1.0) is True
    al.acknowledge(2.0)
    assert al.is_acknowledged(10.0) is True
    # WARNING trong thời gian tạm dừng bị chặn
    assert al.notify(Level.WARNING, 10.0) is False
    # DANGER MỚI (chuyển từ WARNING sang DANGER) phải phá acknowledge và kêu ngay!
    assert al.notify(Level.DANGER, 12.0) is True
    assert sounds == ["WARNING", "DANGER"]
    assert al.is_acknowledged(12.0) is False


def test_system_fault_alert() -> None:
    al, sounds, _ = _make_alerter(fault_cooldown_s=10.0)
    assert al.notify_fault("SYSTEM FAULT: NO_FRAME", 5.0) is True
    assert al.notify_fault("SYSTEM FAULT: NO_FRAME", 8.0) is False  # cooldown
    assert al.notify_fault("SYSTEM FAULT: NO_FRAME", 16.0) is True
    assert sounds == ["FAULT", "FAULT"]


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("PASS", fn.__name__)
    print(f"{len(fns)} test OK")
