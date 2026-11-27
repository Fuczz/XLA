"""Kiểm thử kính thường, kính râm, độ tin cậy mắt và cảnh báo EYES_NOT_MONITORED.

Chạy:
    python tests/test_eyewear.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from drowsy.config import EyewearCfg, TemporalCfg
from drowsy.detectors.base import Box, Observation
from drowsy.eyewear import detect_sunglasses
from drowsy.monitor import DrowsinessMonitor, Level

FPS = 10


def test_sunglasses_heuristic() -> None:
    cfg = EyewearCfg()
    # Khuôn mặt sáng (má ~160), vùng mắt tối đều (kính râm ~25) -> sunglasses
    frame = np.full((240, 320, 3), 160, dtype=np.uint8)
    face = Box("face", 80, 40, 240, 200)
    eyes = [Box("eye_closed", 100, 80, 145, 110), Box("eye_closed", 175, 80, 220, 110)]
    for eb in eyes:
        frame[eb.y1:eb.y2, eb.x1:eb.x2] = 25
    assert detect_sunglasses(frame, face, eyes, cfg) == "sunglasses"

    # Mắt bình thường có độ sáng gần vùng má -> none
    frame_ok = np.full((240, 320, 3), 150, dtype=np.uint8)
    assert detect_sunglasses(frame_ok, face, eyes, cfg) == "none"


def test_sunglasses_disables_eye_alerts_keeps_head_and_yawn() -> None:
    ec = EyewearCfg(eyewear_hold_s=2.0, not_monitored_s=5.0)
    mon = DrowsinessMonitor(TemporalCfg(), eyewear_cfg=ec)

    # 6 giây đeo kính râm, mắt bị nhận nhầm là nhắm liên tục -> sau 2s eyes_reliable=False, không báo EYES_CLOSED
    states = []
    for i in range(60):
        t = i / FPS
        obs = Observation(
            t, True, eyes_closed=True, mouth_open=False,
            head_pitch=0.0, head_yaw=0.0, eyewear="sunglasses",
        )
        states.append(mon.update(obs))
    assert states[-1].eyes_reliable is False
    assert "EYES_OCCLUDED_SUNGLASSES" in states[-1].reasons
    assert "EYES_CLOSED" not in states[-1].reasons

    # Trong lúc vẫn đeo kính râm, cúi đầu lâu (>= 4s) -> vẫn phải báo DANGER HEAD_NOD!
    nod_states = []
    for i in range(60, 120):
        t = i / FPS
        obs = Observation(
            t, True, eyes_closed=True, mouth_open=False,
            head_pitch=28.0, head_yaw=0.0, eyewear="sunglasses",
        )
        nod_states.append(mon.update(obs))
    assert any(s.level == Level.DANGER and "HEAD_NOD" in s.reasons for s in nod_states)


def test_regular_glasses_do_not_reduce_reliability() -> None:
    mon = DrowsinessMonitor(TemporalCfg(), eyewear_cfg=EyewearCfg(eyewear_hold_s=2.0))
    states = []
    for i in range(50):
        t = i / FPS
        obs = Observation(t, True, eyes_closed=(t >= 2.0), mouth_open=False, eyewear="glasses")
        states.append(mon.update(obs))
    assert all(s.eyes_reliable is True for s in states)
    assert any(s.level == Level.DANGER and "EYES_CLOSED" in s.reasons for s in states)


def test_eyes_not_monitored_warning_when_no_head_or_mouth() -> None:
    ec = EyewearCfg(eyewear_hold_s=1.0, not_monitored_s=3.0)
    mon = DrowsinessMonitor(TemporalCfg(), eyewear_cfg=ec)
    states = []
    for i in range(60):  # 6s kính râm, không có đầu (head_pitch=None) và không có miệng (mouth_open=None)
        t = i / FPS
        obs = Observation(t, True, eyes_closed=None, mouth_open=None, head_pitch=None, eyewear="sunglasses")
        states.append(mon.update(obs))
    assert states[-1].eyes_reliable is False
    assert "EYES_NOT_MONITORED" in states[-1].reasons


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("PASS", fn.__name__)
    print(f"{len(fns)} test OK")
