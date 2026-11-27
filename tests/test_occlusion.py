"""Kiểm thử phân loại che khuất / mất mặt (CAMERA_BLOCKED, FACE_TURNED_AWAY, FACE_LOST, MOUTH_OCCLUDED).

Chạy:
    python tests/test_occlusion.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from drowsy.config import TemporalCfg
from drowsy.detectors.base import Observation
from drowsy.monitor import DrowsinessMonitor, Level, OcclusionStatus

FPS = 10


def test_camera_blocked_dark_frame() -> None:
    mon = DrowsinessMonitor(TemporalCfg())
    st = None
    for i in range(60):
        t = i / FPS
        face = t < 1.0
        st = mon.update(
            Observation(
                t, face, False if face else None, False if face else None,
                frame_brightness=5.0 if not face else 120.0,
                frame_contrast=2.0 if not face else 40.0,
            )
        )
    assert st.level == Level.WARNING
    assert st.occlusion == OcclusionStatus.CAMERA_BLOCKED
    assert "NO_FACE:CAMERA_BLOCKED" in st.reasons


def test_face_turned_away_classification() -> None:
    mon = DrowsinessMonitor(TemporalCfg())
    st = None
    for i in range(70):
        t = i / FPS
        if t < 2.0:
            obs = Observation(t, True, False, False, head_yaw=58.0, frame_brightness=120.0, frame_contrast=40.0)
        else:
            obs = Observation(t, False, None, None, frame_brightness=120.0, frame_contrast=40.0)
        st = mon.update(obs)
    assert st.level == Level.WARNING
    assert st.occlusion == OcclusionStatus.FACE_TURNED_AWAY
    assert "NO_FACE:FACE_TURNED_AWAY" in st.reasons


def test_face_lost_default_classification() -> None:
    mon = DrowsinessMonitor(TemporalCfg())
    st = None
    for i in range(60):
        t = i / FPS
        if t < 1.0:
            obs = Observation(t, True, False, False, head_yaw=5.0, frame_brightness=120.0, frame_contrast=40.0)
        else:
            obs = Observation(t, False, None, None, frame_brightness=120.0, frame_contrast=40.0)
        st = mon.update(obs)
    assert st.level == Level.WARNING
    assert st.occlusion == OcclusionStatus.FACE_LOST
    assert "NO_FACE:FACE_LOST" in st.reasons


def test_mouth_occluded_informational_and_no_yawn() -> None:
    mon = DrowsinessMonitor(TemporalCfg())
    states = []
    for i in range(80):  # 8 giây, mouth_open = None liên tục (>= mouth_occl_s=5.0)
        t = i / FPS
        states.append(mon.update(Observation(t, True, False, None, frame_brightness=120.0, frame_contrast=40.0)))
    assert states[-1].occlusion == OcclusionStatus.MOUTH_OCCLUDED
    assert states[-1].yawn_count == 0
    assert all(s.level == Level.OK for s in states)


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("PASS", fn.__name__)
    print(f"{len(fns)} test OK")
