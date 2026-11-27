"""Kiểm thử DetectionSession (drowsy/session.py) bằng detector giả lập, không cần camera.

Chạy:
    python tests/test_session.py
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from drowsy.config import Config
from drowsy.detectors.base import Detector, Observation
from drowsy.monitor import DrowsinessMonitor, Level
from drowsy.session import DetectionSession, format_backend_summary


def test_format_backend_summary() -> None:
    import json
    import tempfile

    cfg = Config()
    assert cfg.backend == "mediapipe"
    s_mp = format_backend_summary(cfg)
    assert "[backend] mediapipe" in s_mp

    with tempfile.TemporaryDirectory() as tmp:
        w = Path(tmp) / "best.pt"
        w.write_bytes(b"pt")
        (Path(tmp) / "best.json").write_text(
            json.dumps({"dataset_version": "drowsy_v1", "dataset_hash": "abc123", "git_commit": "deadbee"}),
            encoding="utf-8",
        )
        cfg.backend = "yolo"
        cfg.yolo.weights = str(w)
        s_yolo = format_backend_summary(cfg)
        assert "[backend] yolo" in s_yolo
        assert "best.pt" in s_yolo
        assert "drowsy_v1" in s_yolo and "abc123" in s_yolo


class FakeDetector(Detector):
    supports_calibration = True

    def __init__(self, fn: Callable[[float], Observation]):
        self._fn = fn
        self.closed = False

    def detect(self, frame_bgr, t: float) -> Observation:
        return self._fn(t)

    def close(self) -> None:
        self.closed = True


def test_session_matches_direct_monitor() -> None:
    cfg = Config()
    cfg.alert.sound = False
    frame = np.zeros((120, 160, 3), dtype=np.uint8)

    def obs_fn(t: float) -> Observation:
        closed = 2.0 <= t < 5.0
        return Observation(t, True, closed, False, 0.14 if closed else 0.28, 0.20)

    mon = DrowsinessMonitor(cfg.temporal)
    sess = DetectionSession(cfg, detector=FakeDetector(obs_fn), sound_fn=lambda _: None)

    direct_levels = []
    sess_levels = []
    for i in range(100):
        t = i * 0.1
        direct_levels.append(mon.update(obs_fn(t)).level)
        res = sess.process_frame(frame, t, wall=t, draw=True)
        sess_levels.append(res.state.level)
        assert res.frame_bgr.shape == frame.shape

    assert sess_levels == direct_levels
    assert Level.DANGER in sess_levels
    sess.close()


def test_session_system_fault_detection() -> None:
    cfg = Config()
    cfg.alert.fault_no_frame_s = 3.0
    cfg.alert.min_fps = 5.0
    cfg.alert.low_fps_fault_s = 2.0
    sounds = []
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    det = FakeDetector(lambda t: Observation(t, True, False, False, 0.28, 0.20))
    sess = DetectionSession(cfg, detector=det, sound_fn=sounds.append)

    # Kiểm tra mất khung > 3s -> SYSTEM FAULT: NO_FRAME
    assert sess.check_no_frame(0.0) is None
    fault = sess.check_no_frame(3.5)
    assert fault is not None and "SYSTEM FAULT" in fault
    assert "FAULT" in sounds

    # Kiểm tra FPS thấp kéo dài (2 FPS < 5 FPS trong 3s) -> SYSTEM FAULT: LOW_FPS
    low_fps_faults = []
    for i in range(10):
        t = 10.0 + i * 0.5  # 2 FPS
        res = sess.process_frame(frame, t, wall=t, draw=False)
        if res.fault_reason:
            low_fps_faults.append(res.fault_reason)
    assert any("LOW_FPS" in f for f in low_fps_faults)
    sess.close()


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("PASS", fn.__name__)
    print(f"{len(fns)} test OK")
