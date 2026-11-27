"""Kiểm thử hiệu chỉnh thích nghi chậm và ràng buộc chống trôi (drowsy/adaptive.py).

Chạy:
    python tests/test_adaptive.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from drowsy.adaptive import AdaptiveBaseline
from drowsy.config import AdaptiveCfg, Config
from drowsy.detectors.base import Observation
from drowsy.monitor import Level, State


def test_learns_when_ok_and_clamps_max_drift() -> None:
    cfg = Config()
    cfg.mediapipe.ear_thresh = 0.21
    cfg.mediapipe.calib_ear_ratio = 0.70
    cfg.adaptive = AdaptiveCfg(enabled=True, alpha=0.1, learn_s=2.0, max_drift=0.03)
    ab = AdaptiveBaseline(cfg.adaptive, cfg)

    # EAR rất cao (0.45 -> target = 0.315), vượt quá base + max_drift = 0.24
    for i in range(60):
        t = i * 0.1
        obs = Observation(t, True, eyes_closed=False, mouth_open=False, eye_score=0.45, head_yaw=2.0)
        st = State(Level.OK, eyes_reliable=True)
        ab.update(obs, st, cfg)

    # Đã học tăng lên nhưng bị chặn đúng ở base + max_drift = 0.24
    assert cfg.mediapipe.ear_thresh > 0.21
    assert cfg.mediapipe.ear_thresh <= 0.21 + 0.03 + 1e-6


def test_does_not_learn_during_alert_or_unreliable_eyes() -> None:
    cfg = Config()
    cfg.mediapipe.ear_thresh = 0.21
    cfg.adaptive = AdaptiveCfg(enabled=True, alpha=0.2, learn_s=0.0, max_drift=0.05)
    ab = AdaptiveBaseline(cfg.adaptive, cfg)

    for i in range(40):
        t = i * 0.1
        obs = Observation(t, True, eyes_closed=False, mouth_open=False, eye_score=0.10, head_yaw=0.0)
        # Khi WARNING/DANGER -> không học
        assert ab.update(obs, State(Level.WARNING, eyes_reliable=True), cfg) is False
        assert ab.update(obs, State(Level.DANGER, eyes_reliable=True), cfg) is False
        # Khi eyes_reliable=False -> không học
        assert ab.update(obs, State(Level.OK, eyes_reliable=False), cfg) is False
        # Khi quay đầu lớn -> không học
        obs_yaw = Observation(t, True, eyes_closed=False, mouth_open=False, eye_score=0.10, head_yaw=30.0)
        assert ab.update(obs_yaw, State(Level.OK, eyes_reliable=True), cfg) is False

    assert math.isclose(cfg.mediapipe.ear_thresh, 0.21)


def test_reset_restores_baseline() -> None:
    cfg = Config()
    cfg.mediapipe.ear_thresh = 0.21
    cfg.adaptive = AdaptiveCfg(enabled=True, alpha=0.2, learn_s=0.0, max_drift=0.05)
    ab = AdaptiveBaseline(cfg.adaptive, cfg)
    obs = Observation(1.0, True, False, False, eye_score=0.35, head_yaw=0.0)
    assert ab.update(obs, State(Level.OK, eyes_reliable=True), cfg) is True
    assert not math.isclose(cfg.mediapipe.ear_thresh, 0.21)

    cfg.mediapipe.ear_thresh = 0.20
    ab.reset(cfg)
    assert math.isclose(ab.base_ear_thresh, 0.20)
    assert math.isclose(ab.current_ear_thresh, 0.20)


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("PASS", fn.__name__)
    print(f"{len(fns)} test OK")
