"""Kiểm thử phân loại chớp mắt nhanh/chậm/dài và cảnh báo SLOW_BLINK.

Chạy:
    python tests/test_blink_classes.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from drowsy.config import TemporalCfg
from drowsy.detectors.base import Observation
from drowsy.monitor import DrowsinessMonitor, Level

FPS = 50


def _sim(intervals, total_s: float, cfg: TemporalCfg | None = None):
    mon = DrowsinessMonitor(cfg or TemporalCfg())
    states = []
    for i in range(int(total_s * FPS)):
        t = i / FPS
        closed = any(s <= t < e for s, e in intervals)
        states.append(mon.update(Observation(t, True, closed, False)))
    return states


def test_normal_fast_blinks_do_not_trigger_slow_blink() -> None:
    # 6 lần chớp nhanh 0.18s (< fast_blink_max_s=0.30s) -> không SLOW_BLINK, level OK
    intervals = [(2.0 + i * 3.0, 2.18 + i * 3.0) for i in range(6)]
    states = _sim(intervals, 22.0)
    last = states[-1]
    assert last.slow_blink_count == 0
    assert last.blink_dur_mean is not None and last.blink_dur_mean < 0.25
    assert all(s.level == Level.OK for s in states)


def test_three_slow_blinks_trigger_warning() -> None:
    # 3 lần chớp chậm 0.55s (trong [0.30, 1.0)) -> slow_blink_count == 3 -> WARNING SLOW_BLINK
    intervals = [(2.0, 2.55), (6.0, 6.55), (10.0, 10.55)]
    states = _sim(intervals, 13.0)
    assert states[-1].slow_blink_count == 3
    assert any(s.level == Level.WARNING and "SLOW_BLINK" in s.reasons for s in states)


def test_mean_blink_duration_triggers_warning() -> None:
    # 5 lần chớp ~0.38s (vượt blink_dur_warn_s=0.35s với đủ blink_dur_min_samples=5)
    cfg = TemporalCfg(slow_blink_warn_count=10, blink_dur_warn_s=0.35, blink_dur_min_samples=5)
    intervals = [(1.0 + i * 2.5, 1.38 + i * 2.5) for i in range(5)]
    states = _sim(intervals, 15.0, cfg)
    last = states[-1]
    assert last.blink_dur_mean is not None and last.blink_dur_mean > 0.35
    assert any(s.level == Level.WARNING and "SLOW_BLINK" in s.reasons for s in states)


def test_microsleep_not_counted_as_slow_blink() -> None:
    # Nhắm mắt 1.4s (>= slow_blink_max_s=1.0) -> tính là nhắm dài (EYES_CLOSED), KHÔNG tính slow_blink
    states = _sim([(3.0, 4.4)], 7.0)
    assert states[-1].slow_blink_count == 0
    assert any("EYES_CLOSED" in s.reasons for s in states)


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("PASS", fn.__name__)
    print(f"{len(fns)} test OK")
