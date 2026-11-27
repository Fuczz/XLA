"""Kiểm thử bỏ khung thích nghi (drowsy/scheduler.py) và an toàn cảnh báo DANGER.

Chạy:
    python tests/test_scheduler.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from drowsy.config import SchedulerCfg, TemporalCfg
from drowsy.detectors.base import Observation
from drowsy.monitor import DrowsinessMonitor, Level
from drowsy.scheduler import AdaptiveScheduler


def test_skips_when_overloaded_and_never_skips_on_warning() -> None:
    sched = AdaptiveScheduler(SchedulerCfg(enabled=True, target_fps=15.0, max_skip=2, max_stale_s=0.40))
    obs0 = Observation(0.0, True, False, False)
    assert sched.should_detect(0.0, Level.OK) is True
    # Ghi nhận suy luận chậm 120ms (> ngân sách 66.7ms của 15 FPS)
    sched.record_detection(0.0, 0.120, obs0)

    # Ở mức OK: được phép bỏ tối đa max_skip=2 khung liên tiếp
    assert sched.should_detect(0.05, Level.OK) is False
    st1 = sched.make_stale_observation(0.05)
    assert st1.stale is True and st1.t == 0.05
    assert sched.should_detect(0.10, Level.OK) is False
    sched.make_stale_observation(0.10)
    # Tới khung thứ 3 (đạt max_skip=2) -> BẮT BUỘC detect lại
    assert sched.should_detect(0.15, Level.OK) is True

    # Ở mức WARNING/DANGER -> KHÔNG BAO GIỜ bỏ khung
    sched.record_detection(0.15, 0.150, obs0)
    assert sched.should_detect(0.20, Level.WARNING) is True
    assert sched.should_detect(0.20, Level.DANGER) is True


def test_scheduler_preserves_danger_alert_under_slow_inference() -> None:
    sched = AdaptiveScheduler(SchedulerCfg(enabled=True, target_fps=15.0, max_skip=2, max_stale_s=0.40))
    mon = DrowsinessMonitor(TemporalCfg())
    levels = []
    cur_level = Level.OK
    fps = 15
    for i in range(10 * fps):
        t = i / fps
        closed = 2.0 <= t < 5.5
        if sched.should_detect(t, cur_level):
            obs = Observation(t, True, closed, False)
            sched.record_detection(t, 0.100, obs)  # giả lập suy luận chậm
        else:
            obs = sched.make_stale_observation(t)
        st = mon.update(obs)
        cur_level = st.level
        levels.append(cur_level)

    assert sched.total_skips > 0
    assert Level.WARNING in levels and Level.DANGER in levels


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("PASS", fn.__name__)
    print(f"{len(fns)} test OK")
