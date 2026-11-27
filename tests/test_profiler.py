"""Kiểm thử StageProfiler (drowsy/profiler.py) với đồng hồ giả.

Chạy:
    python tests/test_profiler.py
"""
from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from drowsy.profiler import StageProfiler


def test_profiler_p50_p95_and_zero_overhead_when_disabled() -> None:
    # Khi tắt: không ghi nhận mẫu nào
    p_off = StageProfiler(enabled=False)
    with p_off.measure("infer"):
        pass
    p_off.tick_frame()
    assert p_off.summary()["frames"] == 0 and p_off.summary()["stages"] == {}

    # Khi bật với đồng hồ giả xác định: 5 mẫu infer = [10, 20, 30, 40, 50] ms -> p50 = 30.0 ms
    now = [0.0]

    def fake_clock() -> float:
        return now[0]

    p_on = StageProfiler(enabled=True, clock_fn=fake_clock)
    for ms in (10, 20, 30, 40, 50):
        p_on.tick_frame()
        with p_on.measure("infer"):
            now[0] += ms / 1000.0
    s = p_on.summary()
    assert s["frames"] == 5
    assert math.isclose(s["stages"]["infer"]["p50_ms"], 30.0, abs_tol=0.1)
    assert s["stages"]["infer"]["p95_ms"] >= 45.0

    with tempfile.TemporaryDirectory() as tmp:
        out = p_on.save_json(Path(tmp) / "profile.json")
        assert out.exists()


if __name__ == "__main__":
    test_profiler_p50_p95_and_zero_overhead_when_disabled()
    print("PASS test_profiler_p50_p95_and_zero_overhead_when_disabled")
    print("1 test OK")
