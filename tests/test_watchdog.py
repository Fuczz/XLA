"""Kiểm thử CameraWatchdog (drowsy/service.py) bằng đồng hồ giả: khung đứng -> fault -> backoff -> hồi phục.

Chạy:
    python tests/test_watchdog.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from drowsy.service import CameraWatchdog


def test_watchdog_fault_backoff_and_recovery() -> None:
    wd = CameraWatchdog(watchdog_s=5.0, backoff_base_s=2.0, backoff_max_s=10.0)
    wd.on_frame(0.0)
    # Chưa quá 5s -> không fault
    assert wd.check(4.0, reopen_fn=lambda: True) == (False, False)

    calls = []

    def fail_twice_then_ok() -> bool:
        calls.append(len(calls) + 1)
        return len(calls) >= 3

    # t=6.0 (>= 5.0s) -> fault + lần thử 1 (thất bại), next_retry = 6.0 + 2.0 = 8.0
    assert wd.check(6.0, reopen_fn=fail_twice_then_ok) == (True, False)
    assert len(calls) == 1
    # t=7.0 (< 8.0) -> vẫn fault, chưa gọi lại vì đang backoff
    assert wd.check(7.0, reopen_fn=fail_twice_then_ok) == (True, False)
    assert len(calls) == 1
    # t=8.5 (>= 8.0) -> lần thử 2 (thất bại), next_retry = 8.5 + 4.0 = 12.5
    assert wd.check(8.5, reopen_fn=fail_twice_then_ok) == (True, False)
    assert len(calls) == 2
    # t=13.0 (>= 12.5) -> lần thử 3 thành công -> hồi phục, fault_active=False
    assert wd.check(13.0, reopen_fn=fail_twice_then_ok) == (False, True)
    assert wd.fault_active is False and wd.attempts == 0


if __name__ == "__main__":
    test_watchdog_fault_backoff_and_recovery()
    print("PASS test_watchdog_fault_backoff_and_recovery")
    print("1 test OK")
