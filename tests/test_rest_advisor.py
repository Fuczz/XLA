"""Kiểm thử gợi ý nghỉ ngơi (drowsy/rest_advisor.py) với đồng hồ giả.

Chạy:
    python tests/test_rest_advisor.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from drowsy.config import RestCfg
from drowsy.monitor import Level, State
from drowsy.rest_advisor import RestAdvisor


def test_long_drive_dismiss_and_cooldown() -> None:
    cfg = RestCfg(suggest_after_min=10.0, rest_cooldown_min=5.0, break_reset_min=2.0)
    adv = RestAdvisor(cfg)

    # Bắt đầu lái t=0 -> chưa gợi ý lúc 5 phút (300s)
    assert adv.update(0.0, State(Level.OK), True, lang="vi") is None
    assert adv.update(300.0, State(Level.OK), True, lang="vi") is None

    # Đạt 10 phút (600s) -> hiện gợi ý nghỉ ngơi tiếng Việt
    msg = adv.update(600.0, State(Level.OK), True, lang="vi")
    assert msg is not None and "nghỉ ngơi" in msg and adv.active_reason == "LONG_DRIVE"

    # Bỏ qua bằng phím 'r' tại 610s -> ẩn và không hiện lại trong 5 phút cooldown
    adv.dismiss(610.0)
    assert adv.update(700.0, State(Level.OK), True, lang="vi") is None
    # Hết cooldown (610 + 301 = 911s) -> hiện lại
    assert adv.update(911.0, State(Level.OK), True, lang="vi") is not None


def test_break_resets_driving_timer_and_yawn_triggers() -> None:
    cfg = RestCfg(suggest_after_min=10.0, break_reset_min=2.0, rest_yawn_count=3, rest_yawn_window_min=10.0)
    adv = RestAdvisor(cfg)
    adv.update(0.0, State(Level.OK), True)
    adv.update(500.0, State(Level.OK), True)
    # Nghỉ giải lao (không thấy mặt từ 500s -> 650s = 2.5 phút >= break_reset_min=2.0)
    adv.update(501.0, State(Level.OK), False)
    adv.update(650.0, State(Level.OK), False)
    # Quay lại lái lúc 660s -> đồng hồ lái được đặt lại, chưa đủ 10 phút tại 1000s
    assert adv.update(660.0, State(Level.OK), True) is None
    assert adv.update(1000.0, State(Level.OK), True) is None

    # Ngáp 3 lần trong cửa sổ 10 phút -> gợi ý nghỉ
    msg = adv.update(1010.0, State(Level.OK, yawn_count=3), True)
    assert msg is not None and adv.active_reason == "FREQUENT_YAWN"


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("PASS", fn.__name__)
    print(f"{len(fns)} test OK")
