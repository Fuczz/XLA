"""Kiểm thử chọn đúng khuôn mặt tài xế (drowsy/driver_select.py).

Chạy:
    python tests/test_driver_select.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from drowsy.config import DriverSelectCfg
from drowsy.detectors.base import Box
from drowsy.driver_select import DriverSelector


def test_single_face_same_as_legacy() -> None:
    sel = DriverSelector(DriverSelectCfg())
    f = Box("face", 100, 100, 220, 240)
    assert sel.select([f], (480, 640), 0.0) == 0
    assert sel.select([], (480, 640), 1.0) is None


def test_roi_priority_over_larger_passenger() -> None:
    # ROI nửa trái khung hình [0.0, 0.0, 0.5, 1.0]
    sel = DriverSelector(DriverSelectCfg(driver_roi=[0.0, 0.0, 0.5, 1.0]))
    driver = Box("face", 80, 120, 200, 260)      # tâm x=140/640=0.22 (trong ROI)
    passenger = Box("face", 380, 80, 580, 320)   # tâm x=480/640=0.75 (ngoài ROI, lớn hơn)
    assert sel.select([passenger, driver], (480, 640), 0.0) == 1


def test_sticky_iou_and_switch_after_hold() -> None:
    sel = DriverSelector(DriverSelectCfg(switch_hold_s=2.0, iou_sticky_min=0.25))
    f1 = Box("face", 100, 100, 220, 220)         # diện tích 120x120
    f2_bigger = Box("face", 350, 80, 530, 260)   # diện tích 180x180 (lớn hơn)

    # Khung đầu chỉ có f1 -> khóa vào f1
    assert sel.select([f1], (480, 640), 0.0) == 0
    # f2 lớn hơn xuất hiện lúc t=1.0 -> vẫn bám f1 vì chưa đủ switch_hold_s=2.0s
    assert sel.select([f1, f2_bigger], (480, 640), 1.0) == 0
    assert sel.select([f1, f2_bigger], (480, 640), 2.5) == 0
    # Duy trì liên tục tới t=3.1 (>= 1.0 + 2.0) -> mới chuyển sang f2
    assert sel.select([f1, f2_bigger], (480, 640), 3.1) == 1


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("PASS", fn.__name__)
    print(f"{len(fns)} test OK")
