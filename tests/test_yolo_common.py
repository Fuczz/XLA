"""Kiểm thử đóng băng hành vi của drowsy/detectors/yolo_common.py (dùng chung cho YOLO và ONNX).

Chạy:
    python tests/test_yolo_common.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from drowsy.config import DriverSelectCfg
from drowsy.detectors.base import Box
from drowsy.detectors.yolo_common import detections_to_observation
from drowsy.driver_select import DriverSelector


def test_select_driver_face_ignores_passenger_boxes() -> None:
    sel = DriverSelector(DriverSelectCfg())
    dets = [
        Box("face", 100, 80, 300, 320, 0.92),         # mặt lớn (tài xế)
        Box("face", 420, 120, 520, 240, 0.85),        # mặt nhỏ (hành khách)
        Box("eye_closed", 140, 140, 185, 165, 0.80),  # trong mặt tài xế
        Box("yawn", 170, 240, 230, 285, 0.78),        # trong mặt tài xế
        Box("eye_open", 440, 160, 480, 180, 0.99),    # nằm trong mặt hành khách -> phải bỏ qua!
        Box("mouth_closed", 450, 200, 490, 220, 0.95),  # nằm trong mặt hành khách -> phải bỏ qua!
    ]
    obs = detections_to_observation(dets, (480, 640), 1.0, sel)
    assert obs.face_found is True
    assert obs.eyes_closed is True   # không bị eye_open của hành khách làm mâu thuẫn
    assert obs.mouth_open is True
    assert len(obs.other_faces) == 1


def test_conflicting_eye_or_mouth_returns_none() -> None:
    sel = DriverSelector(DriverSelectCfg())
    dets = [
        Box("face", 100, 80, 300, 320, 0.92),
        Box("eye_closed", 140, 140, 185, 165, 0.80),  # 1 mắt nhắm / che khuất
        Box("eye_open", 210, 140, 255, 165, 0.50),    # 1 mắt mở -> mâu thuẫn, không khẳng định nhắm cả 2 mắt
        Box("yawn", 170, 240, 230, 285, 0.78),
        Box("mouth_closed", 175, 245, 225, 275, 0.55),  # mâu thuẫn miệng -> None
    ]
    obs = detections_to_observation(dets, (480, 640), 1.0, sel)
    assert obs.face_found is True
    assert obs.eyes_closed is None
    assert obs.mouth_open is None


def test_unambiguous_open_and_closed_states() -> None:
    sel = DriverSelector(DriverSelectCfg())
    dets_open = [
        Box("face", 100, 80, 300, 320, 0.92),
        Box("eye_open", 140, 140, 185, 165, 0.85),
        Box("mouth_closed", 170, 240, 230, 270, 0.80),
    ]
    obs = detections_to_observation(dets_open, (480, 640), 1.0, sel)
    assert obs.face_found is True
    assert obs.eyes_closed is False
    assert obs.mouth_open is False


def test_none_when_no_face_or_no_eyes_mouth() -> None:
    sel = DriverSelector(DriverSelectCfg())
    obs_empty = detections_to_observation([], (480, 640), 0.0, sel)
    assert obs_empty.face_found is False and obs_empty.eyes_closed is None and obs_empty.mouth_open is None

    obs_face_only = detections_to_observation([Box("face", 100, 100, 250, 260, 0.9)], (480, 640), 1.0, sel)
    assert obs_face_only.face_found is True
    assert obs_face_only.eyes_closed is None and obs_face_only.mouth_open is None


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("PASS", fn.__name__)
    print(f"{len(fns)} test OK")
