"""Kiểm thử tiền xử lý letterbox, giải mã tensor YOLOv8 ONNX, NMS và tương đương Observation.

Chạy:
    python tests/test_onnx_postprocess.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from drowsy.config import DriverSelectCfg
from drowsy.constants import CLASS_NAMES
from drowsy.detectors.onnx_backend import decode_yolov8_output, letterbox, nms_numpy, preprocess_onnx
from drowsy.detectors.yolo_common import detections_to_observation
from drowsy.driver_select import DriverSelector


def test_letterbox_and_inverse_mapping() -> None:
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    tensor, ratio, (dw, dh) = preprocess_onnx(img, imgsz=640)
    assert tensor.shape == (1, 3, 640, 640) and tensor.dtype == np.float32
    assert abs(ratio - 1.0) < 1e-5 and abs(dw - 0.0) < 1e-5 and abs(dh - 80.0) < 1e-5

    # Tạo tensor YOLOv8 giả dạng (1, 4+5, 3): 1 mặt, 2 box eye_closed chồng nhau (NMS giữ 1)
    out = np.zeros((1, 4 + len(CLASS_NAMES), 3), dtype=np.float32)
    # Box 0: face ở ảnh gốc [100, 60, 300, 300] -> cx=200, cy=180+dh=260, w=200, h=240
    out[0, :4, 0] = [200.0, 260.0, 200.0, 240.0]
    out[0, 4 + 0, 0] = 0.90  # face
    # Box 1: eye_closed ở ảnh gốc [140, 120, 180, 140] -> cx=160, cy=130+80=210, w=40, h=20
    out[0, :4, 1] = [160.0, 210.0, 40.0, 20.0]
    out[0, 4 + 2, 1] = 0.85  # eye_closed
    # Box 2: trùng gần như hệt Box 1 nhưng conf thấp hơn -> phải bị NMS loại
    out[0, :4, 2] = [161.0, 210.0, 40.0, 20.0]
    out[0, 4 + 2, 2] = 0.65

    conf_map = {n: 0.4 for n in CLASS_NAMES}
    boxes = decode_yolov8_output(out, ratio, (dw, dh), (480, 640), CLASS_NAMES, conf_map, iou_thresh=0.5)
    assert len(boxes) == 2, boxes
    face_b = next(b for b in boxes if b.label == "face")
    assert abs(face_b.x1 - 100) <= 1 and abs(face_b.y1 - 60) <= 1 and abs(face_b.x2 - 300) <= 1 and abs(face_b.y2 - 300) <= 1

    obs = detections_to_observation(boxes, (480, 640), 1.0, DriverSelector(DriverSelectCfg()))
    assert obs.face_found is True and obs.eyes_closed is True


def test_nms_numpy_suppresses_duplicates() -> None:
    boxes = np.array([[10, 10, 50, 50], [11, 11, 51, 51], [100, 100, 140, 140]], dtype=np.float32)
    scores = np.array([0.9, 0.7, 0.8], dtype=np.float32)
    keep = nms_numpy(boxes, scores, iou_thresh=0.5)
    assert keep == [0, 2]


if __name__ == "__main__":
    test_letterbox_and_inverse_mapping()
    print("PASS test_letterbox_and_inverse_mapping")
    test_nms_numpy_suppresses_duplicates()
    print("PASS test_nms_numpy_suppresses_duplicates")
    try:
        import onnxruntime  # noqa: F401
        print("PASS test_onnxruntime_available")
    except ImportError:
        print("SKIP: chưa cài onnxruntime (cài bằng `pip install -r requirements-edge.txt`)")
