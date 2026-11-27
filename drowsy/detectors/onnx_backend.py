"""Backend ONNX độc lập (dùng onnxruntime + NumPy/OpenCV, KHÔNG phụ thuộc torch/ultralytics)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from ..config import DriverSelectCfg, OnnxCfg
from ..constants import CLASS_NAMES
from ..driver_select import DriverSelector
from .base import Box, Detector, Observation
from .yolo_common import detections_to_observation

PROVIDER_MAP: Dict[str, str] = {
    "cpu": "CPUExecutionProvider",
    "cuda": "CUDAExecutionProvider",
    "openvino": "OpenVINOExecutionProvider",
    "coreml": "CoreMLExecutionProvider",
    "tensorrt": "TensorrtExecutionProvider",
}


def letterbox(
    img_bgr: np.ndarray,
    new_shape: int = 640,
    color: Tuple[int, int, int] = (114, 114, 114),
) -> Tuple[np.ndarray, float, Tuple[float, float]]:
    """Thu phóng giữ tỉ lệ khung hình và đệm viền thành kích thước vuông `new_shape x new_shape`."""
    h, w = img_bgr.shape[:2]
    ratio = min(float(new_shape) / h, float(new_shape) / w)
    new_w, new_h = int(round(w * ratio)), int(round(h * ratio))
    dw = (new_shape - new_w) / 2.0
    dh = (new_shape - new_h) / 2.0

    resized = cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR) if (w != new_w or h != new_h) else img_bgr
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return padded, ratio, (dw, dh)


def preprocess_onnx(img_bgr: np.ndarray, imgsz: int = 640) -> Tuple[np.ndarray, float, Tuple[float, float]]:
    """Tiền xử lý YOLOv8 ONNX: letterbox -> RGB -> [0, 1] -> NCHW float32."""
    padded, ratio, pad = letterbox(img_bgr, imgsz)
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    tensor = np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.float32) / 255.0
    return tensor[None, ...], ratio, pad


def nms_numpy(boxes_xyxy: np.ndarray, scores: np.ndarray, iou_thresh: float = 0.5) -> List[int]:
    """Non-Maximum Suppression thuần NumPy trả về danh sách chỉ số được giữ lại."""
    if len(boxes_xyxy) == 0:
        return []
    x1, y1, x2, y2 = boxes_xyxy[:, 0], boxes_xyxy[:, 1], boxes_xyxy[:, 2], boxes_xyxy[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: List[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / np.maximum(areas[i] + areas[rest] - inter, 1e-9)
        order = rest[iou <= iou_thresh]
    return keep


def decode_yolov8_output(
    output: np.ndarray,
    ratio: float,
    pad: Tuple[float, float],
    orig_shape: Tuple[int, int],
    class_names: Sequence[str],
    conf_map: Dict[str, float],
    iou_thresh: float = 0.5,
) -> List[Box]:
    """Giải mã tensor đầu ra YOLOv8 ONNX shape `(1, 4+C, N)` hoặc `(1, N, 4+C)` sang danh sách Box."""
    arr = np.asarray(output, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    num_cls = len(class_names)
    expected = 4 + num_cls
    if arr.shape[0] == expected and arr.shape[1] != expected:
        arr = arr.T  # -> (N, 4+C)
    elif arr.shape[1] != expected:
        raise ValueError(f"Kích thước tensor YOLOv8 không khớp {num_cls} lớp: {arr.shape}")

    cx, cy, bw, bh = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
    cls_scores = arr[:, 4:]
    cls_ids = np.argmax(cls_scores, axis=1)
    confs = cls_scores[np.arange(len(cls_ids)), cls_ids]

    dw, dh = pad
    oh, ow = orig_shape[0], orig_shape[1]
    x1 = np.clip((cx - bw / 2.0 - dw) / ratio, 0.0, float(ow))
    y1 = np.clip((cy - bh / 2.0 - dh) / ratio, 0.0, float(oh))
    x2 = np.clip((cx + bw / 2.0 - dw) / ratio, 0.0, float(ow))
    y2 = np.clip((cy + bh / 2.0 - dh) / ratio, 0.0, float(oh))
    boxes_all = np.stack([x1, y1, x2, y2], axis=1)

    dets: List[Box] = []
    for cid, name in enumerate(class_names):
        thr = float(conf_map.get(name, 0.5))
        mask = (cls_ids == cid) & (confs >= thr)
        if not np.any(mask):
            continue
        sub_boxes = boxes_all[mask]
        sub_scores = confs[mask]
        keep = nms_numpy(sub_boxes, sub_scores, iou_thresh=iou_thresh)
        for k in keep:
            bx1, by1, bx2, by2 = sub_boxes[k]
            dets.append(Box(name, int(round(bx1)), int(round(by1)), int(round(bx2)), int(round(by2)), float(sub_scores[k])))
    return dets


class OnnxDetector(Detector):
    """Backend suy luận YOLOv8 qua onnxruntime (không cần torch/ultralytics)."""

    def __init__(self, cfg: OnnxCfg, driver_cfg: Optional[DriverSelectCfg] = None):
        try:
            import onnxruntime as ort  # lazy import
        except ImportError as exc:
            raise ImportError(
                "Chưa cài onnxruntime. Hãy chạy: pip install -r requirements-edge.txt"
            ) from exc

        wpath = Path(cfg.weights)
        if not wpath.exists():
            raise FileNotFoundError(
                f"Không thấy model ONNX '{cfg.weights}'. Hãy xuất bằng scripts/export_model.py trước."
            )

        self.cfg = cfg
        self.selector = DriverSelector(driver_cfg or DriverSelectCfg())
        self.class_names: List[str] = list(CLASS_NAMES)
        meta_p = wpath.with_suffix(".json")
        if meta_p.exists():
            try:
                meta = json.loads(meta_p.read_text(encoding="utf-8"))
                names = meta.get("names")
                if isinstance(names, dict):
                    self.class_names = [names[str(i)] for i in range(len(names))]
                elif isinstance(names, list) and names:
                    self.class_names = [str(n) for n in names]
            except Exception:
                pass
        self._has_eyewear_classes = bool({"glasses", "sunglasses"} & set(self.class_names))

        sess_opts = ort.SessionOptions()
        if cfg.num_threads > 0:
            sess_opts.intra_op_num_threads = int(cfg.num_threads)

        avail = set(ort.get_available_providers())
        wanted = [PROVIDER_MAP.get(p.lower(), p) for p in cfg.providers]
        providers = [p for p in wanted if p in avail]
        if "CPUExecutionProvider" not in providers:
            providers.append("CPUExecutionProvider")

        self.session = ort.InferenceSession(str(wpath), sess_options=sess_opts, providers=providers)
        self._input_name = self.session.get_inputs()[0].name

    def detect(self, frame_bgr, t: float) -> Observation:
        tensor, ratio, pad = preprocess_onnx(frame_bgr, imgsz=self.cfg.imgsz)
        outputs = self.session.run(None, {self._input_name: tensor})
        h, w = frame_bgr.shape[:2]
        dets = decode_yolov8_output(
            outputs[0], ratio, pad, (h, w), self.class_names, self.cfg.conf, iou_thresh=self.cfg.iou
        )
        return detections_to_observation(dets, (h, w), t, self.selector, self._has_eyewear_classes)
