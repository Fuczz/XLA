"""Backend YOLOv8n dùng weights tự huấn luyện (5 hoặc 7 lớp, dùng chung yolo_common)."""
from __future__ import annotations

import json
from pathlib import Path

from ..config import DriverSelectCfg
from ..driver_select import DriverSelector
from .base import Box, Detector, Observation
from .yolo_common import detections_to_observation


class YoloDetector(Detector):
    def __init__(self, cfg, driver_cfg: DriverSelectCfg | None = None):  # cfg: YoloCfg
        from ultralytics import YOLO
        if not Path(cfg.weights).exists():
            raise FileNotFoundError(
                f"Không thấy weights '{cfg.weights}'. Hãy train xong (scripts/train.py) rồi "
                f"đặt best.pt vào đó, hoặc chạy tạm với --backend mediapipe."
            )
        self.cfg = cfg
        self.selector = DriverSelector(driver_cfg or DriverSelectCfg())
        self.model = YOLO(cfg.weights)
        names = set(self.model.names.values()) if isinstance(self.model.names, dict) else set(self.model.names)
        self._has_eyewear_classes = bool({"glasses", "sunglasses"} & names)
        meta_p = Path(cfg.weights).with_suffix(".json")
        if meta_p.exists():
            try:
                meta = json.loads(meta_p.read_text(encoding="utf-8"))
                print(
                    f"[yolo] model={Path(cfg.weights).name} | dataset={meta.get('dataset_version', 'unknown')} "
                    f"(hash={meta.get('dataset_hash', 'unknown')}) | git={meta.get('git_commit', 'unknown')}"
                )
            except Exception:
                pass

    def detect(self, frame_bgr, t: float) -> Observation:
        cfg = self.cfg
        res = self.model.predict(
            frame_bgr, imgsz=cfg.imgsz, iou=cfg.iou, conf=min(cfg.conf.values()),
            device=cfg.device or None, verbose=False,
        )[0]

        dets = []
        for b in res.boxes:
            name = self.model.names[int(b.cls)]
            conf = float(b.conf)
            if conf < cfg.conf.get(name, 0.5):
                continue
            x1, y1, x2, y2 = (int(v) for v in b.xyxy[0].tolist())
            dets.append(Box(name, x1, y1, x2, y2, conf))

        h, w = frame_bgr.shape[:2]
        return detections_to_observation(dets, (h, w), t, self.selector, self._has_eyewear_classes)
