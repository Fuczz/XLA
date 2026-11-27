"""Xuất model YOLOv8 sang ONNX / OpenVINO / TFLite / TensorRT kèm metadata và kiểm tra tương đương.

Ví dụ:
    python scripts/export_model.py --weights models/best.pt --format onnx --imgsz 640
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from drowsy.detectors.base import Box
from drowsy.driver_select import box_iou


def compare_box_lists(
    ref_boxes: Sequence[Box],
    exp_boxes: Sequence[Box],
    iou_tol: float = 0.85,
    conf_tol: float = 0.05,
) -> Tuple[bool, str]:
    """So sánh hai danh sách Box giữa PyTorch gốc và model đã xuất."""
    if len(ref_boxes) != len(exp_boxes):
        return False, f"Khác số lượng box: ref={len(ref_boxes)} vs exported={len(exp_boxes)}"
    for rb in ref_boxes:
        matches = [
            eb for eb in exp_boxes
            if eb.label == rb.label
            and box_iou(rb, eb) >= iou_tol
            and abs(rb.conf - eb.conf) <= conf_tol
        ]
        if not matches:
            return False, f"Không tìm thấy box tương đương cho {rb}"
    return True, "OK"


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Xuất model YOLOv8 sang định dạng triển khai biên và kiểm tra tương đương")
    ap.add_argument("--weights", default="models/best.pt")
    ap.add_argument("--format", choices=["onnx", "openvino", "tflite", "engine"], default="onnx")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--half", action="store_true")
    ap.add_argument("--int8", action="store_true")
    ap.add_argument("--data", help="File data.yaml (cần khi dùng --int8)")
    ap.add_argument("--samples", type=int, default=5, help="Số ảnh mẫu kiểm tra tương đương")
    ap.add_argument("--iou-tol", type=float, default=0.80)
    ap.add_argument("--conf-tol", type=float, default=0.08)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        import ultralytics
        from ultralytics import YOLO
    except ImportError:
        print(
            "Thiếu thư viện ultralytics để xuất model. Hãy cài bằng `pip install ultralytics` "
            "hoặc chạy trên Colab/Kaggle.",
            file=sys.stderr,
        )
        return 1

    wpath = Path(args.weights)
    if not wpath.exists():
        print(f"Lỗi: không tìm thấy file trọng số '{wpath}'.", file=sys.stderr)
        return 1

    model = YOLO(str(wpath))
    export_kwargs: Dict[str, Any] = {"format": args.format, "imgsz": args.imgsz, "half": args.half, "int8": args.int8}
    if args.data:
        export_kwargs["data"] = args.data
    exported_path = Path(str(model.export(**export_kwargs)))
    print(f"Đã xuất model: {exported_path}")

    # Ghi metadata <model>.json
    src_meta_p = wpath.with_suffix(".json")
    src_meta = json.loads(src_meta_p.read_text(encoding="utf-8")) if src_meta_p.exists() else {}
    meta = {
        "format": args.format,
        "imgsz": args.imgsz,
        "half": args.half,
        "int8": args.int8,
        "names": {str(k): v for k, v in model.names.items()} if isinstance(model.names, dict) else list(model.names),
        "ultralytics_version": getattr(ultralytics, "__version__", "unknown"),
        "dataset_hash": src_meta.get("dataset_hash", "unknown"),
        "source_weights": str(wpath),
    }
    meta_p = exported_path.with_suffix(".json")
    meta_p.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Đã ghi metadata: {meta_p}")

    # Kiểm tra tương đương trên ảnh mẫu giả lập nếu là onnx
    if args.format == "onnx":
        exp_model = YOLO(str(exported_path))
        rng = np.random.default_rng(0)
        for i in range(max(1, args.samples)):
            img = rng.integers(0, 255, size=(args.imgsz, args.imgsz, 3), dtype=np.uint8)
            r1 = model.predict(img, imgsz=args.imgsz, conf=0.25, verbose=False)[0]
            r2 = exp_model.predict(img, imgsz=args.imgsz, conf=0.25, verbose=False)[0]
            b1 = [Box(model.names[int(b.cls)], *map(int, b.xyxy[0].tolist()), float(b.conf)) for b in r1.boxes]
            b2 = [Box(exp_model.names[int(b.cls)], *map(int, b.xyxy[0].tolist()), float(b.conf)) for b in r2.boxes]
            ok, msg = compare_box_lists(b1, b2, iou_tol=args.iou_tol, conf_tol=args.conf_tol)
            if not ok:
                print(f"[FAIL] Kiểm tra tương đương mẫu {i}: {msg}", file=sys.stderr)
                return 1
        print(f"[PASS] Model ONNX tương đương PyTorch trên {args.samples} ảnh mẫu.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
