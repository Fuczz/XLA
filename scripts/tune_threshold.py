"""Tìm ngưỡng tin cậy theo từng lớp từ TẬP VAL (điểm F1 cao nhất) và ghi vào config.

  python scripts/tune_threshold.py --weights models/best.pt --data datasets/drowsy/data.yaml

Lưu ý: chọn ngưỡng trên val, báo cáo kết quả cuối trên test. Với lớp quan trọng cho an toàn
(eye_closed, yawn) bạn có thể hạ ngưỡng thủ công một chút để ưu tiên recall, đổi lại nhiều cảnh báo
nhầm hơn - lớp đánh giá theo thời gian trong monitor.py sẽ lọc bớt nhiễu đó.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from drowsy.config import load_config, save_config  # noqa: E402
from scripts.train import read_dataset_manifest_info  # noqa: E402


def smooth(y: np.ndarray, k: int = 31) -> np.ndarray:
    pad = np.pad(y, (k // 2, k // 2), mode="edge")
    return np.convolve(pad, np.ones(k) / k, mode="valid")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="models/best.pt")
    ap.add_argument("--data", required=True)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default=None)
    ap.add_argument("--min-conf", type=float, default=0.15)
    ap.add_argument("--max-conf", type=float, default=0.85)
    args = ap.parse_args()

    from ultralytics import YOLO
    model = YOLO(args.weights)
    m = model.val(data=args.data, split="val", imgsz=args.imgsz, device=args.device,
                  conf=0.001, iou=0.6, plots=False, verbose=False)
    px = np.asarray(m.box.px)
    f1 = np.asarray(m.box.f1_curve)

    cfg = load_config(args.config)
    print(f"{'class':14s} {'best conf':>9s} {'F1':>6s}")
    for row, cid in enumerate(m.box.ap_class_index):
        name = model.names[int(cid)]
        curve = smooth(f1[row])
        k = int(curve.argmax())
        conf = float(np.clip(px[k], args.min_conf, args.max_conf))
        cfg.yolo.conf[name] = round(conf, 2)
        print(f"{name:14s} {conf:9.2f} {curve[k]:6.3f}")
    save_config(cfg, args.config)
    print(f"Đã cập nhật ngưỡng vào {args.config}")

    # Ghi ngưỡng đã chọn và dataset_hash vào models/best.json cạnh file weights
    best_json = Path(args.weights).with_suffix(".json")
    meta = json.loads(best_json.read_text(encoding="utf-8")) if best_json.exists() else {}
    ds_info = read_dataset_manifest_info(args.data)
    meta["tuned_conf"] = dict(cfg.yolo.conf)
    meta["dataset_hash"] = ds_info["dataset_hash"]
    meta.setdefault("dataset_version", ds_info["dataset_version"])
    best_json.parent.mkdir(parents=True, exist_ok=True)
    best_json.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Đã cập nhật metadata vào {best_json}")


if __name__ == "__main__":
    main()
