"""Huấn luyện YOLOv8n, theo dõi thí nghiệm (TensorBoard/W&B tùy chọn), đánh giá test và ghi run_info.json.

Ví dụ (Colab/Kaggle có GPU):
  python scripts/train.py --data datasets/drowsy/data.yaml --epochs 100 --imgsz 640 --batch 32 --tracker tensorboard
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import yaml


def get_git_commit(cwd: Optional[str | Path] = None) -> str:
    """Lấy mã commit git hiện tại; trả về 'unknown' nếu không có git hoặc không phải repo."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(cwd) if cwd else None,
            capture_output=True, text=True, check=False, timeout=5,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except Exception:
        pass
    return "unknown"


def read_dataset_manifest_info(data_yaml_path: str | Path) -> Dict[str, str]:
    """Đọc version và dataset_hash từ MANIFEST.json nằm cùng thư mục với data.yaml."""
    mp = Path(data_yaml_path).resolve().parent / "MANIFEST.json"
    if not mp.exists():
        return {"dataset_version": "unknown", "dataset_hash": "unknown"}
    try:
        d = json.loads(mp.read_text(encoding="utf-8"))
        return {
            "dataset_version": str(d.get("version", "unknown")),
            "dataset_hash": str(d.get("dataset_hash", "unknown")),
        }
    except Exception:
        return {"dataset_version": "unknown", "dataset_hash": "unknown"}


def init_tracker(tracker: str, project: str, name: str, params: Dict[str, Any]) -> Tuple[str, Optional[Any]]:
    """Khởi tạo tracker tùy chọn (none|tensorboard|wandb) bằng lazy import; thiếu thư viện chỉ cảnh báo."""
    if tracker == "none":
        return "none", None
    if tracker == "tensorboard":
        try:
            import tensorboard  # noqa: F401
            return "tensorboard", None
        except ImportError:
            print("[cảnh báo] Chưa cài tensorboard; tiếp tục chạy không có TensorBoard.", file=sys.stderr)
            return "none", None
    if tracker == "wandb":
        try:
            import wandb
            run = wandb.init(project=project, name=name, config=params)
            return "wandb", run
        except ImportError:
            print("[cảnh báo] Chưa cài wandb; tiếp tục chạy không có W&B.", file=sys.stderr)
            return "none", None
        except Exception as exc:
            print(f"[cảnh báo] Không khởi tạo được W&B ({exc}); tiếp tục chạy.", file=sys.stderr)
            return "none", None
    return "none", None


def _safe_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _load_data_yaml_names(data_yaml: Optional[str | Path]) -> Dict[int, str]:
    if not data_yaml:
        return {}
    p = Path(data_yaml)
    if not p.exists():
        return {}
    try:
        raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        names = raw.get("names")
        if isinstance(names, dict):
            return {int(k): str(v) for k, v in names.items()}
        if isinstance(names, list):
            return {i: str(v) for i, v in enumerate(names)}
    except Exception:
        pass
    return {}


def extract_eval_metrics(
    val_res: Any,
    data_yaml: Optional[str | Path] = None,
    split: str = "test",
) -> Dict[str, Any]:
    """Trích xuất chỉ số tổng hợp và theo từng lớp từ đối tượng DetMetrics của Ultralytics.

    Giữ tương thích các trường cũ (`test_map50`, `test_map50_95`). Nếu API không cung cấp
    một chỉ số hoặc lớp không có mẫu ground-truth trong split, ghi `None` kèm lý do.
    """
    box = getattr(val_res, "box", None)
    metrics: Dict[str, Any] = {
        "split": split,
        "test_map50": _safe_float(getattr(box, "map50", None)),
        "test_map50_95": _safe_float(getattr(box, "map", None)),
        "test_precision": _safe_float(getattr(box, "mp", None)),
        "test_recall": _safe_float(getattr(box, "mr", None)),
        "per_class": {},
    }

    names_map = _load_data_yaml_names(data_yaml)
    res_names = getattr(val_res, "names", None)
    if isinstance(res_names, dict):
        for k, v in res_names.items():
            names_map.setdefault(int(k), str(v))
    elif isinstance(res_names, (list, tuple)):
        for i, v in enumerate(res_names):
            names_map.setdefault(i, str(v))

    ap_idx = getattr(val_res, "ap_class_index", None)
    if ap_idx is None and box is not None:
        ap_idx = getattr(box, "ap_class_index", None)
    class_result_fn = getattr(box, "class_result", None)

    if ap_idx is None or not callable(class_result_fn):
        metrics["per_class_unavailable_reason"] = (
            "API kết quả Ultralytics không cung cấp ap_class_index hoặc box.class_result"
        )
        return metrics

    nt_per_image = getattr(val_res, "nt_per_image", None)
    nt_per_class = getattr(val_res, "nt_per_class", None)
    seen_cids = set()

    for row, raw_cid in enumerate(list(ap_idx)):
        cid = int(raw_cid)
        seen_cids.add(cid)
        cname = names_map.get(cid, str(cid))
        try:
            p, r, ap50, ap = class_result_fn(row)
        except Exception as exc:
            metrics["per_class"][cname] = {
                "class_id": cid,
                "precision": None,
                "recall": None,
                "ap50": None,
                "ap50_95": None,
                "images": None,
                "instances": None,
                "status": f"unavailable: {exc}",
            }
            continue
        imgs = int(nt_per_image[cid]) if nt_per_image is not None and cid < len(nt_per_image) else None
        insts = int(nt_per_class[cid]) if nt_per_class is not None and cid < len(nt_per_class) else None
        metrics["per_class"][cname] = {
            "class_id": cid,
            "precision": _safe_float(p),
            "recall": _safe_float(r),
            "ap50": _safe_float(ap50),
            "ap50_95": _safe_float(ap),
            "images": imgs,
            "instances": insts,
            "status": "ok",
        }

    # Ghi nhận rõ các lớp có trong data.yaml/model nhưng không có mẫu trong split đánh giá
    for cid, cname in sorted(names_map.items()):
        if cid not in seen_cids:
            metrics["per_class"][cname] = {
                "class_id": cid,
                "precision": None,
                "recall": None,
                "ap50": None,
                "ap50_95": None,
                "images": 0 if nt_per_image is not None else None,
                "instances": 0 if nt_per_class is not None else None,
                "status": f"unavailable: không có mẫu ground-truth trong split '{split}'",
            }

    return metrics


def build_run_info(
    *,
    data_yaml: str | Path,
    params: Dict[str, Any],
    metrics: Optional[Dict[str, Any]] = None,
    cwd: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Tạo dict metadata thí nghiệm (git commit, dataset_hash, tham số, phiên bản thư viện, chỉ số)."""
    ds_info = read_dataset_manifest_info(data_yaml)
    ultralytics_ver = "not_installed"
    torch_ver = "not_installed"
    try:
        import ultralytics
        ultralytics_ver = getattr(ultralytics, "__version__", "unknown")
    except ImportError:
        pass
    try:
        import torch
        torch_ver = getattr(torch, "__version__", "unknown")
    except ImportError:
        pass

    return {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "git_commit": get_git_commit(cwd),
        "dataset_version": ds_info["dataset_version"],
        "dataset_hash": ds_info["dataset_hash"],
        "params": dict(params),
        "versions": {
            "python": sys.version.split()[0],
            "ultralytics": ultralytics_ver,
            "torch": torch_ver,
        },
        "metrics": dict(metrics or {}),
    }


def write_run_info(info: Dict[str, Any], path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    return p


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="yolov8n.pt")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default=None, help="vd: 0 hoặc cpu")
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--project", default="runs/drowsy")
    ap.add_argument("--name", default="yolov8n_drowsy")
    ap.add_argument("--export-to", default="models/best.pt")
    ap.add_argument("--tracker", choices=["none", "tensorboard", "wandb"], default="none")
    args = ap.parse_args(argv)

    from ultralytics import YOLO

    params = {
        "model": args.model, "epochs": args.epochs, "imgsz": args.imgsz,
        "batch": args.batch, "patience": args.patience, "seed": 0,
    }
    _, wb_run = init_tracker(args.tracker, args.project, args.name, params)

    model = YOLO(args.model)
    model.train(
        data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        device=args.device, patience=args.patience, project=args.project, name=args.name,
        seed=0, cos_lr=True,
        hsv_h=0.015, hsv_s=0.5, hsv_v=0.5, degrees=8, translate=0.08, scale=0.4, fliplr=0.5,
    )
    save_dir = Path(model.trainer.save_dir)
    best = save_dir / "weights" / "best.pt"

    print("\n=== Đánh giá trên tập TEST (chỉ chạy một lần, không dùng để chỉnh tham số) ===")
    val_res = YOLO(str(best)).val(data=args.data, split="test", imgsz=args.imgsz, device=args.device)
    metrics = extract_eval_metrics(val_res, data_yaml=args.data, split="test")
    if metrics.get("per_class"):
        print(f"{'class':14s} {'P':>7s} {'R':>7s} {'AP50':>7s} {'AP50-95':>8s} {'inst':>6s}")
        for cname, st in metrics["per_class"].items():
            fmt = lambda v: f"{v:7.3f}" if isinstance(v, (int, float)) else "    n/a"
            inst = str(st["instances"]) if st.get("instances") is not None else "n/a"
            print(
                f"{cname:14s} {fmt(st.get('precision'))} {fmt(st.get('recall'))} "
                f"{fmt(st.get('ap50'))} {fmt(st.get('ap50_95')):>8s} {inst:>6s}"
            )

    Path(args.export_to).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, args.export_to)
    print(f"Đã chép {best} -> {args.export_to}")

    info = build_run_info(data_yaml=args.data, params=params, metrics=metrics)
    write_run_info(info, save_dir / "run_info.json")
    best_json = Path(args.export_to).with_suffix(".json")
    write_run_info(info, best_json)
    print(f"Đã ghi thông tin thí nghiệm: {best_json}")

    if wb_run is not None:
        wb_run.log(metrics)
        wb_run.finish()


if __name__ == "__main__":
    main()
