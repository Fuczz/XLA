"""Tạo MANIFEST.json đánh số phiên bản và băm nội dung cho dataset YOLO (datasets/drowsy).

Ví dụ:
    python scripts/dataset_manifest.py --dir datasets/drowsy --version 1 --seed 42 --ratios 0.8 0.1 0.1
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from drowsy.constants import CLASS_NAMES, EXTENDED_CLASS_NAMES  # noqa: E402

SPLITS = ("train", "val", "test")
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def validate_yolo_label_file(path: Path, num_classes: int) -> Tuple[List[str], Counter]:
    """Kiểm tra định dạng nhãn YOLO của một tệp .txt; trả về (danh_sách_lỗi, đếm_theo_class_id)."""
    errors: List[str] = []
    counts: Counter = Counter()
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except Exception as exc:
        return [f"{path}: không đọc được tệp ({exc})"], counts

    for line_no, raw in enumerate(lines, start=1):
        stripped = raw.strip()
        if not stripped:
            continue
        parts = stripped.split()
        if len(parts) != 5:
            errors.append(f"{path}:{line_no}: cần đúng 5 trường 'class cx cy w h', nhận {len(parts)} ({stripped!r})")
            continue
        try:
            cid = int(parts[0])
            if str(cid) != parts[0]:
                raise ValueError("class_id không phải số nguyên chuẩn")
        except ValueError:
            errors.append(f"{path}:{line_no}: class_id không hợp lệ ({parts[0]!r})")
            continue
        if cid < 0 or cid >= num_classes:
            errors.append(f"{path}:{line_no}: class_id={cid} nằm ngoài khoảng hợp lệ [0, {num_classes - 1}]")
            continue
        try:
            cx, cy, w, h = (float(v) for v in parts[1:])
        except ValueError:
            errors.append(f"{path}:{line_no}: tọa độ không phải số thực ({stripped!r})")
            continue
        if not all(math.isfinite(v) for v in (cx, cy, w, h)):
            errors.append(f"{path}:{line_no}: tọa độ chứa NaN/Inf ({stripped!r})")
            continue
        if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
            errors.append(
                f"{path}:{line_no}: tọa độ ngoài khoảng chuẩn cx,cy∈[0,1], w,h∈(0,1]: ({cx}, {cy}, {w}, {h})"
            )
            continue
        counts[cid] += 1
    return errors, counts


def validate_dataset(
    dataset_dir: str | Path,
    class_names: Sequence[str] | None = None,
) -> Dict[str, Any]:
    """Kiểm toán toàn bộ dataset YOLO (data.yaml, đối chiếu ảnh-nhãn hai chiều, định dạng & class ID)."""
    root = Path(dataset_dir)
    expected_names = list(class_names) if class_names is not None else list(CLASS_NAMES)
    errors: List[str] = []
    unlabeled_images: Dict[str, List[str]] = {}
    orphan_labels: Dict[str, List[str]] = {}
    empty_labels: Dict[str, List[str]] = {}
    split_stats: Dict[str, Dict[str, Any]] = {}

    data_yaml_path = root / "data.yaml"
    data_yaml_ok = True
    if data_yaml_path.exists():
        try:
            dy = yaml.safe_load(data_yaml_path.read_text(encoding="utf-8")) or {}
            names_raw = dy.get("names")
            if isinstance(names_raw, dict):
                names_map = {int(k): str(v) for k, v in names_raw.items()}
            elif isinstance(names_raw, list):
                names_map = {i: str(v) for i, v in enumerate(names_raw)}
            else:
                names_map = {}
            if class_names is None and len(names_map) == len(EXTENDED_CLASS_NAMES):
                expected_names = list(EXTENDED_CLASS_NAMES)
            expected_map = {i: n for i, n in enumerate(expected_names)}
            if names_map != expected_map:
                data_yaml_ok = False
                errors.append(
                    f"{data_yaml_path}: mapping 'names' không khớp {expected_map} (hiện có: {names_map})"
                )
        except Exception as exc:
            data_yaml_ok = False
            errors.append(f"{data_yaml_path}: lỗi đọc YAML ({exc})")

    num_classes = len(expected_names)
    for sp in SPLITS:
        img_dir = root / "images" / sp
        lbl_dir = root / "labels" / sp
        imgs = (
            {p.relative_to(img_dir).with_suffix("").as_posix(): p
             for p in sorted(img_dir.rglob("*")) if p.is_file() and p.suffix.lower() in IMG_EXTS}
            if img_dir.exists() else {}
        )
        lbls = (
            {p.relative_to(lbl_dir).with_suffix("").as_posix(): p
             for p in sorted(lbl_dir.rglob("*.txt")) if p.is_file()}
            if lbl_dir.exists() else {}
        )

        missing = [str(imgs[k]) for k in sorted(set(imgs) - set(lbls))]
        orphans = [str(lbls[k]) for k in sorted(set(lbls) - set(imgs))]
        unlabeled_images[sp] = missing
        orphan_labels[sp] = orphans
        for o in orphans:
            errors.append(f"{o}: tệp nhãn không có ảnh tương ứng trong {img_dir}")

        empty_sp: List[str] = []
        box_counts: Counter = Counter()
        img_counts: Counter = Counter()
        for k in sorted(lbls):
            lp = lbls[k]
            file_errs, file_cnt = validate_yolo_label_file(lp, num_classes)
            errors.extend(file_errs)
            if not file_errs and not file_cnt:
                empty_sp.append(str(lp))
            box_counts.update(file_cnt)
            for cid in file_cnt:
                img_counts[cid] += 1

        empty_labels[sp] = empty_sp
        split_stats[sp] = {
            "images": len(imgs),
            "labels": len(lbls),
            "unlabeled_images": len(missing),
            "orphan_labels": len(orphans),
            "empty_labels": len(empty_sp),
            "boxes_by_class": {expected_names[c]: box_counts[c] for c in range(num_classes)},
            "images_by_class": {expected_names[c]: img_counts[c] for c in range(num_classes)},
        }

    return {
        "ok": len(errors) == 0,
        "dataset_dir": str(root),
        "class_names": expected_names,
        "data_yaml_ok": data_yaml_ok,
        "splits": split_stats,
        "unlabeled_images": unlabeled_images,
        "orphan_labels": orphan_labels,
        "empty_labels": empty_labels,
        "errors": errors,
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_dataset_manifest(
    dataset_dir: str | Path,
    seed: int = 42,
    ratios: Sequence[float] = (0.8, 0.1, 0.1),
    version_num: int = 1,
    date_str: str | None = None,
) -> Dict[str, Any]:
    """Tính toán manifest xác định gồm danh sách tệp, băm nhãn, thống kê lớp và dataset_hash."""
    root = Path(dataset_dir)
    date_tag = date_str or datetime.now().strftime("%Y%m%d")
    version = f"drowsy_v{int(version_num)}_{date_tag}"

    files_info: List[Dict[str, Any]] = []
    class_stats: Dict[str, Dict[str, int]] = {}
    hasher = hashlib.sha256()

    for sp in SPLITS:
        cls_counter: Counter = Counter()
        img_dir = root / "images" / sp
        lbl_dir = root / "labels" / sp

        if img_dir.exists():
            for p in sorted(x for x in img_dir.rglob("*") if x.is_file()):
                rel = p.relative_to(root).as_posix()
                size = p.stat().st_size
                files_info.append({"path": rel, "size": size, "kind": "image"})
                hasher.update(f"IMG:{rel}:{size}\n".encode("utf-8"))

        if lbl_dir.exists():
            for p in sorted(x for x in lbl_dir.rglob("*.txt") if x.is_file()):
                rel = p.relative_to(root).as_posix()
                size = p.stat().st_size
                sha = _sha256_file(p)
                files_info.append({"path": rel, "size": size, "sha256": sha, "kind": "label"})
                hasher.update(f"LBL:{rel}:{sha}\n".encode("utf-8"))
                for line in p.read_text(encoding="utf-8").splitlines():
                    parts = line.strip().split()
                    if parts:
                        cls_counter[str(int(parts[0]))] += 1

        class_stats[sp] = dict(sorted(cls_counter.items()))

    dataset_hash = hasher.hexdigest()[:16]
    return {
        "version": version,
        "dataset_hash": dataset_hash,
        "seed": int(seed),
        "ratios": [float(r) for r in ratios],
        "num_files": len(files_info),
        "class_stats": class_stats,
        "files": files_info,
    }


def write_dataset_manifest(
    dataset_dir: str | Path,
    seed: int = 42,
    ratios: Sequence[float] = (0.8, 0.1, 0.1),
    version_num: int = 1,
    date_str: str | None = None,
) -> Path:
    """Tính và ghi `MANIFEST.json` vào thư mục dataset."""
    root = Path(dataset_dir)
    manifest = build_dataset_manifest(root, seed=seed, ratios=ratios, version_num=version_num, date_str=date_str)
    out_path = root / "MANIFEST.json"
    out_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_path


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Tính và ghi MANIFEST.json hoặc kiểm toán dataset YOLO")
    ap.add_argument("--dir", default="datasets/drowsy")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ratios", type=float, nargs=3, default=[0.8, 0.1, 0.1])
    ap.add_argument("--version", type=int, default=1)
    ap.add_argument("--validate", action="store_true",
                    help="chỉ kiểm toán tính nhất quán nhãn/ảnh/data.yaml, không ghi đè MANIFEST.json")
    args = ap.parse_args(argv)

    if args.validate:
        report = validate_dataset(args.dir)
        print(f"=== Kiểm toán dataset: {report['dataset_dir']} ===")
        print(f"Lớp ({len(report['class_names'])}): {report['class_names']} | data.yaml hợp lệ: {report['data_yaml_ok']}")
        for sp, st in report["splits"].items():
            boxes_s = ", ".join(f"{k}={v}" for k, v in st["boxes_by_class"].items())
            print(
                f"  {sp:5s}: ảnh={st['images']}, nhãn={st['labels']}, "
                f"ảnh_không_nhãn={st['unlabeled_images']}, nhãn_mồ_côi={st['orphan_labels']}, "
                f"nhãn_rỗng={st['empty_labels']} | box: {boxes_s}"
            )
        if report["errors"]:
            print(f"Phát hiện {len(report['errors'])} lỗi:")
            for err in report["errors"]:
                print(f"  - {err}")
            return 1
        print("OK: Không phát hiện lỗi định dạng nhãn, class ID, tọa độ hoặc nhãn mồ côi.")
        return 0

    out_p = write_dataset_manifest(args.dir, seed=args.seed, ratios=args.ratios, version_num=args.version)
    data = json.loads(out_p.read_text(encoding="utf-8"))
    print(f"Đã ghi {out_p} | version={data['version']} | hash={data['dataset_hash']} | files={data['num_files']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
