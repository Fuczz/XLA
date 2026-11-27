"""Chia dataset YOLO thành train/val/test (mặc định 80/10/10) và sinh data.yaml.

Ví dụ:
  python scripts/split_dataset.py --images datasets/raw/images --labels datasets/raw/labels \
      --out datasets/drowsy --group-regex "^(subject\\d+)"

--group-regex: các ảnh cùng nhóm (cùng người / cùng video) luôn nằm trong CÙNG một tập.
Khung hình liên tiếp của một video gần như giống hệt nhau; chia ngẫu nhiên từng ảnh sẽ làm
rò rỉ dữ liệu từ train sang val/test và cho điểm số đẹp giả tạo.
"""
from __future__ import annotations

import argparse
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from drowsy.constants import CLASS_NAMES, EXTENDED_CLASS_NAMES  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ["train", "val", "test"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", default="datasets/drowsy")
    ap.add_argument("--ratios", type=float, nargs=3, default=[0.8, 0.1, 0.1])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--group-regex", help="regex, group(1) = khoá nhóm; mặc định mỗi ảnh là một nhóm")
    ap.add_argument("--include-unlabeled", action="store_true", help="giữ ảnh không có file nhãn (ảnh nền)")
    ap.add_argument("--move", action="store_true", help="di chuyển thay vì sao chép")
    ap.add_argument("--overwrite", action="store_true",
                    help="cho phép xóa và ghi đè thư mục --out nếu đã tồn tại (mặc định từ chối để bảo toàn dữ liệu)")
    ap.add_argument("--classes", choices=["standard", "extended"], default="standard",
                    help="standard = 5 lớp gốc, extended = 7 lớp (thêm glasses, sunglasses)")
    args = ap.parse_args()

    class_names = EXTENDED_CLASS_NAMES if args.classes == "extended" else CLASS_NAMES

    if abs(sum(args.ratios) - 1.0) > 1e-6:
        sys.exit("Tổng tỉ lệ phải bằng 1.0")

    img_root, lbl_root, out = Path(args.images), Path(args.labels), Path(args.out)
    from scripts.dataset_manifest import validate_yolo_label_file, write_dataset_manifest

    pairs = []
    img_keys = set()
    unlabeled_imgs = []
    for im in sorted(p for p in img_root.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXT):
        rel_key = im.relative_to(img_root).with_suffix("").as_posix()
        img_keys.add(rel_key)
        lb = lbl_root / im.relative_to(img_root).with_suffix(".txt")
        if lb.exists():
            pairs.append((im, lb))
        else:
            unlabeled_imgs.append(im)
            if args.include_unlabeled:
                pairs.append((im, None))

    orphan_lbls = [
        p for p in sorted(lbl_root.rglob("*.txt"))
        if p.is_file() and p.relative_to(lbl_root).with_suffix("").as_posix() not in img_keys
    ] if lbl_root.exists() else []
    if unlabeled_imgs:
        action_note = "đã đưa vào như ảnh nền" if args.include_unlabeled else "đã bỏ qua (dùng --include-unlabeled để giữ)"
        print(f"[thông tin] {len(unlabeled_imgs)} ảnh không có tệp nhãn ({action_note}).")
    if orphan_lbls:
        print(f"[cảnh báo] {len(orphan_lbls)} tệp nhãn không có ảnh tương ứng trong {img_root}:")
        for p in orphan_lbls[:10]:
            print(f"  - {p}")
    if not pairs:
        sys.exit("Không tìm thấy cặp ảnh/nhãn nào.")

    label_errors = []
    label_counts = {}
    for _, lb in pairs:
        if lb is not None:
            errs, cnt = validate_yolo_label_file(lb, len(class_names))
            label_errors.extend(errs)
            label_counts[lb] = cnt
    if label_errors:
        preview = "\n".join(f"  - {e}" for e in label_errors[:20])
        more = f"\n  ... và {len(label_errors) - 20} lỗi khác." if len(label_errors) > 20 else ""
        sys.exit(f"Phát hiện {len(label_errors)} lỗi định dạng/nhãn YOLO, hủy chia dataset:\n{preview}{more}")

    rx = re.compile(args.group_regex) if args.group_regex else None
    groups = defaultdict(list)
    unmatched_group = []
    for im, lb in pairs:
        rel_posix = im.relative_to(img_root).with_suffix("").as_posix()
        m = (rx.search(im.stem) or rx.search(rel_posix)) if rx else None
        if rx and not m:
            unmatched_group.append(rel_posix)
        groups[m.group(1) if m else rel_posix].append((im, lb))

    if unmatched_group:
        print(
            f"[cảnh báo] {len(unmatched_group)} ảnh không khớp --group-regex {args.group_regex!r} "
            f"(rơi về chia theo từng ảnh, nguy cơ rò rỉ dữ liệu): vd {unmatched_group[:3]}"
        )

    keys = sorted(groups)
    random.Random(args.seed).shuffle(keys)
    keys.sort(key=lambda k: -len(groups[k]))  # nhóm lớn xếp trước để cân bằng tốt hơn

    total = len(pairs)
    targets = [r * total for r in args.ratios]
    counts = [0, 0, 0]
    assign = {s: [] for s in SPLITS}
    assign_groups = {s: [] for s in SPLITS}
    for k in keys:
        i = max(range(3), key=lambda j: (targets[j] - counts[j]) / max(targets[j], 1e-9))
        assign[SPLITS[i]].extend(groups[k])
        assign_groups[SPLITS[i]].append(k)
        counts[i] += len(groups[k])

    # Kiểm tra chắc chắn không có group key nào xuất hiện ở hơn 1 split
    seen_groups = {}
    for s in SPLITS:
        for k in assign_groups[s]:
            if k in seen_groups:
                sys.exit(f"Lỗi rò rỉ nhóm: khóa {k!r} xuất hiện ở cả '{seen_groups[k]}' và '{s}'.")
            seen_groups[k] = s

    if out.exists():
        if not args.overwrite:
            sys.exit(
                f"Thư mục đích '{out}' đã tồn tại. Hủy để tránh ghi đè dữ liệu hiện hữu; "
                f"hãy chọn --out mới hoặc thêm cờ --overwrite nếu thực sự muốn ghi đè."
            )
        shutil.rmtree(out)
    op = shutil.move if args.move else shutil.copy2
    for s in SPLITS:
        (out / "images" / s).mkdir(parents=True)
        (out / "labels" / s).mkdir(parents=True)
        cls_count = Counter()
        for im, lb in assign[s]:
            name = "__".join(im.relative_to(img_root).with_suffix("").parts)
            op(str(im), str(out / "images" / s / (name + im.suffix.lower())))
            if lb is not None:
                cls_count.update(label_counts[lb])
                op(str(lb), str(out / "labels" / s / (name + ".txt")))
        dist = ", ".join(f"{class_names[c] if c < len(class_names) else c}={n}" for c, n in sorted(cls_count.items()))
        print(f"{s:5s}: {len(assign[s]):6d} ảnh ({len(assign[s]) / total:.1%}, {len(assign_groups[s])} nhóm) | {dist}")
        if not assign[s]:
            print(f"[cảnh báo] tập {s} rỗng, hãy kiểm tra số lượng nhóm/ảnh.")
        elif args.group_regex and s in ("val", "test") and len(assign_groups[s]) < 2:
            print(f"[cảnh báo] tập {s} chỉ có {len(assign_groups[s])} nhóm ({assign_groups[s]}), chưa đủ độc lập để đánh giá tin cậy.")

    data = {"path": str(out.resolve()), "train": "images/train", "val": "images/val",
            "test": "images/test", "names": {i: n for i, n in enumerate(class_names)}}
    with open(out / "data.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)
    print(f"Đã ghi {out / 'data.yaml'}")

    manifest_p = write_dataset_manifest(out, seed=args.seed, ratios=args.ratios)
    print(f"Đã ghi {manifest_p}")


if __name__ == "__main__":
    main()
