"""Công cụ duyệt và sửa nhanh nhãn YOLO trong datasets/raw bằng OpenCV.

Phím tắt:
    n / p   : Ảnh kế tiếp / trước đó
    Click   : Chọn box bằng chuột
    1 .. 5  : Đổi lớp của box đang chọn (1=face, 2=eye_open, 3=eye_closed, 4=mouth_closed, 5=yawn)
    s       : Lưu nhãn hiện tại
    d       : Xóa ảnh + nhãn (nhấn d lần 2 để xác nhận)
    q       : Thoát
"""
from __future__ import annotations

import argparse
import dataclasses as dc
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from drowsy.constants import CLASS_NAMES, EXTENDED_CLASS_NAMES

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
BOX_PALETTE = [
    (255, 200, 0),   # face
    (0, 200, 0),     # eye_open
    (0, 0, 255),     # eye_closed
    (200, 200, 0),   # mouth_closed
    (0, 140, 255),   # yawn
    (200, 100, 255), # glasses
    (120, 60, 200),  # sunglasses
]


@dc.dataclass
class YoloBox:
    """Một bounding box chuẩn hóa YOLO."""

    cls_id: int
    cx: float
    cy: float
    w: float
    h: float


def read_yolo_labels(path: str | Path) -> List[YoloBox]:
    """Đọc file nhãn YOLO (.txt) thành danh sách YoloBox."""
    p = Path(path)
    if not p.exists():
        return []
    boxes: List[YoloBox] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        boxes.append(
            YoloBox(
                cls_id=int(parts[0]),
                cx=float(parts[1]),
                cy=float(parts[2]),
                w=float(parts[3]),
                h=float(parts[4]),
            )
        )
    return boxes


def write_yolo_labels(path: str | Path, boxes: Sequence[YoloBox]) -> None:
    """Ghi danh sách YoloBox ra file nhãn YOLO (.txt)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{b.cls_id} {b.cx:.6f} {b.cy:.6f} {b.w:.6f} {b.h:.6f}" for b in boxes]
    p.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def change_box_class(boxes: Sequence[YoloBox], index: int, new_cls_id: int) -> List[YoloBox]:
    """Trả về danh sách box mới với box tại `index` đã đổi sang lớp `new_cls_id` (hỗ trợ cả bộ lớp mở rộng)."""
    if not (0 <= new_cls_id < len(EXTENDED_CLASS_NAMES)):
        raise ValueError(f"class id không hợp lệ: {new_cls_id}")
    if not (0 <= index < len(boxes)):
        raise IndexError(f"Chỉ số box ngoài phạm vi: {index}")
    out = [dc.replace(b) for b in boxes]
    out[index].cls_id = new_cls_id
    return out


def delete_sample(img_path: str | Path, lbl_path: str | Path) -> bool:
    """Xóa cặp file ảnh và nhãn; trả về True nếu có ít nhất 1 file bị xóa."""
    removed = False
    for p in (Path(img_path), Path(lbl_path)):
        if p.exists():
            p.unlink()
            removed = True
    return removed


def yolo_to_pixel_rect(box: YoloBox, img_w: int, img_h: int) -> Tuple[int, int, int, int]:
    """Chuyển YoloBox chuẩn hóa sang tọa độ pixel (x1, y1, x2, y2)."""
    bw = box.w * img_w
    bh = box.h * img_h
    x1 = int(round(box.cx * img_w - bw / 2.0))
    y1 = int(round(box.cy * img_h - bh / 2.0))
    x2 = int(round(box.cx * img_w + bw / 2.0))
    y2 = int(round(box.cy * img_h + bh / 2.0))
    return max(0, x1), max(0, y1), min(img_w, x2), min(img_h, y2)


def hit_test_box(boxes: Sequence[YoloBox], px: int, py: int, img_w: int, img_h: int) -> Optional[int]:
    """Tìm chỉ số box nhỏ nhất chứa điểm click chuột (px, py)."""
    best_idx: Optional[int] = None
    best_area = float("inf")
    for idx, b in enumerate(boxes):
        x1, y1, x2, y2 = yolo_to_pixel_rect(b, img_w, img_h)
        if x1 <= px <= x2 and y1 <= py <= y2:
            area = (x2 - x1) * (y2 - y1)
            if area < best_area:
                best_area = area
                best_idx = idx
    return best_idx


def collect_pairs(images_dir: Path, labels_dir: Path) -> List[Tuple[Path, Path]]:
    """Liệt kê tất cả cặp (ảnh, đường dẫn nhãn tương ứng) trong thư mục."""
    pairs: List[Tuple[Path, Path]] = []
    if not images_dir.exists():
        return pairs
    for im in sorted(p for p in images_dir.rglob("*") if p.suffix.lower() in IMG_EXT):
        lb = labels_dir / im.relative_to(images_dir).with_suffix(".txt")
        pairs.append((im, lb))
    return pairs


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Duyệt và sửa nhãn YOLO trong datasets/raw")
    ap.add_argument("--images", default="datasets/raw/images")
    ap.add_argument("--labels", default="datasets/raw/labels")
    args = ap.parse_args(argv)

    pairs = collect_pairs(Path(args.images), Path(args.labels))
    if not pairs:
        print(f"Không tìm thấy ảnh nào trong {args.images}.")
        return 0

    idx = 0
    selected: Optional[int] = None
    confirm_delete = False
    dirty = False
    boxes: List[YoloBox] = read_yolo_labels(pairs[idx][1])
    img_shape = [480, 640]

    def on_mouse(event, x, y, _flags, _param) -> None:
        nonlocal selected
        if event == cv2.EVENT_LBUTTONDOWN:
            selected = hit_test_box(boxes, x, y, img_shape[1], img_shape[0])

    win = "Review Labels"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)

    try:
        while pairs:
            idx = max(0, min(idx, len(pairs) - 1))
            img_p, lbl_p = pairs[idx]
            frame = cv2.imread(str(img_p))
            if frame is None:
                pairs.pop(idx)
                continue
            img_shape[0], img_shape[1] = frame.shape[:2]
            vis = frame.copy()

            for bi, b in enumerate(boxes):
                x1, y1, x2, y2 = yolo_to_pixel_rect(b, img_shape[1], img_shape[0])
                col = (255, 255, 255) if bi == selected else BOX_PALETTE[b.cls_id % len(BOX_PALETTE)]
                thick = 3 if bi == selected else 2
                cv2.rectangle(vis, (x1, y1), (x2, y2), col, thick)
                name = CLASS_NAMES[b.cls_id] if 0 <= b.cls_id < len(CLASS_NAMES) else str(b.cls_id)
                cv2.putText(vis, f"{b.cls_id}:{name}", (x1, max(14, y1 - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)

            hdr = f"[{idx + 1}/{len(pairs)}] {img_p.name} | sel:{selected}"
            if confirm_delete:
                hdr += "  [NHAN 'd' LAN NUA DE XOA]"
            cv2.putText(vis, hdr, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(vis, "n/p next/prev | click select | 1-5 class | s save | d delete | q quit",
                        (10, img_shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow(win, vis)

            k = cv2.waitKey(30) & 0xFF
            if k == 255:
                continue
            if k == ord("q"):
                if dirty:
                    write_yolo_labels(lbl_p, boxes)
                    print(f"Đã tự động lưu nhãn: {lbl_p}")
                break
            elif k == ord("n"):
                if dirty:
                    write_yolo_labels(lbl_p, boxes)
                    print(f"Đã tự động lưu nhãn: {lbl_p}")
                idx = (idx + 1) % len(pairs)
                boxes = read_yolo_labels(pairs[idx][1])
                selected, confirm_delete, dirty = None, False, False
            elif k == ord("p"):
                if dirty:
                    write_yolo_labels(lbl_p, boxes)
                    print(f"Đã tự động lưu nhãn: {lbl_p}")
                idx = (idx - 1) % len(pairs)
                boxes = read_yolo_labels(pairs[idx][1])
                selected, confirm_delete, dirty = None, False, False
            elif ord("1") <= k <= ord("5"):
                confirm_delete = False
                if selected is not None and 0 <= selected < len(boxes):
                    boxes = change_box_class(boxes, selected, k - ord("1"))
                    dirty = True
            elif k == ord("s"):
                write_yolo_labels(lbl_p, boxes)
                print(f"Đã lưu nhãn: {lbl_p}")
                confirm_delete = False
                dirty = False
            elif k == ord("d"):
                if not confirm_delete:
                    confirm_delete = True
                else:
                    delete_sample(img_p, lbl_p)
                    print(f"Đã xóa: {img_p}")
                    pairs.pop(idx)
                    confirm_delete = False
                    selected = None
                    if pairs:
                        idx = min(idx, len(pairs) - 1)
                        boxes = read_yolo_labels(pairs[idx][1])
            else:
                confirm_delete = False
    finally:
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
