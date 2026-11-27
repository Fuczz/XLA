"""Kiểm thử công cụ thu thập dữ liệu, pseudo-label, active learning và duyệt nhãn.

Chạy:
    python tests/test_collect_data.py
"""
from __future__ import annotations

import math
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from drowsy.constants import CLASS_NAMES
from drowsy.detectors.base import Box, Observation
from drowsy.detectors.mediapipe_backend import LEFT_EYE, MOUTH, RIGHT_EYE
from scripts.collect_data import (
    SessionEventTracker,
    blur_background,
    boxes_to_yolo_lines,
    check_uncertain,
    format_frame_stem,
    is_duplicate_frame,
    landmarks_to_yolo_lines,
)
from scripts.review_labels import (
    YoloBox,
    change_box_class,
    delete_sample,
    hit_test_box,
    read_yolo_labels,
    write_yolo_labels,
)


def _fake_landmarks() -> np.ndarray:
    """Tạo mảng 468 landmark giả lập nằm hợp lệ trong khung 640x480."""
    pts = np.full((468, 2), [320.0, 240.0], dtype=np.float32)
    # Khung mặt rộng từ (200, 100) đến (440, 380)
    pts[0] = [200.0, 100.0]
    pts[10] = [440.0, 380.0]
    # Mắt trái
    le_coords = [(340, 190), (355, 182), (375, 182), (390, 190), (375, 198), (355, 198)]
    for idx, xy in zip(LEFT_EYE, le_coords):
        pts[idx] = xy
    # Mắt phải
    re_coords = [(250, 190), (265, 182), (285, 182), (300, 190), (285, 198), (265, 198)]
    for idx, xy in zip(RIGHT_EYE, re_coords):
        pts[idx] = xy
    # Miệng
    pts[MOUTH["top"]] = [320, 285]
    pts[MOUTH["bottom"]] = [320, 330]
    pts[MOUTH["left"]] = [290, 308]
    pts[MOUTH["right"]] = [350, 308]
    return pts


def test_landmarks_to_yolo_labels_valid() -> None:
    pts = _fake_landmarks()
    # Mắt nhắm (EAR < 0.21) + ngáp (MAR > 0.60)
    lines = landmarks_to_yolo_lines(pts, ear=0.14, mar=0.75, ear_thresh=0.21, mar_thresh=0.60, frame_w=640, frame_h=480)
    assert len(lines) == 4, lines
    cls_ids = []
    for line in lines:
        parts = line.split()
        assert len(parts) == 5
        cid = int(parts[0])
        cx, cy, w, h = map(float, parts[1:])
        assert 0 <= cid < len(CLASS_NAMES)
        assert 0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0
        assert 0.0 < w <= 1.0 and 0.0 < h <= 1.0
        cls_ids.append(cid)
    # 0=face, 2=eye_closed (x2), 4=yawn
    assert cls_ids == [0, 2, 2, 4], cls_ids

    # Mắt mở + miệng ngậm
    lines2 = landmarks_to_yolo_lines(pts, ear=0.30, mar=0.20, ear_thresh=0.21, mar_thresh=0.60, frame_w=640, frame_h=480)
    assert [int(l.split()[0]) for l in lines2] == [0, 1, 1, 3]


def test_degenerate_and_clamped_boxes_filtered() -> None:
    boxes = [
        Box("face", -20, -10, 700, 500, 1.0),     # kẹp biên [0,1]
        Box("eye_open", 100, 100, 100, 100, 1.0),  # suy biến w=0, h=0 -> phải bỏ
        Box("unknown_cls", 10, 10, 50, 50, 1.0),   # lớp lạ -> phải bỏ
    ]
    lines = boxes_to_yolo_lines(boxes, 640, 480)
    assert len(lines) == 1, lines
    cid, cx, cy, w, h = [float(x) for x in lines[0].split()]
    assert int(cid) == 0
    assert math.isclose(w, 1.0) and math.isclose(h, 1.0)


def test_duplicate_frame_filter() -> None:
    img1 = np.full((120, 160, 3), 100, dtype=np.uint8)
    img_same = np.full((120, 160, 3), 101, dtype=np.uint8)  # chênh lệch 1 < 4.0 -> trùng
    img_diff = np.full((120, 160, 3), 160, dtype=np.uint8)  # chênh lệch 60 >= 4.0 -> khác
    assert is_duplicate_frame(None, img1, min_diff=4.0) is False
    assert is_duplicate_frame(img1, img_same, min_diff=4.0) is True
    assert is_duplicate_frame(img1, img_diff, min_diff=4.0) is False


def test_uncertain_frame_selection() -> None:
    # (a) Có box nằm trong khoảng [0.30, 0.55]
    r_a = check_uncertain([Box("face", 0, 0, 100, 100, 0.9), Box("eye_closed", 10, 10, 30, 30, 0.42)])
    assert "low_conf" in r_a

    # (b) Cả eye_open và eye_closed cùng conf > 0.30
    r_b = check_uncertain([
        Box("eye_open", 10, 10, 30, 30, 0.75),
        Box("eye_closed", 12, 12, 32, 32, 0.70),
    ])
    assert "eye_conflict" in r_b

    # (c) YOLO và MediaPipe bất đồng trạng thái mắt
    y_obs = Observation(1.0, True, True, False)
    m_obs = Observation(1.0, True, False, False)
    r_c = check_uncertain([Box("face", 0, 0, 100, 100, 0.95)], y_obs, m_obs)
    assert "backend_disagree" in r_c

    # Trường hợp KHÔNG chọn: conf cao, không mâu thuẫn, đồng thuận với MediaPipe
    m_agree = Observation(1.0, True, True, False)
    r_none = check_uncertain(
        [Box("face", 0, 0, 100, 100, 0.95), Box("eye_closed", 10, 10, 30, 30, 0.88)],
        y_obs, m_agree,
    )
    assert r_none == [], r_none


def test_missing_consent_refuses_to_run() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp) / "raw"
        for mode in ("capture", "uncertain", "falsealarm"):
            proc = subprocess.run(
                [sys.executable, str(ROOT / "scripts" / "collect_data.py"),
                 "--mode", mode, "--out", str(out_dir)],
                capture_output=True, text=True, check=False,
            )
            assert proc.returncode != 0, f"Mode {mode} không từ chối khi thiếu --i-consent"
        assert not out_dir.exists()


def test_integration_with_split_dataset() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        img_root = tmp_dir / "raw" / "images"
        lbl_root = tmp_dir / "raw" / "labels"
        out_dir = tmp_dir / "drowsy_split"

        # Sinh 10 session x 3 ảnh = 30 ảnh giả đúng quy ước tên `<session>_frame<000001>.jpg`
        dummy_img = np.zeros((64, 64, 3), dtype=np.uint8)
        for s_idx in range(1, 11):
            sess = f"subject{s_idx:02d}"
            (img_root / sess).mkdir(parents=True, exist_ok=True)
            (lbl_root / sess).mkdir(parents=True, exist_ok=True)
            for f_idx in range(1, 4):
                stem = format_frame_stem(sess, f_idx)
                cv2.imwrite(str(img_root / sess / f"{stem}.jpg"), dummy_img)
                (lbl_root / sess / f"{stem}.txt").write_text("0 0.500000 0.500000 0.400000 0.400000\n", encoding="utf-8")

        proc = subprocess.run(
            [
                sys.executable, str(ROOT / "scripts" / "split_dataset.py"),
                "--images", str(img_root), "--labels", str(lbl_root),
                "--out", str(out_dir), "--ratios", "0.8", "0.1", "0.1",
                "--group-regex", r"^(.+?)_frame",
            ],
            capture_output=True, text=True, check=False,
        )
        assert proc.returncode == 0, proc.stderr + proc.stdout

        data_yaml = out_dir / "data.yaml"
        assert data_yaml.exists()
        data = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
        assert len(data["names"]) == len(CLASS_NAMES)

        splits = {}
        for sp in ("train", "val", "test"):
            imgs = list((out_dir / "images" / sp).glob("*.jpg"))
            lbls = list((out_dir / "labels" / sp).glob("*.txt"))
            assert len(imgs) > 0 and len(imgs) == len(lbls), (sp, len(imgs), len(lbls))
            splits[sp] = {p.name.split("__")[0] for p in imgs}

        # Đảm bảo không có session nào bị chia sang 2 tập khác nhau
        assert splits["train"].isdisjoint(splits["val"])
        assert splits["train"].isdisjoint(splits["test"])
        assert splits["val"].isdisjoint(splits["test"])
        # Tỉ lệ gần 80/10/10 (8/1/1 session)
        assert len(splits["train"]) == 8 and len(splits["val"]) == 1 and len(splits["test"]) == 1


def test_review_labels_roundtrip_edit_and_delete() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        img_p = tmp_dir / "sample.jpg"
        lbl_p = tmp_dir / "sample.txt"
        img_p.write_bytes(b"fake")

        orig = [
            YoloBox(0, 0.5, 0.5, 0.6, 0.6),
            YoloBox(1, 0.4, 0.4, 0.1, 0.08),
        ]
        write_yolo_labels(lbl_p, orig)
        loaded = read_yolo_labels(lbl_p)
        assert len(loaded) == 2 and loaded[1].cls_id == 1

        # Hit test phải chọn box nhỏ hơn nằm bên trong
        assert hit_test_box(loaded, int(0.4 * 640), int(0.4 * 480), 640, 480) == 1

        edited = change_box_class(loaded, 1, 2)  # eye_open -> eye_closed
        write_yolo_labels(lbl_p, edited)
        reloaded = read_yolo_labels(lbl_p)
        assert reloaded[1].cls_id == 2 and reloaded[0].cls_id == 0

        assert delete_sample(img_p, lbl_p) is True
        assert not img_p.exists() and not lbl_p.exists()


def test_session_tracker_and_blur_background() -> None:
    tr = SessionEventTracker()
    tr.set_event("drowsy", 5.0)
    tr.set_event("yawn", 12.0)
    tr.close(16.0)
    assert tr.intervals == [(5.0, 12.0, "drowsy"), (12.0, 16.0, "yawn")]

    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    frame[30:70, 30:70] = 200
    out = blur_background(frame, Box("face", 35, 35, 65, 65))
    assert out.shape == frame.shape
    assert int(out[50, 50, 0]) == 200


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("PASS", fn.__name__)
    print(f"{len(fns)} test OK")
