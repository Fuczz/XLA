"""Kiểm thử split_dataset.py với bộ lớp mở rộng 7 lớp (thêm glasses, sunglasses).

Chạy:
    python tests/test_split_extended.py
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from drowsy.constants import CLASS_NAMES, EXTENDED_CLASS_NAMES


def test_split_extended_generates_7_class_yaml() -> None:
    assert len(CLASS_NAMES) == 5
    assert len(EXTENDED_CLASS_NAMES) == 7
    assert EXTENDED_CLASS_NAMES[5:] == ["glasses", "sunglasses"]

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        img_root = tmp_dir / "images"
        lbl_root = tmp_dir / "labels"
        out_dir = tmp_dir / "out"
        img_root.mkdir()
        lbl_root.mkdir()

        dummy = np.zeros((32, 32, 3), dtype=np.uint8)
        for i in range(10):
            stem = f"s{i:02d}_frame000001"
            cv2.imwrite(str(img_root / f"{stem}.jpg"), dummy)
            cid = 5 if i % 2 == 0 else 6  # glasses / sunglasses
            (lbl_root / f"{stem}.txt").write_text(
                f"0 0.5 0.5 0.6 0.6\n{cid} 0.5 0.4 0.3 0.15\n", encoding="utf-8"
            )

        proc = subprocess.run(
            [
                sys.executable, str(ROOT / "scripts" / "split_dataset.py"),
                "--images", str(img_root), "--labels", str(lbl_root),
                "--out", str(out_dir), "--classes", "extended",
                "--group-regex", r"^(.+?)_frame",
            ],
            capture_output=True, text=True, check=False,
        )
        assert proc.returncode == 0, proc.stderr + proc.stdout
        data = yaml.safe_load((out_dir / "data.yaml").read_text(encoding="utf-8"))
        assert len(data["names"]) == 7
        assert data["names"][5] == "glasses" and data["names"][6] == "sunglasses"


if __name__ == "__main__":
    test_split_extended_generates_7_class_yaml()
    print("PASS test_split_extended_generates_7_class_yaml")
    print("1 test OK")
