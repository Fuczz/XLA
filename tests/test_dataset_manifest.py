"""Kiểm thử đánh số phiên bản và băm nội dung dataset (scripts/dataset_manifest.py).

Chạy:
    python tests/test_dataset_manifest.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.dataset_manifest import build_dataset_manifest, write_dataset_manifest


def test_manifest_deterministic_and_sensitive_to_changes() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for sp in ("train", "val", "test"):
            (root / "images" / sp).mkdir(parents=True)
            (root / "labels" / sp).mkdir(parents=True)
        (root / "images" / "train" / "a.jpg").write_bytes(b"img_a")
        lbl_a = root / "labels" / "train" / "a.txt"
        lbl_a.write_text("0 0.5 0.5 0.4 0.4\n", encoding="utf-8")

        m1 = build_dataset_manifest(root, seed=42, ratios=(0.8, 0.1, 0.1), version_num=1, date_str="20261125")
        m2 = build_dataset_manifest(root, seed=42, ratios=(0.8, 0.1, 0.1), version_num=1, date_str="20261125")
        assert m1["version"] == "drowsy_v1_20261125"
        assert m1["dataset_hash"] == m2["dataset_hash"]

        # Đổi nội dung một nhãn -> dataset_hash phải đổi
        lbl_a.write_text("2 0.5 0.5 0.4 0.4\n", encoding="utf-8")
        m3 = build_dataset_manifest(root, seed=42, ratios=(0.8, 0.1, 0.1), version_num=1, date_str="20261125")
        assert m3["dataset_hash"] != m1["dataset_hash"]

        # Thêm tệp mới -> dataset_hash phải đổi
        (root / "images" / "val" / "b.jpg").write_bytes(b"img_b")
        m4 = build_dataset_manifest(root, seed=42, ratios=(0.8, 0.1, 0.1), version_num=1, date_str="20261125")
        assert m4["dataset_hash"] != m3["dataset_hash"]

        out = write_dataset_manifest(root, version_num=2, date_str="20261125")
        assert out.exists()


if __name__ == "__main__":
    test_manifest_deterministic_and_sensitive_to_changes()
    print("PASS test_manifest_deterministic_and_sensitive_to_changes")
    print("1 test OK")
