"""Kiểm thử ghi run_info.json và khởi tạo tracker tùy chọn trong scripts/train.py.

Chạy:
    python tests/test_run_info.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.dataset_manifest import write_dataset_manifest
from scripts.train import (
    build_run_info,
    extract_eval_metrics,
    get_git_commit,
    init_tracker,
    write_run_info,
)


def test_extract_eval_metrics_per_class_and_missing_class() -> None:
    class _DummyBox:
        map50 = 0.88
        map = 0.65
        mp = 0.85
        mr = 0.80

        def class_result(self, i: int):
            rows = [
                (0.95, 0.98, 0.99, 0.80),  # face (cid=0)
                (0.75, 0.62, 0.77, 0.50),  # eye_closed (cid=2)
            ]
            return rows[i]

    class _DummyRes:
        box = _DummyBox()
        ap_class_index = [0, 2]
        names = {0: "face", 1: "eye_open", 2: "eye_closed"}
        nt_per_image = [10, 0, 5]
        nt_per_class = [10, 0, 8]

    m = extract_eval_metrics(_DummyRes(), split="test")
    assert m["test_map50"] == 0.88 and m["test_map50_95"] == 0.65
    assert m["test_precision"] == 0.85 and m["test_recall"] == 0.80
    assert m["per_class"]["face"]["ap50"] == 0.99 and m["per_class"]["face"]["instances"] == 10
    assert m["per_class"]["eye_closed"]["recall"] == 0.62 and m["per_class"]["eye_closed"]["instances"] == 8
    # Lớp không có mẫu trong split -> trả None + status rõ ràng
    assert m["per_class"]["eye_open"]["ap50"] is None
    assert "không có mẫu" in m["per_class"]["eye_open"]["status"]

    # API thiếu class_result -> không crash, ghi lý do
    class _MinimalRes:
        box = type("_B", (), {"map50": 0.5, "map": 0.3})()

    m2 = extract_eval_metrics(_MinimalRes(), split="test")
    assert m2["test_map50"] == 0.5 and m2["per_class"] == {}
    assert "per_class_unavailable_reason" in m2


def test_run_info_creation_and_missing_git_or_wandb() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        ds = Path(tmp) / "ds"
        (ds / "images" / "train").mkdir(parents=True)
        (ds / "labels" / "train").mkdir(parents=True)
        (ds / "labels" / "train" / "s1.txt").write_text("0 0.5 0.5 0.5 0.5\n", encoding="utf-8")
        write_dataset_manifest(ds, version_num=1, date_str="20261125")
        data_yaml = ds / "data.yaml"
        data_yaml.write_text("path: .\n", encoding="utf-8")

        # Thư mục tạm không phải git repo -> get_git_commit trả "unknown", không crash
        assert get_git_commit(tmp) == "unknown"

        info = build_run_info(
            data_yaml=data_yaml,
            params={"epochs": 50, "imgsz": 640},
            metrics={"test_map50": 0.91},
            cwd=tmp,
        )
        assert info["git_commit"] == "unknown"
        assert info["dataset_version"] == "drowsy_v1_20261125"
        assert info["dataset_hash"] != "unknown"

        out_p = write_run_info(info, Path(tmp) / "best.json")
        loaded = json.loads(out_p.read_text(encoding="utf-8"))
        assert loaded["metrics"]["test_map50"] == 0.91

        # Tracker "none" luôn thành công; tracker "wandb" khi chưa cài chỉ cảnh báo và rơi về "none"
        mode_none, run_none = init_tracker("none", "proj", "exp", {})
        assert mode_none == "none" and run_none is None
        mode_wb, _ = init_tracker("wandb", "proj", "exp", {})
        assert mode_wb in ("none", "wandb")


if __name__ == "__main__":
    test_run_info_creation_and_missing_git_or_wandb()
    print("PASS test_run_info_creation_and_missing_git_or_wandb")
    test_extract_eval_metrics_per_class_and_missing_class()
    print("PASS test_extract_eval_metrics_per_class_and_missing_class")
    print("2 test OK")
