"""Kiểm thử CLI scripts/export_model.py và so sánh tương đương hộp.

Chạy:
    python tests/test_export_cli.py
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from drowsy.detectors.base import Box
from scripts.export_model import build_arg_parser, compare_box_lists


def test_export_cli_parser_and_box_equivalence() -> None:
    args = build_arg_parser().parse_args(["--weights", "models/best.pt", "--format", "onnx", "--imgsz", "320"])
    assert args.format == "onnx" and args.imgsz == 320

    b1 = [Box("face", 10, 10, 100, 100, 0.90), Box("eye_closed", 20, 30, 45, 45, 0.80)]
    b2 = [Box("face", 11, 10, 100, 99, 0.88), Box("eye_closed", 20, 31, 45, 45, 0.79)]
    ok, _ = compare_box_lists(b1, b2, iou_tol=0.80, conf_tol=0.05)
    assert ok is True

    ok_bad, _ = compare_box_lists(b1, [b2[0]])
    assert ok_bad is False


def test_missing_ultralytics_friendly_message() -> None:
    try:
        import ultralytics  # noqa: F401
        print("PASS test_ultralytics_present")
        return
    except ImportError:
        pass
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "export_model.py"), "--weights", "nonexistent.pt"],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode != 0
    assert "ultralytics" in (proc.stderr + proc.stdout).lower()
    print("SKIP: chưa cài ultralytics để chạy kiểm thử xuất model thật")


if __name__ == "__main__":
    test_export_cli_parser_and_box_equivalence()
    print("PASS test_export_cli_parser_and_box_equivalence")
    test_missing_ultralytics_friendly_message()
