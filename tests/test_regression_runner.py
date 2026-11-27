"""Kiểm thử runner hồi quy (scripts/run_regression.py).

Chạy:
    python tests/test_regression_runner.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from drowsy.config import Config
from scripts.run_regression import evaluate_regression_suite


def test_current_baseline_passes() -> None:
    manifest = ROOT / "tests" / "regression" / "manifest.yaml"
    baseline = ROOT / "tests" / "regression" / "baseline.json"
    ok, rows, _ = evaluate_regression_suite(manifest, baseline, Config())
    assert ok is True, rows


def test_strict_config_regression_fails() -> None:
    manifest = ROOT / "tests" / "regression" / "manifest.yaml"
    baseline = ROOT / "tests" / "regression" / "baseline.json"
    # Đổi ngưỡng warn_closed_s cực thấp (0.05s) -> chớp mắt bình thường bị báo nhầm -> FAIL
    bad_cfg = Config()
    bad_cfg.temporal.warn_closed_s = 0.05
    ok, rows, _ = evaluate_regression_suite(manifest, baseline, bad_cfg)
    assert ok is False, "Cấu hình quá nhạy phải làm regression FAIL"
    assert any(not r["ok"] for r in rows)


def test_strict_baseline_json_fails() -> None:
    manifest = ROOT / "tests" / "regression" / "manifest.yaml"
    with tempfile.TemporaryDirectory() as tmp:
        strict_b = Path(tmp) / "strict_baseline.json"
        # Baseline đòi F1=1.0 cho kịch bản nhưng cấu hình quá chặt (warn_closed_s=10s) không bắt được -> FAIL
        strict_b.write_text(json.dumps({"long_closure": {"f1": 1.0}}), encoding="utf-8")
        bad_cfg = Config()
        bad_cfg.temporal.warn_closed_s = 10.0
        bad_cfg.temporal.danger_closed_s = 12.0
        ok, _, _ = evaluate_regression_suite(manifest, strict_b, bad_cfg)
        assert ok is False


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("PASS", fn.__name__)
    print(f"{len(fns)} test OK")
