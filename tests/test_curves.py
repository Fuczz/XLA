"""Kiểm thử đường cong FROC/PR mức sự kiện (scripts/evaluate_events.py).

Chạy:
    python tests/test_curves.py
"""
from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.evaluate_events import (
    compute_curves,
    load_labels_csv,
    load_log_csv,
    parse_grid_spec,
    trapezoid_area,
    write_curves_csv,
    write_curves_html,
)


def test_trapezoid_area_hand_calculated() -> None:
    # Hình thang trên [0, 1] cao 0 -> 1 có diện tích = 0.5; trên [0, 2] cao đều 1 có diện tích = 2.0
    assert math.isclose(trapezoid_area([0.0, 1.0], [0.0, 1.0]), 0.5)
    assert math.isclose(trapezoid_area([0.0, 1.0, 2.0], [1.0, 1.0, 1.0]), 2.0)
    assert math.isclose(parse_grid_spec("0.5:1.5:3")[1], 1.0)


def test_curves_monotonic_and_operating_point() -> None:
    rows = load_log_csv(ROOT / "tests" / "fixtures" / "log_example.csv")
    labels = load_labels_csv(ROOT / "tests" / "fixtures" / "labels_example.csv")
    grid = parse_grid_spec("0.5:3.5:7")
    cdata = compute_curves(rows, labels, param="warn_closed_s", grid_values=grid, max_fp_per_hour=100.0)
    pts = cdata["points"]
    assert len(pts) == 7
    # Khi tăng ngưỡng warn_closed_s (khó báo hơn), recall không được tăng ngược lại
    recalls = [float(p["recall"]) for p in pts if p["recall"] is not None]
    assert recalls[0] >= recalls[-1]
    assert cdata["best_point"] is not None
    assert float(cdata["best_point"]["fp_per_hour"]) <= 100.0

    with tempfile.TemporaryDirectory() as tmp:
        c_csv = Path(tmp) / "curves.csv"
        c_html = Path(tmp) / "curves.html"
        write_curves_csv(cdata, c_csv)
        write_curves_html(cdata, c_html)
        assert c_csv.exists()
        html_txt = c_html.read_text(encoding="utf-8")
        assert "<svg" in html_txt and "http://" not in html_txt and "https://" not in html_txt


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("PASS", fn.__name__)
    print(f"{len(fns)} test OK")
