"""Kiểm thử báo cáo tách theo điều kiện (--by-condition).

Chạy:
    python tests/test_by_condition.py
"""
from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.evaluate_events import (
    ConditionInterval,
    EventInterval,
    evaluate_by_condition,
    format_by_condition_table,
    match_events,
    write_by_condition_html,
)


def test_split_by_condition_low_sample_and_empty() -> None:
    conds = [
        ConditionInterval(0.0, 30.0, "normal"),
        ConditionInterval(30.0, 60.0, "night"),
        ConditionInterval(60.0, 90.0, "sunglasses"),  # điều kiện không có sự kiện nào
    ]
    labels = [
        EventInterval(5.0, 8.0, "drowsy"),      # normal -> TP
        EventInterval(15.0, 18.0, "drowsy"),    # normal -> TP
        EventInterval(35.0, 38.0, "microsleep"),# night -> FN (bỏ sót)
    ]
    preds = [
        EventInterval(6.0, 9.0),   # khớp label 1 (normal)
        EventInterval(16.0, 19.0), # khớp label 2 (normal)
        EventInterval(45.0, 48.0), # FP trong night
    ]
    match = match_events(preds, labels, tolerance=2.0)
    cm = evaluate_by_condition(match, conds, min_events=2)

    assert cm["normal"]["tp"] == 2 and cm["normal"]["fn"] == 0 and cm["normal"]["low_sample"] is False
    assert math.isclose(cm["normal"]["recall"], 1.0)
    assert cm["night"]["tp"] == 0 and cm["night"]["fn"] == 1 and cm["night"]["fp"] == 1 and cm["night"]["low_sample"] is True
    assert math.isclose(cm["night"]["recall"], 0.0)
    assert cm["sunglasses"]["events"] == 0 and cm["sunglasses"]["recall"] is None and cm["sunglasses"]["low_sample"] is True

    txt = format_by_condition_table(cm, min_events=2)
    assert "mau it" in txt and "night" in txt and "sunglasses" in txt

    with tempfile.TemporaryDirectory() as tmp:
        hp = Path(tmp) / "cond.html"
        write_by_condition_html(cm, hp, min_events=2)
        h = hp.read_text(encoding="utf-8")
        assert "fee2e2" in h and "http://" not in h and "https://" not in h


if __name__ == "__main__":
    test_split_by_condition_low_sample_and_empty()
    print("PASS test_split_by_condition_low_sample_and_empty")
    print("1 test OK")
