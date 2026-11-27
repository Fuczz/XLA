"""Kiểm thử bảng chuỗi i18n vi/en (drowsy/i18n.py).

Chạy:
    python tests/test_i18n.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from drowsy.i18n import STRINGS, t, translate_reasons


def test_all_reasons_present_in_vi_and_en() -> None:
    required = [
        "OK", "WARNING", "DANGER",
        "EYES_CLOSED", "PERCLOS", "YAWNING", "BLINK_RATE", "SLOW_BLINK",
        "HEAD_NOD", "DISTRACTED", "NO_FACE",
        "NO_FACE:CAMERA_BLOCKED", "NO_FACE:FACE_TURNED_AWAY", "NO_FACE:FACE_LOST",
        "EYES_OCCLUDED_SUNGLASSES", "EYES_NOT_MONITORED", "SCORE", "SYSTEM FAULT",
        "REST_SUGGESTION",
    ]
    for key in required:
        assert key in STRINGS["en"], f"Thiếu khóa EN: {key}"
        assert key in STRINGS["vi"], f"Thiếu khóa VI: {key}"
        assert t(key, "vi") != "" and t(key, "en") != ""

    # Thiếu khóa -> trả lại khóa gốc, không crash
    assert t("UNKNOWN_CUSTOM_REASON", "vi") == "UNKNOWN_CUSTOM_REASON"
    assert translate_reasons(["EYES_CLOSED", "UNKNOWN_X"], "vi") == ["Nhắm mắt lâu", "UNKNOWN_X"]


if __name__ == "__main__":
    test_all_reasons_present_in_vi_and_en()
    print("PASS test_all_reasons_present_in_vi_and_en")
    print("1 test OK")
