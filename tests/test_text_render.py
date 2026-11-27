"""Kiểm thử vẽ tiếng Việt có dấu, strip_accents và fallback khi thiếu font/Pillow.

Chạy:
    python tests/test_text_render.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from drowsy.text_render import TextRenderer, strip_accents


def test_strip_accents() -> None:
    assert strip_accents("CẢNH BÁO: Nhắm mắt lâu, Đang ngủ gật!") == "CANH BAO: Nham mat lau, Dang ngu gat!"
    assert strip_accents("đường đi") == "duong di"


def test_fallback_without_pil_or_font() -> None:
    r = TextRenderer(font_path="nonexistent_font_xyz.ttf", force_fallback=True)
    assert r.using_pil is False
    img = np.zeros((100, 300, 3), dtype=np.uint8)
    out = r.draw_lines(img, [("CẢNH BÁO: Nhắm mắt", (10, 20), (255, 255, 255))])
    assert int(out.sum()) > 0


def test_pil_render_if_available() -> None:
    try:
        import PIL  # noqa: F401
    except ImportError:
        print("SKIP: chưa cài Pillow (cài bằng `pip install -r requirements-notify.txt`)")
        return
    r = TextRenderer()
    img = np.zeros((100, 300, 3), dtype=np.uint8)
    out = r.draw_lines(img, [("NGUY HIỂM: Gật gù", (10, 20), (0, 255, 255))])
    assert int(out.sum()) > 0


if __name__ == "__main__":
    test_strip_accents()
    print("PASS test_strip_accents")
    test_fallback_without_pil_or_font()
    print("PASS test_fallback_without_pil_or_font")
    test_pil_render_if_available()
    print("PASS test_pil_render_if_available")
    print("3 test OK")
