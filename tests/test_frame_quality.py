"""Kiểm thử đo chất lượng khung hình (drowsy/frame_quality.py).

Chạy:
    python tests/test_frame_quality.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from drowsy.frame_quality import compute_frame_stats


def test_black_frame_stats() -> None:
    black = np.zeros((240, 320, 3), dtype=np.uint8)
    st = compute_frame_stats(black)
    assert st.brightness == 0.0
    assert st.contrast == 0.0
    assert st.sharpness == 0.0


def test_noisy_vs_blurred_sharpness() -> None:
    rng = np.random.default_rng(42)
    noisy = rng.integers(0, 256, size=(240, 320, 3), dtype=np.uint8)
    blurred = cv2.GaussianBlur(noisy, (15, 15), 5.0)
    st_noisy = compute_frame_stats(noisy)
    st_blur = compute_frame_stats(blurred)
    assert st_noisy.contrast > st_blur.contrast
    assert st_noisy.sharpness > st_blur.sharpness * 5.0
    assert 100.0 <= st_noisy.brightness <= 155.0


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("PASS", fn.__name__)
    print(f"{len(fns)} test OK")
