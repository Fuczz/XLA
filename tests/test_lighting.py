"""Kiểm thử nhận diện điều kiện ánh sáng DAY/LOW/IR, CLAHE và ghi đè ngưỡng tạm thời.

Chạy:
    python tests/test_lighting.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from drowsy.config import Config, LightingCfg
from drowsy.lighting import LightingManager, LightingMode, apply_clahe, detect_raw_lighting_mode


def test_raw_lighting_classification() -> None:
    cfg = LightingCfg(enabled=True, low_threshold=65.0, ir_channel_diff_max=5.0)
    # Ảnh màu sáng bình thường -> DAY
    day = np.zeros((120, 160, 3), dtype=np.uint8)
    day[:, :, 0], day[:, :, 1], day[:, :, 2] = 150, 170, 190
    assert detect_raw_lighting_mode(day, cfg) == LightingMode.DAY

    # Ảnh màu tối (B!=G!=R nhưng V < 65) -> LOW
    low = np.zeros((120, 160, 3), dtype=np.uint8)
    low[:, :, 0], low[:, :, 1], low[:, :, 2] = 20, 30, 45
    assert detect_raw_lighting_mode(low, cfg) == LightingMode.LOW

    # Ảnh hồng ngoại: 3 kênh B,G,R bằng nhau -> IR
    ir = np.full((120, 160, 3), 90, dtype=np.uint8)
    assert detect_raw_lighting_mode(ir, cfg) == LightingMode.IR


def test_hysteresis_prevents_flicker() -> None:
    cfg = LightingCfg(enabled=True, mode_hold_s=2.0)
    mgr = LightingManager(cfg)
    low = np.zeros((80, 80, 3), dtype=np.uint8)
    low[:, :, 0], low[:, :, 1], low[:, :, 2] = 15, 25, 35

    assert mgr.update(low, 0.0) == LightingMode.DAY
    assert mgr.update(low, 1.5) == LightingMode.DAY  # chưa đủ 2.0s
    assert mgr.update(low, 2.1) == LightingMode.LOW  # đủ 2.0s -> chuyển LOW


def test_clahe_increases_contrast() -> None:
    cfg = LightingCfg(enabled=True, clip_limit=3.0, tile_grid=8)
    rng = np.random.default_rng(1)
    low_contrast = rng.integers(30, 50, size=(120, 160, 3), dtype=np.uint8)
    enhanced = apply_clahe(low_contrast, cfg)
    assert float(enhanced.std()) > float(low_contrast.std())


def test_overrides_applied_and_restored() -> None:
    cfg = Config()
    cfg.lighting.enabled = True
    cfg.lighting.mode_hold_s = 0.0
    orig_ear = cfg.mediapipe.ear_thresh
    orig_eye_conf = cfg.yolo.conf["eye_closed"]

    mgr = LightingManager(cfg.lighting)
    low = np.zeros((60, 60, 3), dtype=np.uint8)
    low[:, :, 0], low[:, :, 1], low[:, :, 2] = 10, 20, 35
    mgr.update(low, 0.0)
    mgr.update(low, 0.1)
    assert mgr.mode == LightingMode.LOW

    with mgr.apply_overrides(cfg):
        assert not math.isclose(cfg.mediapipe.ear_thresh, orig_ear)
        assert not math.isclose(cfg.yolo.conf["eye_closed"], orig_eye_conf)

    # Sau khi thoát khối, cấu hình gốc phải được hoàn trả chính xác
    assert math.isclose(cfg.mediapipe.ear_thresh, orig_ear)
    assert math.isclose(cfg.yolo.conf["eye_closed"], orig_eye_conf)


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("PASS", fn.__name__)
    print(f"{len(fns)} test OK")
