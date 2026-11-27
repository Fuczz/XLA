"""Kiểm thử làm mượt hộp EMA/Kalman và giới hạn độ trễ bỏ phiếu nhãn (drowsy/smoothing.py).

Chạy:
    python tests/test_smoothing.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from drowsy.config import SmoothingCfg
from drowsy.detectors.base import Box, Observation
from drowsy.smoothing import BoxSmoother


def test_ema_and_kalman_reduce_jitter_variance() -> None:
    rng = np.random.default_rng(12)
    raw_x1 = 100.0 + rng.normal(0.0, 5.0, size=60)

    for method in ("ema", "kalman"):
        sm = BoxSmoother(SmoothingCfg(enabled=True, method=method, alpha=0.3, label_vote_n=3))
        out_x1 = []
        for i, x1 in enumerate(raw_x1):
            obs = Observation(i * 0.033, True, False, False, boxes=[Box("face", int(x1), 80, int(x1) + 120, 220)])
            s_obs = sm.smooth(obs)
            out_x1.append(s_obs.boxes[0].x1)
        assert float(np.var(out_x1[5:])) < float(np.var(raw_x1[5:])), f"{method} không giảm phương sai jitter"


def test_label_vote_latency_within_bound_and_reset() -> None:
    cfg = SmoothingCfg(enabled=True, method="ema", label_vote_n=3, max_added_latency_s=0.20)
    sm = BoxSmoother(cfg)
    dt = 0.033  # 30 FPS
    # 5 khung mở mắt, sau đó nhắm mắt liên tục từ t_close = 5 * dt
    t_close = 5 * dt
    t_detected = None
    for i in range(15):
        t = i * dt
        closed = i >= 5
        res = sm.smooth(Observation(t, True, closed, False))
        if closed and res.eyes_closed and t_detected is None:
            t_detected = t
    assert t_detected is not None
    assert (t_detected - t_close) <= cfg.max_added_latency_s

    # Mất mặt -> tự reset sạch
    sm.smooth(Observation(1.0, False, None, None))
    res_after = sm.smooth(Observation(1.033, True, False, False))
    assert res_after.eyes_closed is False


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("PASS", fn.__name__)
    print(f"{len(fns)} test OK")
