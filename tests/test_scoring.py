"""Kiểm thử điểm buồn ngủ tổng hợp 0-100 và các chế độ quyết định rules/score/hybrid.

Chạy:
    python tests/test_scoring.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from drowsy.config import ScoreCfg, TemporalCfg
from drowsy.detectors.base import Observation
from drowsy.monitor import DrowsinessMonitor, Level
from drowsy.scoring import DrowsinessScorer, piecewise_norm


def test_monotonic_by_features() -> None:
    tc = TemporalCfg()
    sc = ScoreCfg(alpha=1.0)
    scorer = DrowsinessScorer(sc, tc)

    # Tăng closed_s -> điểm tăng đơn điệu
    s0 = scorer.compute_raw_score(closed_s=0.0)
    s1 = scorer.compute_raw_score(closed_s=1.0)
    s2 = scorer.compute_raw_score(closed_s=2.0)
    assert s0 < s1 < s2

    # Tăng PERCLOS -> điểm tăng đơn điệu
    p0 = scorer.compute_raw_score(perclos=0.0)
    p1 = scorer.compute_raw_score(perclos=0.15)
    p2 = scorer.compute_raw_score(perclos=0.35)
    assert p0 < p1 < p2

    # Tăng số ngáp & gật -> điểm tăng đơn điệu
    y0 = scorer.compute_raw_score(yawn_count=0, nod_count=0)
    y1 = scorer.compute_raw_score(yawn_count=2, nod_count=0)
    y2 = scorer.compute_raw_score(yawn_count=2, nod_count=3)
    assert y0 < y1 < y2


def test_acute_danger_floor_and_ema() -> None:
    tc = TemporalCfg()
    sc = ScoreCfg(alpha=0.2, acute_danger_floor=85.0)
    scorer = DrowsinessScorer(sc, tc)

    # EMA bắt đầu từ 0 rồi tăng dần khi có dấu hiệu vừa
    v1 = scorer.update(closed_s=0.0)
    v2 = scorer.update(closed_s=1.0, yawn_count=2)
    v3 = scorer.update(closed_s=1.0, yawn_count=2)
    assert v1 == 0.0 and v1 < v2 < v3

    # Sàn cấp tính: closed_s >= danger_closed_s => score >= 85 ngay lập tức
    v_danger = scorer.update(closed_s=tc.danger_closed_s)
    assert v_danger >= 85.0


def test_weight_renormalization_when_eyes_unavailable() -> None:
    tc = TemporalCfg()
    sc = ScoreCfg(alpha=1.0)
    scorer = DrowsinessScorer(sc, tc)
    # Khi không có mắt (eyes_available=False) nhưng ngáp và gật đều ở mức tối đa -> điểm chuẩn hóa lại tới 100
    s = scorer.compute_raw_score(
        yawn_count=tc.yawn_warn_count * 2,
        nod_count=tc.nod_warn_count * 2,
        eyes_available=False,
    )
    assert math.isclose(s, 100.0, abs_tol=0.1), s


def test_decision_mode_rules_preserves_legacy_levels() -> None:
    tc = TemporalCfg()
    mon_rules = DrowsinessMonitor(tc, score_cfg=ScoreCfg(decision_mode="rules"))
    levels = []
    fps = 30
    for i in range(12 * fps):
        t = i / fps
        closed = 5.0 <= t < 8.0
        st = mon_rules.update(Observation(t, True, closed, False))
        levels.append(st.level)
    assert Level.WARNING in levels and Level.DANGER in levels
    # Trước 5s phải hoàn toàn OK
    assert all(lv == Level.OK for lv in levels[: 5 * fps])


def test_decision_mode_score_and_hybrid() -> None:
    tc = TemporalCfg()
    mon_score = DrowsinessMonitor(tc, score_cfg=ScoreCfg(decision_mode="score", alpha=1.0, score_warn=40.0, score_danger=70.0))
    st = mon_score.update(Observation(0.0, True, True, False))
    st2 = mon_score.update(Observation(2.5, True, True, False))
    assert st2.score >= 85.0 and st2.level == Level.DANGER

    mon_hyb = DrowsinessMonitor(tc, score_cfg=ScoreCfg(decision_mode="hybrid", alpha=1.0))
    st_h = mon_hyb.update(Observation(0.0, True, True, False))
    st_h2 = mon_hyb.update(Observation(2.5, True, True, False))
    assert st_h2.level == Level.DANGER and st_h2.score >= 85.0


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("PASS", fn.__name__)
    print(f"{len(fns)} test OK")
