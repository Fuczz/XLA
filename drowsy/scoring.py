"""Tính điểm buồn ngủ tổng hợp 0-100 từ các dấu hiệu độc lập và (tùy chọn) trọng số học từ log."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, Optional

from .config import ScoreCfg, TemporalCfg

LEARNED_FEATURE_NAMES = (
    "perclos",
    "closed_s",
    "slow_blink_count",
    "yawn_count",
    "nod_count",
    "blink_rate",
    "blink_dur_mean",
)


def piecewise_norm(value: float, warn: float, danger: float) -> float:
    """Chuẩn hóa tuyến tính từng đoạn về [0, 1]: 0 -> 0.0, warn -> 0.5, danger -> 1.0."""
    if value <= 0.0:
        return 0.0
    if warn <= 0.0:
        return 1.0
    if value <= warn:
        return 0.5 * (value / warn)
    if danger <= warn:
        return 1.0
    if value >= danger:
        return 1.0
    return 0.5 + 0.5 * ((value - warn) / (danger - warn))


def load_learned_weights(path: str | Path) -> Optional[Dict[str, object]]:
    """Nạp trọng số LogisticRegression xuất ra JSON (không cần sklearn ở runtime)."""
    p = Path(path)
    if not path or not p.exists():
        return None
    with open(p, "r", encoding="utf-8") as f:
        data = json.load(f)
    if "coef" not in data or "intercept" not in data:
        return None
    return data


def predict_learned_score(feature_map: Dict[str, float], weights: Dict[str, object]) -> float:
    """Tính điểm 0-100 từ trọng số logistic JSON bằng sigmoid thuần Python/math."""
    names = weights.get("features", list(LEARNED_FEATURE_NAMES))
    coef = weights["coef"]
    mean = weights.get("mean", [0.0] * len(names))
    scale = weights.get("scale", [1.0] * len(names))
    z = float(weights["intercept"])
    for i, name in enumerate(names):
        x = float(feature_map.get(name, 0.0))
        s = float(scale[i]) if float(scale[i]) != 0.0 else 1.0
        z += float(coef[i]) * ((x - float(mean[i])) / s)
    z = max(-40.0, min(40.0, z))
    prob = 1.0 / (1.0 + math.exp(-z))
    return float(prob * 100.0)


class DrowsinessScorer:
    """Tổng hợp các dấu hiệu buồn ngủ thành điểm liên tục 0-100 có làm mượt EMA và sàn cấp tính."""

    def __init__(self, score_cfg: ScoreCfg, temporal_cfg: TemporalCfg):
        self.sc = score_cfg
        self.tc = temporal_cfg
        self._ema: Optional[float] = None
        self._learned = (
            load_learned_weights(score_cfg.learned_weights_path)
            if score_cfg.learned_weights_path else None
        )

    def reset(self) -> None:
        self._ema = None

    def compute_raw_score(
        self,
        *,
        perclos: Optional[float] = None,
        closed_s: float = 0.0,
        slow_blink_count: int = 0,
        yawn_count: int = 0,
        nod_count: int = 0,
        head_down_s: float = 0.0,
        blink_rate: Optional[float] = None,
        blink_dur_mean: Optional[float] = None,
        eyes_available: bool = True,
    ) -> float:
        """Tính điểm thô 0-100 trước khi làm mượt EMA (có chuẩn hóa lại trọng số nếu thiếu nhóm đặc trưng)."""
        tc = self.tc

        if self._learned is not None:
            fmap = {
                "perclos": 0.0 if perclos is None else float(perclos),
                "closed_s": float(closed_s),
                "slow_blink_count": float(slow_blink_count),
                "yawn_count": float(yawn_count),
                "nod_count": float(nod_count),
                "blink_rate": 0.0 if blink_rate is None else float(blink_rate),
                "blink_dur_mean": 0.0 if blink_dur_mean is None else float(blink_dur_mean),
            }
            return predict_learned_score(fmap, self._learned)

        feats: Dict[str, Optional[float]] = {
            "perclos": (
                None if (not eyes_available or perclos is None)
                else piecewise_norm(perclos, tc.perclos_warn, tc.perclos_danger)
            ),
            "closed_s": (
                None if not eyes_available
                else piecewise_norm(closed_s, tc.warn_closed_s, tc.danger_closed_s)
            ),
            "slow_blink": (
                None if not eyes_available
                else piecewise_norm(
                    float(slow_blink_count),
                    float(tc.slow_blink_warn_count),
                    float(tc.slow_blink_warn_count * 2),
                )
            ),
            "yawn": piecewise_norm(
                float(yawn_count),
                float(tc.yawn_warn_count),
                float(tc.yawn_warn_count * 2),
            ),
            "nod": max(
                piecewise_norm(float(nod_count), float(tc.nod_warn_count), float(tc.nod_warn_count * 2)),
                piecewise_norm(head_down_s, tc.head_down_warn_s, tc.head_down_danger_s),
            ),
            "blink_rate": (
                None if (not eyes_available or blink_rate is None)
                else piecewise_norm(
                    max(0.0, blink_rate - 20.0),
                    max(1.0, tc.blink_rate_high - 20.0),
                    max(2.0, (tc.blink_rate_high - 20.0) * 2.0),
                )
            ),
            "blink_dur": (
                None if (not eyes_available or blink_dur_mean is None)
                else piecewise_norm(
                    max(0.0, blink_dur_mean - 0.15),
                    max(0.05, tc.blink_dur_warn_s - 0.15),
                    max(0.10, tc.slow_blink_max_s - 0.15),
                )
            ),
        }

        weighted_sum = 0.0
        total_w = 0.0
        for name, val in feats.items():
            if val is None:
                continue
            w = float(self.sc.weights.get(name, 0.0))
            if w <= 0.0:
                continue
            weighted_sum += w * val
            total_w += w

        if total_w <= 0.0:
            return 0.0
        return max(0.0, min(100.0, (weighted_sum / total_w) * 100.0))

    def update(
        self,
        *,
        perclos: Optional[float] = None,
        closed_s: float = 0.0,
        slow_blink_count: int = 0,
        yawn_count: int = 0,
        nod_count: int = 0,
        head_down_s: float = 0.0,
        blink_rate: Optional[float] = None,
        blink_dur_mean: Optional[float] = None,
        eyes_available: bool = True,
    ) -> float:
        """Cập nhật điểm buồn ngủ 0-100 (EMA + sàn cấp tính khi nhắm mắt/cúi đầu nguy hiểm)."""
        raw = self.compute_raw_score(
            perclos=perclos,
            closed_s=closed_s,
            slow_blink_count=slow_blink_count,
            yawn_count=yawn_count,
            nod_count=nod_count,
            head_down_s=head_down_s,
            blink_rate=blink_rate,
            blink_dur_mean=blink_dur_mean,
            eyes_available=eyes_available,
        )
        a = float(min(1.0, max(0.01, self.sc.alpha)))
        if self._ema is None:
            self._ema = raw
        else:
            self._ema = a * raw + (1.0 - a) * self._ema

        score = self._ema
        # Sàn cấp tính: nhắm mắt hoặc cúi đầu đạt ngưỡng DANGER => điểm luôn >= acute_danger_floor (85)
        if closed_s >= self.tc.danger_closed_s or head_down_s >= self.tc.head_down_danger_s:
            score = max(score, self.sc.acute_danger_floor)
            self._ema = max(self._ema, score)
        return round(max(0.0, min(100.0, score)), 2)
