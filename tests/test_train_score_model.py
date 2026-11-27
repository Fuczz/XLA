"""Kiểm thử huấn luyện bộ phân loại điểm buồn ngủ (scripts/train_score_model.py).

Nếu chưa cài scikit-learn, in `SKIP:` và thoát mã 0.
Chạy:
    python tests/test_train_score_model.py
"""
from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from drowsy.config import ScoreCfg, TemporalCfg
from drowsy.scoring import DrowsinessScorer, LEARNED_FEATURE_NAMES, load_learned_weights, predict_learned_score
from scripts.train_score_model import train_and_export_model


def test_synthetic_separable_and_json_roundtrip() -> None:
    rng = np.random.default_rng(7)
    n_per_cls = 90
    # Lớp 0 (tỉnh táo): chỉ số thấp; Lớp 1 (buồn ngủ): chỉ số cao
    X0 = rng.normal(loc=[0.05, 0.1, 0.2, 0.0, 0.0, 14.0, 0.18], scale=[0.02, 0.05, 0.2, 0.1, 0.1, 2.0, 0.03], size=(n_per_cls, 7))
    X1 = rng.normal(loc=[0.32, 2.2, 4.0, 2.5, 3.0, 38.0, 0.48], scale=[0.05, 0.3, 0.5, 0.4, 0.5, 4.0, 0.05], size=(n_per_cls, 7))
    X = np.vstack([X0, X1])
    y = np.array([0] * n_per_cls + [1] * n_per_cls, dtype=np.int64)
    # 6 nhóm (g0..g5), mỗi nhóm chứa cả 2 lớp
    groups = [f"g{i % 6}" for i in range(n_per_cls)] + [f"g{i % 6}" for i in range(n_per_cls)]

    with tempfile.TemporaryDirectory() as tmp:
        out_json = Path(tmp) / "score_weights.json"
        res = train_and_export_model(X, y, groups, model_type="logistic", out_json=out_json)
        assert res["roc_auc"] is not None and res["roc_auc"] >= 0.95, res
        assert out_json.exists()

        # Nạp lại JSON bằng runtime thuần (không dùng sklearn) và kiểm tra điểm khớp
        w = load_learned_weights(out_json)
        assert w is not None
        sample_low = dict(zip(LEARNED_FEATURE_NAMES, X0[0].tolist()))
        sample_high = dict(zip(LEARNED_FEATURE_NAMES, X1[0].tolist()))
        s_low = predict_learned_score(sample_low, w)
        s_high = predict_learned_score(sample_high, w)
        assert s_low < 20.0 and s_high > 80.0, (s_low, s_high)

        # Kiểm tra DrowsinessScorer nạp learned_weights_path cho cùng điểm
        sc = ScoreCfg(alpha=1.0, learned_weights_path=str(out_json))
        scorer = DrowsinessScorer(sc, TemporalCfg())
        s_runtime = scorer.compute_raw_score(
            perclos=sample_high["perclos"],
            closed_s=sample_high["closed_s"],
            slow_blink_count=int(round(sample_high["slow_blink_count"])),
            yawn_count=int(round(sample_high["yawn_count"])),
            nod_count=int(round(sample_high["nod_count"])),
            blink_rate=sample_high["blink_rate"],
            blink_dur_mean=sample_high["blink_dur_mean"],
        )
        assert s_runtime > 80.0


if __name__ == "__main__":
    try:
        import sklearn  # noqa: F401
    except ImportError:
        print("SKIP: chưa cài scikit-learn (cài bằng `pip install -r requirements-ml.txt`)")
        raise SystemExit(0)

    test_synthetic_separable_and_json_roundtrip()
    print("PASS test_synthetic_separable_and_json_roundtrip")
    print("1 test OK")
