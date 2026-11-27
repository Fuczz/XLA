"""Huấn luyện bộ phân loại điểm buồn ngủ (tùy chọn, dùng scikit-learn) từ log CSV và nhãn sự kiện.

Cài đặt tùy chọn:
    pip install -r requirements-ml.txt

Ví dụ:
    python scripts/train_score_model.py --logs log1.csv log2.csv --labels lbl1.csv lbl2.csv \
        --out models/score_weights.json --model logistic

Lưu ý:
  - Dữ liệu ít sẽ dễ bị overfit. Chỉ bật `score.decision_mode: score|hybrid` khi mô hình
    vượt baseline luật trên tập test theo FP/giờ và recall.
  - Trọng số LogisticRegression xuất ra JSON để runtime KHÔNG cần scikit-learn.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from drowsy.config import TemporalCfg
from drowsy.monitor import Level
from drowsy.scoring import LEARNED_FEATURE_NAMES, predict_learned_score
from scripts.evaluate_events import (
    EventInterval,
    LogRow,
    evaluate_log,
    load_labels_csv,
    load_log_csv,
    replay,
)

DROWSY_EVENTS = {"drowsy", "microsleep", "yawn", "nod"}


def build_window_dataset(
    log_pairs: Sequence[Tuple[Sequence[LogRow], Sequence[EventInterval], str]],
    window_s: float = 10.0,
    step_s: float = 2.0,
    horizon_s: float = 5.0,
    temporal_cfg: Optional[TemporalCfg] = None,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Tạo tập mẫu (X, y, groups) theo cửa sổ trượt từ các cặp (log, labels, group_id)."""
    cfg = temporal_cfg or TemporalCfg()
    xs: List[List[float]] = []
    ys: List[int] = []
    groups: List[str] = []

    for rows, labels, grp in log_pairs:
        if not rows:
            continue
        states = replay(rows, cfg)
        t_start = rows[0].t
        t_end = rows[-1].t
        drowsy_labels = [l for l in labels if l.event in DROWSY_EVENTS]

        cur = t_start + window_s
        while cur <= t_end:
            win_states = [st for r, st in zip(rows, states) if cur - window_s <= r.t <= cur]
            if win_states:
                perclos_vals = [s.perclos for s in win_states if s.perclos is not None]
                br_vals = [s.blink_rate for s in win_states if s.blink_rate is not None]
                bd_vals = [s.blink_dur_mean for s in win_states if s.blink_dur_mean is not None]
                feat = [
                    float(max(perclos_vals)) if perclos_vals else 0.0,
                    float(max(s.closed_s for s in win_states)),
                    float(max(s.slow_blink_count for s in win_states)),
                    float(max(s.yawn_count for s in win_states)),
                    float(max(s.nod_count for s in win_states)),
                    float(max(br_vals)) if br_vals else 0.0,
                    float(max(bd_vals)) if bd_vals else 0.0,
                ]
                has_event = any(
                    l.end_s >= cur and l.start_s <= cur + horizon_s
                    for l in drowsy_labels
                )
                xs.append(feat)
                ys.append(1 if has_event else 0)
                groups.append(grp)
            cur += step_s

    return np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.int64), groups


def group_train_val_test_split(
    groups: Sequence[str],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Chia chỉ số mẫu thành train/val/test theo nhóm (không làm rò rỉ khung hình cùng video)."""
    unique = sorted(set(groups))
    n = len(unique)
    if n < 3:
        # Khi có ít hơn 3 nhóm: giữ ít nhất 1 nhóm cho train và 1 nhóm cho test nếu có
        train_g = set(unique[: max(1, n - 1)])
        test_g = set(unique[max(1, n - 1) :])
        val_g: set = set()
    else:
        n_train = max(1, int(round(0.7 * n)))
        n_val = max(1, int(round(0.15 * n)))
        if n_train + n_val >= n:
            n_train = max(1, n - 2)
            n_val = 1
        train_g = set(unique[:n_train])
        val_g = set(unique[n_train : n_train + n_val])
        test_g = set(unique[n_train + n_val :])

    idx_train = np.array([i for i, g in enumerate(groups) if g in train_g], dtype=int)
    idx_val = np.array([i for i, g in enumerate(groups) if g in val_g], dtype=int)
    idx_test = np.array([i for i, g in enumerate(groups) if g in test_g], dtype=int)
    return idx_train, idx_val, idx_test


def train_and_export_model(
    X: np.ndarray,
    y: np.ndarray,
    groups: Sequence[str],
    model_type: str = "logistic",
    out_json: Optional[str | Path] = None,
) -> Dict[str, object]:
    """Huấn luyện LogisticRegression hoặc GradientBoosting (lazy import sklearn) và xuất JSON."""
    try:
        from sklearn.ensemble import GradientBoostingClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import precision_score, recall_score, roc_auc_score
        from sklearn.preprocessing import StandardScaler
    except ImportError as exc:
        raise ImportError(
            "Chưa cài scikit-learn. Hãy chạy: pip install -r requirements-ml.txt"
        ) from exc

    idx_tr, idx_va, idx_te = group_train_val_test_split(groups)
    eval_idx = idx_te if len(idx_te) > 0 else idx_tr

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X[idx_tr])
    y_tr = y[idx_tr]
    X_ev = scaler.transform(X[eval_idx])
    y_ev = y[eval_idx]

    if model_type == "gbdt":
        clf = GradientBoostingClassifier(random_state=42)
    else:
        clf = LogisticRegression(max_iter=1000, random_state=42)
    clf.fit(X_tr, y_tr)

    probs = clf.predict_proba(X_ev)[:, 1]
    preds = (probs >= 0.5).astype(int)
    auc = float(roc_auc_score(y_ev, probs)) if len(set(y_ev.tolist())) > 1 else None
    prec = float(precision_score(y_ev, preds, zero_division=0))
    rec = float(recall_score(y_ev, preds, zero_division=0))

    weights_payload: Optional[Dict[str, object]] = None
    if model_type == "logistic":
        weights_payload = {
            "model": "logistic",
            "features": list(LEARNED_FEATURE_NAMES),
            "mean": [float(v) for v in scaler.mean_],
            "scale": [float(v) for v in scaler.scale_],
            "coef": [float(v) for v in clf.coef_[0]],
            "intercept": float(clf.intercept_[0]),
        }
        if out_json is not None:
            p = Path(out_json)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(weights_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "model": model_type,
        "n_train": int(len(idx_tr)),
        "n_val": int(len(idx_va)),
        "n_test": int(len(idx_te)),
        "precision": prec,
        "recall": rec,
        "roc_auc": auc,
        "weights": weights_payload,
        "eval_probs": probs,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Huấn luyện bộ phân loại điểm buồn ngủ từ log CSV")
    ap.add_argument("--logs", nargs="+", required=True, help="Danh sách file log CSV")
    ap.add_argument("--labels", nargs="+", required=True, help="Danh sách file nhãn sự kiện tương ứng")
    ap.add_argument("--model", choices=["logistic", "gbdt"], default="logistic")
    ap.add_argument("--window-s", type=float, default=10.0)
    ap.add_argument("--step-s", type=float, default=2.0)
    ap.add_argument("--horizon-s", type=float, default=5.0)
    ap.add_argument("--out", default="models/score_weights.json", help="File JSON lưu trọng số logistic")
    args = ap.parse_args(argv)

    if len(args.logs) != len(args.labels):
        print("Lỗi: số lượng --logs và --labels phải bằng nhau.", file=sys.stderr)
        return 2

    pairs = []
    for lp, labp in zip(args.logs, args.labels):
        rows = load_log_csv(lp)
        lbls = load_labels_csv(labp)
        pairs.append((rows, lbls, Path(lp).stem))
        _, base_m = evaluate_log(rows, lbls, min_level=Level.WARNING)
        print(f"[Baseline luật] {Path(lp).name}: F1={base_m['f1']} | FP/h={base_m['fp_per_hour']}")

    X, y, groups = build_window_dataset(
        pairs, window_s=args.window_s, step_s=args.step_s, horizon_s=args.horizon_s
    )
    if len(X) == 0 or len(set(y.tolist())) < 2:
        print("Lỗi: không đủ mẫu hoặc chỉ có 1 lớp nhãn để huấn luyện.", file=sys.stderr)
        return 1

    try:
        res = train_and_export_model(X, y, groups, model_type=args.model, out_json=args.out)
    except ImportError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    print(
        f"[{args.model}] train={res['n_train']} val={res['n_val']} test={res['n_test']} | "
        f"Precision={res['precision']:.3f} Recall={res['recall']:.3f} ROC-AUC={res['roc_auc']}"
    )
    if res["weights"] is not None:
        print(f"Đã xuất trọng số JSON (không cần sklearn ở runtime): {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
