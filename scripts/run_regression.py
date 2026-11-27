"""Chạy bộ kiểm thử hồi quy (regression) bằng replay trên cấu hình hiện tại so với baseline.

Ví dụ:
    python scripts/run_regression.py
    python scripts/run_regression.py --config configs/default.yaml
    python scripts/run_regression.py --update-baseline   # CHỈ chạy thủ công có chủ đích, cấm trong CI
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from drowsy.config import Config, load_config
from drowsy.monitor import Level
from scripts.evaluate_events import (
    evaluate_log,
    load_labels_csv,
    load_log_csv,
    log_rows_from_replay,
    replay,
)


def evaluate_regression_suite(
    manifest_path: str | Path,
    baseline_path: str | Path,
    cfg: Config,
) -> Tuple[bool, List[Dict[str, Any]], Dict[str, Any]]:
    """Chạy replay mọi kịch bản trong manifest.yaml và đối chiếu với ngưỡng + baseline.json."""
    mpath = Path(manifest_path)
    bpath = Path(baseline_path)
    manifest = yaml.safe_load(mpath.read_text(encoding="utf-8")) or {}
    baseline = json.loads(bpath.read_text(encoding="utf-8")) if bpath.exists() else {}

    all_ok = True
    rows_out: List[Dict[str, Any]] = []
    current_snapshot: Dict[str, Any] = {}

    for item in manifest.get("scenarios", []):
        name = item["name"]
        log_p = (mpath.parent / item["log"]).resolve()
        lbl_p = (mpath.parent / item["labels"]).resolve()
        raw_rows = load_log_csv(log_p)
        labels = load_labels_csv(lbl_p)
        states = replay(raw_rows, cfg.temporal, score_cfg=cfg.score)
        rep_rows = log_rows_from_replay(raw_rows, states)
        _, m = evaluate_log(rep_rows, labels, min_level=Level.WARNING)

        f1 = m["f1"]
        fp_h = m["fp_per_hour"]
        lat_mean = m["latency"]["mean"]

        current_snapshot[name] = {
            "tp": m["tp"],
            "fp": m["fp"],
            "fn": m["fn"],
            "f1": None if f1 is None else round(float(f1), 4),
            "fp_per_hour": None if fp_h is None else round(float(fp_h), 4),
            "latency_mean": None if lat_mean is None else round(float(lat_mean), 4),
        }

        reasons: List[str] = []
        min_f1 = item.get("min_f1")
        max_fp_h = item.get("max_fp_per_hour")
        max_lat = item.get("max_latency_s")

        if min_f1 is not None:
            if f1 is None or float(f1) < float(min_f1) - 1e-6:
                reasons.append(f"F1={f1} < min_f1={min_f1}")
        if max_fp_h is not None:
            if fp_h is not None and float(fp_h) > float(max_fp_h) + 1e-6:
                reasons.append(f"FP/h={fp_h:.2f} > max_fp_h={max_fp_h}")
        if max_lat is not None:
            if lat_mean is not None and float(lat_mean) > float(max_lat) + 1e-6:
                reasons.append(f"lat={lat_mean:.2f} > max_lat={max_lat}")

        # So sánh thêm với baseline.json nếu đã chốt (không được tệ hơn dung sai)
        base_item = baseline.get(name)
        if base_item:
            f1_drop_tol = float(item.get("f1_drop_tol", 0.05))
            if base_item.get("f1") is not None and (f1 is None or float(f1) < float(base_item["f1"]) - f1_drop_tol):
                reasons.append(f"F1 tụt so với baseline ({base_item['f1']})")

        ok = len(reasons) == 0
        if not ok:
            all_ok = False
        rows_out.append({
            "name": name,
            "ok": ok,
            "f1": f1,
            "fp_per_hour": fp_h,
            "latency_mean": lat_mean,
            "base_f1": base_item.get("f1") if base_item else None,
            "reasons": reasons,
        })

    return all_ok, rows_out, current_snapshot


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Chạy bộ kiểm thử hồi quy (regression)")
    ap.add_argument("--manifest", default="tests/regression/manifest.yaml")
    ap.add_argument("--baseline", default="tests/regression/baseline.json")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--update-baseline", action="store_true",
                    help="Cập nhật baseline.json từ kết quả hiện tại (CẤM dùng trong CI)")
    args = ap.parse_args(argv)

    if args.update_baseline and os.environ.get("CI", "").lower() in ("1", "true", "yes"):
        print("LỖI: Cấm chạy --update-baseline trong môi trường CI!", file=sys.stderr)
        return 2

    cfg = load_config(args.config)
    ok, rows, snapshot = evaluate_regression_suite(args.manifest, args.baseline, cfg)

    print(f"{'Kịch bản':<24} {'F1':>8} {'BaseF1':>8} {'FP/h':>8} {'Lat(s)':>8} {'KQ':>6}  Chi tiết")
    print("-" * 82)
    for r in rows:
        f1_s = "n/a" if r["f1"] is None else f"{r['f1']*100:.1f}%"
        bf1_s = "n/a" if r["base_f1"] is None else f"{r['base_f1']*100:.1f}%"
        fp_s = "n/a" if r["fp_per_hour"] is None else f"{r['fp_per_hour']:.1f}"
        lt_s = "n/a" if r["latency_mean"] is None else f"{r['latency_mean']:.2f}"
        st_s = "PASS" if r["ok"] else "FAIL"
        print(f"{r['name']:<24} {f1_s:>8} {bf1_s:>8} {fp_s:>8} {lt_s:>8} {st_s:>6}  {'; '.join(r['reasons'])}")

    if args.update_baseline:
        print("\n[CẢNH BÁO] Đang ghi đè baseline regression theo yêu cầu tường minh --update-baseline!")
        Path(args.baseline).parent.mkdir(parents=True, exist_ok=True)
        Path(args.baseline).write_text(json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Đã cập nhật {args.baseline}")
        return 0

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
