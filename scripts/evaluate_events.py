"""Đánh giá hệ thống phát hiện buồn ngủ theo mức SỰ KIỆN từ file log CSV.

Ví dụ:
    python scripts/evaluate_events.py --log tests/fixtures/log_example.csv --labels tests/fixtures/labels_example.csv
    python scripts/evaluate_events.py --log out.csv --labels labels.csv --out report.json --out-html report.html
    python scripts/evaluate_events.py --log out.csv --labels labels.csv --sweep sweep.csv --max-fp-per-hour 2
    python scripts/evaluate_events.py --compare a.csv b.csv --labels labels.csv
"""
from __future__ import annotations

import argparse
import csv
import dataclasses as dc
import html
import itertools
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

# Cho phép chạy trực tiếp `python scripts/evaluate_events.py` từ thư mục gốc dự án
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from drowsy.config import ScoreCfg, TemporalCfg
from drowsy.detectors.base import Observation
from drowsy.monitor import DrowsinessMonitor, Level, State

VALID_EVENTS = ("drowsy", "yawn", "microsleep", "nod", "distract")


@dc.dataclass(frozen=True)
class LogRow:
    """Một dòng dữ liệu trong file log CSV."""

    t: float
    face: bool
    eyes_closed: Optional[bool]
    mouth_open: Optional[bool]
    eye_score: Optional[float]
    level: Level
    perclos: Optional[float]
    closed_s: float
    yawns: int
    reasons: Tuple[str, ...] = ()
    head_pitch: Optional[float] = None
    head_yaw: Optional[float] = None


@dc.dataclass(frozen=True)
class EventInterval:
    """Một khoảng sự kiện (nhãn thật hoặc cảnh báo dự đoán)."""

    start_s: float
    end_s: float
    event: str = "alert"
    max_level: Optional[Level] = None
    reasons: Tuple[str, ...] = ()


@dc.dataclass(frozen=True)
class MatchPair:
    """Một cặp ghép đúng (TP) giữa nhãn thật và dự đoán."""

    label: EventInterval
    pred: EventInterval
    latency_s: float


@dc.dataclass(frozen=True)
class MatchResult:
    """Kết quả ghép toàn bộ nhãn thật và dự đoán."""

    tp_pairs: Tuple[MatchPair, ...]
    fp_preds: Tuple[EventInterval, ...]
    fn_labels: Tuple[EventInterval, ...]


def _parse_opt_bool(raw: Optional[str]) -> Optional[bool]:
    if raw is None:
        return None
    s = raw.strip().lower()
    if s in ("", "none", "null", "nan"):
        return None
    if s in ("1", "true", "yes"):
        return True
    if s in ("0", "false", "no"):
        return False
    raise ValueError(f"Giá trị boolean không hợp lệ: {raw!r}")


def _parse_opt_float(raw: Optional[str]) -> Optional[float]:
    if raw is None:
        return None
    s = raw.strip()
    if s == "" or s.lower() in ("none", "null", "nan"):
        return None
    return float(s)


def _parse_level(raw: str) -> Level:
    s = raw.strip().upper()
    if s in ("OK", "0"):
        return Level.OK
    if s in ("WARNING", "WARN", "1"):
        return Level.WARNING
    if s in ("DANGER", "2"):
        return Level.DANGER
    raise ValueError(f"Mức cảnh báo không hợp lệ: {raw!r}")


def load_log_csv(path: str | Path) -> List[LogRow]:
    """Đọc file log CSV sinh bởi `drowsy --log`."""
    rows: List[LogRow] = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            reasons_raw = (r.get("reasons") or "").strip()
            reasons = tuple(x for x in reasons_raw.split("|") if x) if reasons_raw else ()
            rows.append(
                LogRow(
                    t=float(r["t"]),
                    face=bool(_parse_opt_bool(r.get("face")) or False),
                    eyes_closed=_parse_opt_bool(r.get("eyes_closed")),
                    mouth_open=_parse_opt_bool(r.get("mouth_open")),
                    eye_score=_parse_opt_float(r.get("eye_score")),
                    level=_parse_level(r["level"]),
                    perclos=_parse_opt_float(r.get("perclos")),
                    closed_s=float(r.get("closed_s") or 0.0),
                    yawns=int(float(r.get("yawns") or 0)),
                    reasons=reasons,
                    head_pitch=_parse_opt_float(r.get("pitch")),
                    head_yaw=_parse_opt_float(r.get("yaw")),
                )
            )
    return rows


def load_labels_csv(path: str | Path) -> List[EventInterval]:
    """Đọc file nhãn sự kiện CSV (cột: start_s,end_s,event)."""
    labels: List[EventInterval] = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            ev = r["event"].strip().lower()
            start_s = float(r["start_s"])
            end_s = float(r["end_s"])
            if end_s < start_s:
                raise ValueError(f"Nhãn có end_s < start_s: {r}")
            labels.append(EventInterval(start_s=start_s, end_s=end_s, event=ev))
    labels.sort(key=lambda e: (e.start_s, e.end_s))
    return labels


def extract_predicted_events(
    log_rows: Sequence[LogRow],
    min_level: Level = Level.WARNING,
    merge_gap: float = 2.0,
) -> List[EventInterval]:
    """Trích các đoạn cảnh báo liên tục có level >= min_level và gộp các đoạn cách nhau < merge_gap."""
    raw_segments: List[EventInterval] = []
    seg_start: Optional[float] = None
    seg_end: Optional[float] = None
    seg_max_level: Level = Level.OK
    seg_reasons: List[str] = []

    for row in log_rows:
        if row.level >= min_level:
            if seg_start is None:
                seg_start = row.t
                seg_max_level = row.level
                seg_reasons = []
            seg_end = row.t
            if row.level > seg_max_level:
                seg_max_level = row.level
            for rsn in row.reasons:
                if rsn not in seg_reasons:
                    seg_reasons.append(rsn)
        else:
            if seg_start is not None and seg_end is not None:
                raw_segments.append(
                    EventInterval(
                        start_s=seg_start,
                        end_s=seg_end,
                        event="alert",
                        max_level=seg_max_level,
                        reasons=tuple(seg_reasons),
                    )
                )
                seg_start = seg_end = None
                seg_max_level = Level.OK
                seg_reasons = []

    if seg_start is not None and seg_end is not None:
        raw_segments.append(
            EventInterval(
                start_s=seg_start,
                end_s=seg_end,
                event="alert",
                max_level=seg_max_level,
                reasons=tuple(seg_reasons),
            )
        )

    if not raw_segments:
        return []

    merged: List[EventInterval] = [raw_segments[0]]
    for seg in raw_segments[1:]:
        prev = merged[-1]
        if seg.start_s - prev.end_s < merge_gap:
            combined_reasons = list(prev.reasons)
            for rsn in seg.reasons:
                if rsn not in combined_reasons:
                    combined_reasons.append(rsn)
            max_lv = prev.max_level
            if seg.max_level is not None and (max_lv is None or seg.max_level > max_lv):
                max_lv = seg.max_level
            merged[-1] = EventInterval(
                start_s=prev.start_s,
                end_s=max(prev.end_s, seg.end_s),
                event="alert",
                max_level=max_lv,
                reasons=tuple(combined_reasons),
            )
        else:
            merged.append(seg)
    return merged


def match_events(
    preds: Sequence[EventInterval],
    labels: Sequence[EventInterval],
    tolerance: float = 2.0,
) -> MatchResult:
    """Ghép dự đoán với nhãn thật tham lam theo thời gian.

    Dự đoán là TP nếu giao với [label.start_s - tolerance, label.end_s + tolerance].
    Mỗi nhãn ghép tối đa một dự đoán; mỗi dự đoán ghép tối đa một nhãn.
    """
    sorted_preds = sorted(preds, key=lambda e: (e.start_s, e.end_s))
    sorted_labels = sorted(labels, key=lambda e: (e.start_s, e.end_s))
    used_preds = [False] * len(sorted_preds)

    tp_pairs: List[MatchPair] = []
    fn_labels: List[EventInterval] = []

    eps = 1e-9
    for lbl in sorted_labels:
        win_start = lbl.start_s - tolerance - eps
        win_end = lbl.end_s + tolerance + eps
        matched_idx: Optional[int] = None
        for idx, pred in enumerate(sorted_preds):
            if used_preds[idx]:
                continue
            if pred.end_s >= win_start and pred.start_s <= win_end:
                matched_idx = idx
                break
        if matched_idx is not None:
            used_preds[matched_idx] = True
            pred = sorted_preds[matched_idx]
            tp_pairs.append(MatchPair(label=lbl, pred=pred, latency_s=pred.start_s - lbl.start_s))
        else:
            fn_labels.append(lbl)

    fp_preds = [pred for idx, pred in enumerate(sorted_preds) if not used_preds[idx]]
    return MatchResult(
        tp_pairs=tuple(tp_pairs),
        fp_preds=tuple(fp_preds),
        fn_labels=tuple(fn_labels),
    )


def _percentile(values: Sequence[float], q: float) -> Optional[float]:
    if not values:
        return None
    s = sorted(values)
    if len(s) == 1:
        return float(s[0])
    pos = (len(s) - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(s[lo])
    return float(s[lo] + (s[hi] - s[lo]) * (pos - lo))


def _latency_stats(latencies: Sequence[float]) -> Dict[str, Optional[float]]:
    if not latencies:
        return {"mean": None, "median": None, "p90": None}
    return {
        "mean": float(statistics.mean(latencies)),
        "median": float(statistics.median(latencies)),
        "p90": _percentile(latencies, 0.90),
    }


def total_duration(log_rows: Sequence[LogRow], labels: Sequence[EventInterval] = ()) -> float:
    """Tính tổng thời lượng (giây) của phiên dựa trên log (hoặc nhãn nếu log rỗng)."""
    if len(log_rows) >= 2:
        return max(0.0, log_rows[-1].t - log_rows[0].t)
    if labels:
        return max(0.0, max(l.end_s for l in labels) - min(l.start_s for l in labels))
    return 0.0


def compute_metrics(match: MatchResult, duration_s: float) -> Dict[str, object]:
    """Tính các chỉ số chất lượng sự kiện: precision, recall, F1, độ trễ, FP/giờ và theo từng event."""
    tp = len(match.tp_pairs)
    fp = len(match.fp_preds)
    fn = len(match.fn_labels)

    precision: Optional[float] = tp / (tp + fp) if (tp + fp) > 0 else None
    recall: Optional[float] = tp / (tp + fn) if (tp + fn) > 0 else None
    if precision is not None and recall is not None and (precision + recall) > 0:
        f1: Optional[float] = 2.0 * precision * recall / (precision + recall)
    else:
        f1 = None

    fp_per_hour: Optional[float] = (fp / duration_s * 3600.0) if duration_s > 0 else None
    latencies = [p.latency_s for p in match.tp_pairs]

    # Tách chỉ số theo từng loại event có trong nhãn (và 3 loại chuẩn nếu xuất hiện)
    event_types: List[str] = []
    for p in match.tp_pairs:
        if p.label.event not in event_types:
            event_types.append(p.label.event)
    for fn_lbl in match.fn_labels:
        if fn_lbl.event not in event_types:
            event_types.append(fn_lbl.event)
    event_types.sort(key=lambda e: (VALID_EVENTS.index(e) if e in VALID_EVENTS else 99, e))

    by_event: Dict[str, Dict[str, object]] = {}
    for ev in event_types:
        ev_tps = [p for p in match.tp_pairs if p.label.event == ev]
        ev_fns = [l for l in match.fn_labels if l.event == ev]
        ev_tp = len(ev_tps)
        ev_fn = len(ev_fns)
        ev_recall = ev_tp / (ev_tp + ev_fn) if (ev_tp + ev_fn) > 0 else None
        by_event[ev] = {
            "count": ev_tp + ev_fn,
            "tp": ev_tp,
            "fn": ev_fn,
            "recall": ev_recall,
            "latency": _latency_stats([p.latency_s for p in ev_tps]),
        }

    return {
        "duration_s": duration_s,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fp_per_hour": fp_per_hour,
        "latency": _latency_stats(latencies),
        "by_event": by_event,
    }


def replay(
    log_rows: Sequence[LogRow],
    temporal_cfg: TemporalCfg,
    score_cfg: Optional[ScoreCfg] = None,
) -> List[State]:
    """Dựng lại Observation từ log CSV và chạy lại DrowsinessMonitor mà không gọi model."""
    mon = DrowsinessMonitor(temporal_cfg, score_cfg=score_cfg)
    states: List[State] = []
    for r in log_rows:
        obs = Observation(
            t=r.t,
            face_found=r.face,
            eyes_closed=r.eyes_closed if r.face else None,
            mouth_open=r.mouth_open if r.face else None,
            eye_score=r.eye_score,
            head_pitch=r.head_pitch if r.face else None,
            head_yaw=r.head_yaw if r.face else None,
        )
        states.append(mon.update(obs))
    return states


def log_rows_from_replay(log_rows: Sequence[LogRow], states: Sequence[State]) -> List[LogRow]:
    """Tạo danh sách LogRow mới với level/reasons cập nhật từ kết quả replay."""
    out: List[LogRow] = []
    for r, st in zip(log_rows, states):
        out.append(
            LogRow(
                t=r.t,
                face=r.face,
                eyes_closed=r.eyes_closed,
                mouth_open=r.mouth_open,
                eye_score=r.eye_score,
                level=st.level,
                perclos=st.perclos,
                closed_s=st.closed_s,
                yawns=st.yawn_count,
                reasons=tuple(st.reasons),
            )
        )
    return out


def evaluate_log(
    log_rows: Sequence[LogRow],
    labels: Sequence[EventInterval],
    min_level: Level = Level.WARNING,
    merge_gap: float = 2.0,
    tolerance: float = 2.0,
) -> Tuple[MatchResult, Dict[str, object]]:
    """Chạy toàn bộ pipeline trích sự kiện -> ghép -> tính chỉ số."""
    preds = extract_predicted_events(log_rows, min_level=min_level, merge_gap=merge_gap)
    match = match_events(preds, labels, tolerance=tolerance)
    dur = total_duration(log_rows, labels)
    metrics = compute_metrics(match, dur)
    return match, metrics


DEFAULT_SWEEP_GRID: Dict[str, Tuple[float, ...]] = {
    "warn_closed_s": (0.8, 1.0, 1.2),
    "danger_closed_s": (1.8, 2.0, 2.5),
    "perclos_warn": (0.12, 0.15, 0.20),
    "perclos_danger": (0.25, 0.30),
    "yawn_min_s": (1.2, 1.5),
}


def sweep_thresholds(
    log_rows: Sequence[LogRow],
    labels: Sequence[EventInterval],
    base_cfg: Optional[TemporalCfg] = None,
    min_level: Level = Level.WARNING,
    merge_gap: float = 2.0,
    tolerance: float = 2.0,
    grid: Optional[Dict[str, Sequence[float]]] = None,
) -> List[Dict[str, object]]:
    """Quét lưới ngưỡng TemporalCfg bằng replay() và trả về danh sách kết quả."""
    cfg_base = base_cfg or TemporalCfg()
    g = grid or DEFAULT_SWEEP_GRID
    keys = ["warn_closed_s", "danger_closed_s", "perclos_warn", "perclos_danger", "yawn_min_s"]
    results: List[Dict[str, object]] = []

    for vals in itertools.product(*(g[k] for k in keys)):
        params = dict(zip(keys, vals))
        if params["danger_closed_s"] <= params["warn_closed_s"]:
            continue
        if params["perclos_danger"] <= params["perclos_warn"]:
            continue
        cfg = dc.replace(cfg_base, **params)
        states = replay(log_rows, cfg)
        replayed_rows = log_rows_from_replay(log_rows, states)
        _, metrics = evaluate_log(
            replayed_rows, labels, min_level=min_level, merge_gap=merge_gap, tolerance=tolerance
        )
        results.append(
            {
                **params,
                "tp": metrics["tp"],
                "fp": metrics["fp"],
                "fn": metrics["fn"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "fp_per_hour": metrics["fp_per_hour"],
            }
        )
    return results


def write_sweep_csv(rows: Sequence[Dict[str, object]], path: str | Path) -> None:
    """Ghi bảng kết quả sweep ra CSV."""
    cols = [
        "warn_closed_s", "danger_closed_s", "perclos_warn", "perclos_danger", "yawn_min_s",
        "tp", "fp", "fn", "precision", "recall", "f1", "fp_per_hour",
    ]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            out = {k: ("" if r[k] is None else f"{r[k]:.4f}" if isinstance(r[k], float) else r[k]) for k in cols}
            w.writerow(out)


def top_sweep_results(
    rows: Sequence[Dict[str, object]],
    max_fp_per_hour: float = 2.0,
    top_k: int = 5,
) -> List[Dict[str, object]]:
    """Lọc các tổ hợp có FP/giờ <= max_fp_per_hour và xếp hạng theo F1 giảm dần."""
    eligible = [
        r for r in rows
        if r["fp_per_hour"] is not None and float(r["fp_per_hour"]) <= max_fp_per_hour
    ]
    eligible.sort(
        key=lambda r: (
            -1.0 if r["f1"] is None else float(r["f1"]),
            -float(r["fp_per_hour"]),
        ),
        reverse=True,
    )
    return eligible[:top_k]


def _fmt(val: Optional[float], digits: int = 3, pct: bool = False) -> str:
    if val is None:
        return "n/a"
    if pct:
        return f"{val * 100:.1f}%"
    return f"{val:.{digits}f}"


def format_metrics_table(metrics: Dict[str, object], title: str = "KẾT QUẢ ĐÁNH GIÁ SỰ KIỆN") -> str:
    """Định dạng bảng kết quả tổng hợp và theo từng loại sự kiện."""
    lat = metrics["latency"]
    lines = [
        f"=== {title} ===",
        f"Thời lượng: {metrics['duration_s']:.1f}s | TP={metrics['tp']}  FP={metrics['fp']}  FN={metrics['fn']}",
        f"Precision: {_fmt(metrics['precision'], pct=True)}  |  Recall: {_fmt(metrics['recall'], pct=True)}  |  F1: {_fmt(metrics['f1'], pct=True)}",
        f"Độ trễ (s): mean={_fmt(lat['mean'], 2)}  median={_fmt(lat['median'], 2)}  p90={_fmt(lat['p90'], 2)}",
        f"Báo nhầm / giờ (FP/h): {_fmt(metrics['fp_per_hour'], 2)}",
    ]
    by_event = metrics["by_event"]
    if by_event:
        lines.append("")
        lines.append(f"{'Event':<12} {'Count':>5} {'TP':>4} {'FN':>4} {'Recall':>8} {'Lat(mean)':>10} {'Lat(med)':>9} {'Lat(p90)':>9}")
        lines.append("-" * 68)
        for ev, info in by_event.items():
            el = info["latency"]
            lines.append(
                f"{ev:<12} {info['count']:>5} {info['tp']:>4} {info['fn']:>4} "
                f"{_fmt(info['recall'], pct=True):>8} {_fmt(el['mean'], 2):>10} "
                f"{_fmt(el['median'], 2):>9} {_fmt(el['p90'], 2):>9}"
            )
    return "\n".join(lines)


def format_compare_table(
    name_a: str, metrics_a: Dict[str, object], name_b: str, metrics_b: Dict[str, object]
) -> str:
    """In bảng so sánh hai log cạnh nhau trên cùng tập nhãn."""
    rows = [
        ("TP", str(metrics_a["tp"]), str(metrics_b["tp"])),
        ("FP", str(metrics_a["fp"]), str(metrics_b["fp"])),
        ("FN", str(metrics_a["fn"]), str(metrics_b["fn"])),
        ("Precision", _fmt(metrics_a["precision"], pct=True), _fmt(metrics_b["precision"], pct=True)),
        ("Recall", _fmt(metrics_a["recall"], pct=True), _fmt(metrics_b["recall"], pct=True)),
        ("F1", _fmt(metrics_a["f1"], pct=True), _fmt(metrics_b["f1"], pct=True)),
        ("Latency mean (s)", _fmt(metrics_a["latency"]["mean"], 2), _fmt(metrics_b["latency"]["mean"], 2)),
        ("Latency median (s)", _fmt(metrics_a["latency"]["median"], 2), _fmt(metrics_b["latency"]["median"], 2)),
        ("Latency p90 (s)", _fmt(metrics_a["latency"]["p90"], 2), _fmt(metrics_b["latency"]["p90"], 2)),
        ("FP / hour", _fmt(metrics_a["fp_per_hour"], 2), _fmt(metrics_b["fp_per_hour"], 2)),
    ]
    w_a = max(len(name_a), 14)
    w_b = max(len(name_b), 14)
    lines = [
        "=== SO SÁNH HAI LOG ===",
        f"{'Chỉ số':<20} {name_a:>{w_a}} {name_b:>{w_b}}",
        "-" * (22 + w_a + w_b),
    ]
    for k, va, vb in rows:
        lines.append(f"{k:<20} {va:>{w_a}} {vb:>{w_b}}")
    return "\n".join(lines)


def write_json_report(match: MatchResult, metrics: Dict[str, object], path: str | Path) -> None:
    """Xuất báo cáo JSON chi tiết."""
    payload = {
        "metrics": metrics,
        "tp": [
            {
                "event": p.label.event,
                "label": [p.label.start_s, p.label.end_s],
                "pred": [p.pred.start_s, p.pred.end_s],
                "latency_s": round(p.latency_s, 4),
            }
            for p in match.tp_pairs
        ],
        "fp": [{"pred": [e.start_s, e.end_s], "reasons": list(e.reasons)} for e in match.fp_preds],
        "fn": [{"event": e.event, "label": [e.start_s, e.end_s]} for e in match.fn_labels],
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def write_html_report(match: MatchResult, metrics: Dict[str, object], path: str | Path) -> None:
    """Xuất báo cáo HTML tự chứa (không CDN) kèm timeline SVG tô màu TP/FP/FN."""
    all_times = [0.0, float(metrics["duration_s"])]
    for p in match.tp_pairs:
        all_times.extend([p.label.start_s, p.label.end_s, p.pred.start_s, p.pred.end_s])
    for e in match.fp_preds:
        all_times.extend([e.start_s, e.end_s])
    for e in match.fn_labels:
        all_times.extend([e.start_s, e.end_s])
    t_min = min(all_times) if all_times else 0.0
    t_max = max(all_times) if all_times else 1.0
    span = max(t_max - t_min, 1.0)

    svg_w, svg_h = 920, 170
    left, right = 90, 20
    plot_w = svg_w - left - right

    def x_pos(t: float) -> float:
        return left + (t - t_min) / span * plot_w

    svg_parts: List[str] = [
        f'<svg viewBox="0 0 {svg_w} {svg_h}" width="100%" height="{svg_h}">',
        f'<rect x="{left}" y="25" width="{plot_w}" height="36" fill="#f3f4f6" rx="4"/>',
        f'<rect x="{left}" y="82" width="{plot_w}" height="36" fill="#f3f4f6" rx="4"/>',
        '<text x="10" y="48" font-size="13" fill="#111827" font-family="sans-serif">Nhãn thật</text>',
        '<text x="10" y="105" font-size="13" fill="#111827" font-family="sans-serif">Dự đoán</text>',
    ]

    # Các vạch trục thời gian
    ticks = 6
    for i in range(ticks + 1):
        tv = t_min + span * i / ticks
        xp = x_pos(tv)
        svg_parts.append(f'<line x1="{xp:.1f}" y1="20" x2="{xp:.1f}" y2="128" stroke="#d1d5db" stroke-dasharray="3,3"/>')
        svg_parts.append(
            f'<text x="{xp:.1f}" y="148" text-anchor="middle" font-size="11" fill="#4b5563" font-family="sans-serif">{tv:.1f}s</text>'
        )

    def _bar(start_s: float, end_s: float, y: int, color: str, tip: str) -> str:
        x1 = x_pos(start_s)
        w = max(4.0, x_pos(end_s) - x1)
        return (
            f'<rect x="{x1:.1f}" y="{y}" width="{w:.1f}" height="28" rx="3" fill="{color}" opacity="0.9">'
            f"<title>{html.escape(tip)}</title></rect>"
        )

    # TP: xanh lá trên cả hai dải
    for p in match.tp_pairs:
        svg_parts.append(
            _bar(p.label.start_s, p.label.end_s, 29, "#16a34a",
                 f"TP Label ({p.label.event}): {p.label.start_s:.1f}s - {p.label.end_s:.1f}s")
        )
        svg_parts.append(
            _bar(p.pred.start_s, p.pred.end_s, 86, "#16a34a",
                 f"TP Pred: {p.pred.start_s:.1f}s - {p.pred.end_s:.1f}s (latency={p.latency_s:.2f}s)")
        )
    # FN: cam trên dải nhãn thật
    for e in match.fn_labels:
        svg_parts.append(
            _bar(e.start_s, e.end_s, 29, "#f59e0b",
                 f"FN Label ({e.event}): {e.start_s:.1f}s - {e.end_s:.1f}s")
        )
    # FP: đỏ trên dải dự đoán
    for e in match.fp_preds:
        svg_parts.append(
            _bar(e.start_s, e.end_s, 86, "#dc2626",
                 f"FP Pred: {e.start_s:.1f}s - {e.end_s:.1f}s ({'|'.join(e.reasons)})")
        )
    svg_parts.append("</svg>")

    ev_rows = []
    for ev, info in metrics["by_event"].items():
        el = info["latency"]
        ev_rows.append(
            f"<tr><td>{html.escape(ev)}</td><td>{info['count']}</td><td>{info['tp']}</td>"
            f"<td>{info['fn']}</td><td>{_fmt(info['recall'], pct=True)}</td>"
            f"<td>{_fmt(el['mean'], 2)}</td><td>{_fmt(el['median'], 2)}</td><td>{_fmt(el['p90'], 2)}</td></tr>"
        )
    ev_table = (
        "<table><thead><tr><th>Sự kiện</th><th>Số lượng</th><th>TP</th><th>FN</th>"
        "<th>Recall</th><th>Trễ TB (s)</th><th>Trễ trung vị (s)</th><th>Trễ p90 (s)</th></tr></thead>"
        f"<tbody>{''.join(ev_rows)}</tbody></table>"
        if ev_rows else "<p>Không có nhãn sự kiện.</p>"
    )

    lat = metrics["latency"]
    doc = f"""<!doctype html>
<html lang="vi">
<head>
<meta charset="utf-8">
<title>Báo cáo đánh giá sự kiện - Drowsiness Detector</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 24px; color: #111827; }}
  h1, h2 {{ margin-bottom: 8px; }}
  .cards {{ display: flex; flex-wrap: wrap; gap: 12px; margin: 16px 0; }}
  .card {{ border: 1px solid #e5e7eb; border-radius: 8px; padding: 12px 16px; min-width: 120px; background: #f9fafb; }}
  .card .k {{ font-size: 12px; color: #6b7280; }}
  .card .v {{ font-size: 20px; font-weight: 600; margin-top: 4px; }}
  .legend {{ display: flex; gap: 16px; font-size: 13px; margin: 8px 0 12px; }}
  .dot {{ display: inline-block; width: 12px; height: 12px; border-radius: 2px; margin-right: 5px; vertical-align: middle; }}
  table {{ border-collapse: collapse; width: 100%; max-width: 920px; margin-top: 12px; }}
  th, td {{ border: 1px solid #e5e7eb; padding: 8px 10px; text-align: left; font-size: 14px; }}
  th {{ background: #f3f4f6; }}
</style>
</head>
<body>
  <h1>Báo cáo đánh giá theo sự kiện</h1>
  <div class="cards">
    <div class="card"><div class="k">TP / FP / FN</div><div class="v">{metrics['tp']} / {metrics['fp']} / {metrics['fn']}</div></div>
    <div class="card"><div class="k">Precision</div><div class="v">{_fmt(metrics['precision'], pct=True)}</div></div>
    <div class="card"><div class="k">Recall</div><div class="v">{_fmt(metrics['recall'], pct=True)}</div></div>
    <div class="card"><div class="k">F1</div><div class="v">{_fmt(metrics['f1'], pct=True)}</div></div>
    <div class="card"><div class="k">FP / giờ</div><div class="v">{_fmt(metrics['fp_per_hour'], 2)}</div></div>
    <div class="card"><div class="k">Độ trễ TB / Med / p90</div><div class="v">{_fmt(lat['mean'], 2)} / {_fmt(lat['median'], 2)} / {_fmt(lat['p90'], 2)}s</div></div>
  </div>
  <h2>Timeline sự kiện</h2>
  <div class="legend">
    <span><i class="dot" style="background:#16a34a"></i>TP (Đúng)</span>
    <span><i class="dot" style="background:#dc2626"></i>FP (Báo nhầm)</span>
    <span><i class="dot" style="background:#f59e0b"></i>FN (Bỏ sót)</span>
  </div>
  {''.join(svg_parts)}
  <h2>Chi tiết theo loại sự kiện</h2>
  {ev_table}
</body>
</html>
"""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(doc)


@dc.dataclass(frozen=True)
class ConditionInterval:
    """Một đoạn thời gian gắn điều kiện môi trường/người dùng (vd: normal, night, glasses)."""

    start_s: float
    end_s: float
    condition: str


def parse_grid_spec(spec: str) -> List[float]:
    """Chuyển chuỗi lưới `a:b:n` thành danh sách n giá trị cách đều từ a đến b."""
    parts = spec.strip().split(":")
    if len(parts) != 3:
        raise ValueError(f"Định dạng --grid phải là a:b:n, nhận được: {spec!r}")
    a, b, n = float(parts[0]), float(parts[1]), int(parts[2])
    if n < 2:
        return [a]
    step = (b - a) / (n - 1)
    return [round(a + i * step, 6) for i in range(n)]


def trapezoid_area(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Tính diện tích dưới đường cong theo quy tắc hình thang sau khi sắp tăng dần theo x."""
    if len(xs) < 2 or len(xs) != len(ys):
        return 0.0
    pairs = sorted(zip(xs, ys), key=lambda p: (p[0], p[1]))
    area = 0.0
    for (x1, y1), (x2, y2) in zip(pairs[:-1], pairs[1:]):
        area += (x2 - x1) * (y1 + y2) * 0.5
    return float(area)


def compute_curves(
    log_rows: Sequence[LogRow],
    labels: Sequence[EventInterval],
    param: str,
    grid_values: Sequence[float],
    base_cfg: Optional[TemporalCfg] = None,
    score_cfg: Optional[ScoreCfg] = None,
    min_level: Level = Level.WARNING,
    merge_gap: float = 2.0,
    tolerance: float = 2.0,
    max_fp_per_hour: float = 2.0,
) -> Dict[str, object]:
    """Quét 1 tham số trên lưới bằng replay() để dựng đường cong FROC (FP/h - Recall) và PR."""
    tc_base = base_cfg or TemporalCfg()
    sc_base = score_cfg or ScoreCfg()
    points: List[Dict[str, object]] = []

    for val in grid_values:
        tc = dc.replace(tc_base)
        sc = dc.replace(sc_base)
        if param == "score_warn":
            sc = dc.replace(sc, decision_mode="score", score_warn=float(val))
        elif hasattr(tc, param):
            tc = dc.replace(tc, **{param: float(val)})
        else:
            raise ValueError(f"Tham số không hỗ trợ quét đường cong: {param!r}")

        states = replay(log_rows, tc, score_cfg=sc)
        rep_rows = log_rows_from_replay(log_rows, states)
        _, m = evaluate_log(rep_rows, labels, min_level=min_level, merge_gap=merge_gap, tolerance=tolerance)
        points.append({
            "param_value": float(val),
            "tp": m["tp"],
            "fp": m["fp"],
            "fn": m["fn"],
            "precision": m["precision"],
            "recall": m["recall"],
            "f1": m["f1"],
            "fp_per_hour": m["fp_per_hour"],
        })

    pr_pts = [(float(p["recall"]), float(p["precision"])) for p in points if p["recall"] is not None and p["precision"] is not None]
    froc_pts = [(float(p["fp_per_hour"]), float(p["recall"])) for p in points if p["fp_per_hour"] is not None and p["recall"] is not None]

    pr_auc = trapezoid_area([p[0] for p in pr_pts], [p[1] for p in pr_pts]) if len(pr_pts) >= 2 else 0.0
    froc_auc = trapezoid_area([p[0] for p in froc_pts], [p[1] for p in froc_pts]) if len(froc_pts) >= 2 else 0.0

    eligible = [p for p in points if p["fp_per_hour"] is not None and float(p["fp_per_hour"]) <= max_fp_per_hour]
    best_point = None
    if eligible:
        best_point = max(
            eligible,
            key=lambda p: (
                -1.0 if p["recall"] is None else float(p["recall"]),
                -1.0 if p["f1"] is None else float(p["f1"]),
                -float(p["fp_per_hour"]),
            ),
        )

    return {
        "param": param,
        "points": points,
        "pr_auc": round(pr_auc, 4),
        "froc_auc": round(froc_auc, 4),
        "max_fp_per_hour": max_fp_per_hour,
        "best_point": best_point,
    }


def write_curves_csv(curve_data: Dict[str, object], path: str | Path) -> None:
    cols = ["param_value", "tp", "fp", "fn", "precision", "recall", "f1", "fp_per_hour"]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for p in curve_data["points"]:
            w.writerow({k: ("" if p[k] is None else f"{p[k]:.4f}" if isinstance(p[k], float) else p[k]) for k in cols})


def write_curves_html(curve_data: Dict[str, object], path: str | Path) -> None:
    """Xuất HTML tự chứa (không CDN) chứa 2 biểu đồ SVG: FROC (FP/h - Recall) và PR."""
    pts = curve_data["points"]

    def _svg_plot(title: str, x_label: str, y_label: str, xy_pts: List[Tuple[float, float]]) -> str:
        w, h, pl, pr, pt, pb = 420, 260, 50, 20, 30, 40
        pw, ph = w - pl - pr, h - pt - pb
        xmax = max([x for x, _ in xy_pts] + [1.0])
        ymax = 1.0
        parts = [
            f'<svg viewBox="0 0 {w} {h}" width="{w}" height="{h}">',
            f'<text x="{w/2:.0f}" y="18" text-anchor="middle" font-size="13" font-weight="600">{html.escape(title)}</text>',
            f'<rect x="{pl}" y="{pt}" width="{pw}" height="{ph}" fill="#f9fafb" stroke="#d1d5db"/>',
            f'<text x="{pl + pw/2:.0f}" y="{h - 8}" text-anchor="middle" font-size="11">{html.escape(x_label)}</text>',
            f'<text x="14" y="{pt + ph/2:.0f}" text-anchor="middle" font-size="11" transform="rotate(-90 14 {pt + ph/2:.0f})">{html.escape(y_label)}</text>',
        ]
        if xy_pts:
            spts = sorted(xy_pts)
            poly = " ".join(
                f"{pl + (x / max(xmax, 1e-9)) * pw:.1f},{pt + (1.0 - min(1.0, max(0.0, y))) * ph:.1f}"
                for x, y in spts
            )
            parts.append(f'<polyline fill="none" stroke="#2563eb" stroke-width="2" points="{poly}"/>')
            for x, y in spts:
                cx = pl + (x / max(xmax, 1e-9)) * pw
                cy = pt + (1.0 - min(1.0, max(0.0, y))) * ph
                parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3.5" fill="#1d4ed8"/>')
        parts.append("</svg>")
        return "".join(parts)

    froc_xy = [(float(p["fp_per_hour"]), float(p["recall"])) for p in pts if p["fp_per_hour"] is not None and p["recall"] is not None]
    pr_xy = [(float(p["recall"]), float(p["precision"])) for p in pts if p["recall"] is not None and p["precision"] is not None]
    bp = curve_data.get("best_point")
    bp_txt = (
        f"{curve_data['param']}={bp['param_value']} (Recall={_fmt(bp['recall'], pct=True)}, FP/h={_fmt(bp['fp_per_hour'], 2)})"
        if bp else "Không có điểm thỏa ràng buộc FP/h"
    )
    doc = f"""<!doctype html>
<html lang="vi"><head><meta charset="utf-8"><title>Đường cong FROC & PR</title>
<style>body{{font-family:sans-serif;margin:24px;color:#111827}}.row{{display:flex;flex-wrap:wrap;gap:20px}}</style>
</head><body>
<h1>Đường cong đánh giá theo tham số: {html.escape(str(curve_data['param']))}</h1>
<p>PR-AUC: <b>{curve_data['pr_auc']}</b> | FROC-AUC: <b>{curve_data['froc_auc']}</b> | Điểm làm việc đề xuất (FP/h &le; {curve_data['max_fp_per_hour']}): <b>{html.escape(bp_txt)}</b></p>
<div class="row">
  {_svg_plot("FROC (FP/giờ - Recall)", "FP / giờ", "Recall", froc_xy)}
  {_svg_plot("Precision - Recall (PR)", "Recall", "Precision", pr_xy)}
</div></body></html>"""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(doc, encoding="utf-8")


def load_conditions_csv(path: str | Path) -> List[ConditionInterval]:
    """Đọc file conditions.csv (cột: start_s,end_s,condition)."""
    conds: List[ConditionInterval] = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            conds.append(ConditionInterval(float(r["start_s"]), float(r["end_s"]), r["condition"].strip()))
    return conds


def _condition_at(t: float, conditions: Sequence[ConditionInterval]) -> str:
    for c in conditions:
        if c.start_s <= t <= c.end_s:
            return c.condition
    return "unknown"


def evaluate_by_condition(
    match: MatchResult,
    conditions: Sequence[ConditionInterval],
    min_events: int = 5,
) -> Dict[str, Dict[str, object]]:
    """Tách chỉ số đánh giá theo từng điều kiện (gán theo thời điểm bắt đầu của sự kiện)."""
    names: List[str] = []
    for c in conditions:
        if c.condition not in names:
            names.append(c.condition)

    buckets: Dict[str, Dict[str, list]] = {
        n: {"tp": [], "fp": [], "fn": []} for n in names
    }

    def _ensure(name: str) -> Dict[str, list]:
        if name not in buckets:
            buckets[name] = {"tp": [], "fp": [], "fn": []}
        return buckets[name]

    for p in match.tp_pairs:
        _ensure(_condition_at(p.label.start_s, conditions))["tp"].append(p)
    for fn in match.fn_labels:
        _ensure(_condition_at(fn.start_s, conditions))["fn"].append(fn)
    for fp in match.fp_preds:
        _ensure(_condition_at(fp.start_s, conditions))["fp"].append(fp)

    out: Dict[str, Dict[str, object]] = {}
    for cond_name, data in buckets.items():
        tp, fp, fn = len(data["tp"]), len(data["fp"]), len(data["fn"])
        prec = tp / (tp + fp) if (tp + fp) > 0 else None
        rec = tp / (tp + fn) if (tp + fn) > 0 else None
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec is not None and rec is not None and (prec + rec) > 0) else None
        total_events = tp + fn
        out[cond_name] = {
            "events": total_events,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "low_sample": total_events < min_events,
        }
    return out


def format_by_condition_table(cond_metrics: Dict[str, Dict[str, object]], min_events: int = 5) -> str:
    lines = [
        "=== ĐÁNH GIÁ THEO ĐIỀU KIỆN ===",
        f"{'Điều kiện':<14} {'Events':>6} {'TP':>4} {'FP':>4} {'FN':>4} {'Prec':>8} {'Recall':>8} {'F1':>8} {'Ghi chú'}",
        "-" * 78,
    ]
    for name, m in cond_metrics.items():
        note = f"mau it (<{min_events})" if m["low_sample"] else ""
        lines.append(
            f"{name:<14} {m['events']:>6} {m['tp']:>4} {m['fp']:>4} {m['fn']:>4} "
            f"{_fmt(m['precision'], pct=True):>8} {_fmt(m['recall'], pct=True):>8} "
            f"{_fmt(m['f1'], pct=True):>8} {note}"
        )
    return "\n".join(lines)


def write_by_condition_html(cond_metrics: Dict[str, Dict[str, object]], path: str | Path, min_events: int = 5) -> None:
    """Xuất bảng HTML tự chứa theo điều kiện, tô màu ô yếu nhất và cảnh báo mẫu ít."""
    valid_recalls = [float(m["recall"]) for m in cond_metrics.values() if m["recall"] is not None]
    min_rec = min(valid_recalls) if valid_recalls else None
    rows_html = []
    for name, m in cond_metrics.items():
        is_weak = min_rec is not None and m["recall"] is not None and math.isclose(float(m["recall"]), min_rec)
        bg = ' style="background:#fee2e2"' if is_weak else ""
        note = f"Cảnh báo: mẫu ít (&lt;{min_events})" if m["low_sample"] else "Đủ mẫu"
        rows_html.append(
            f"<tr><td>{html.escape(name)}</td><td>{m['events']}</td><td>{m['tp']}</td><td>{m['fp']}</td><td>{m['fn']}</td>"
            f"<td>{_fmt(m['precision'], pct=True)}</td><td{bg}>{_fmt(m['recall'], pct=True)}</td>"
            f"<td>{_fmt(m['f1'], pct=True)}</td><td>{note}</td></tr>"
        )
    doc = f"""<!doctype html>
<html lang="vi"><head><meta charset="utf-8"><title>Đánh giá theo điều kiện</title>
<style>body{{font-family:sans-serif;margin:24px}}table{{border-collapse:collapse;width:100%;max-width:860px}}th,td{{border:1px solid #e5e7eb;padding:8px}}th{{background:#f3f4f6}}</style>
</head><body><h1>Báo cáo theo điều kiện</h1>
<table><thead><tr><th>Điều kiện</th><th>Sự kiện</th><th>TP</th><th>FP</th><th>FN</th><th>Precision</th><th>Recall</th><th>F1</th><th>Ghi chú</th></tr></thead>
<tbody>{''.join(rows_html)}</tbody></table></body></html>"""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(doc, encoding="utf-8")


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Đánh giá chất lượng cảnh báo buồn ngủ theo mức sự kiện")
    ap.add_argument("--log", help="Đường dẫn file log CSV sinh từ `python -m drowsy --log`")
    ap.add_argument("--labels", required=True, help="Đường dẫn file nhãn sự kiện CSV (start_s,end_s,event)")
    ap.add_argument("--min-level", choices=["warning", "danger"], default="warning",
                    help="Mức tối thiểu để tính là sự kiện cảnh báo (mặc định: warning)")
    ap.add_argument("--merge-gap", type=float, default=2.0,
                    help="Gộp các đoạn cảnh báo cách nhau < ngưỡng này (giây, mặc định: 2.0)")
    ap.add_argument("--tolerance", type=float, default=2.0,
                    help="Dung sai thời gian nở rộng hai phía nhãn khi ghép TP (giây, mặc định: 2.0)")
    ap.add_argument("--out", help="Xuất báo cáo JSON")
    ap.add_argument("--out-html", help="Xuất báo cáo HTML tự chứa kèm timeline SVG")
    ap.add_argument("--sweep", nargs="?", const="sweep_results.csv", default=None,
                    help="Quét lưới ngưỡng bằng replay và xuất CSV (mặc định: sweep_results.csv)")
    ap.add_argument("--max-fp-per-hour", type=float, default=2.0,
                    help="Ràng buộc FP/giờ tối đa khi in Top 5 của --sweep (mặc định: 2.0)")
    ap.add_argument("--compare", nargs=2, metavar=("LOG_A", "LOG_B"),
                    help="So sánh hai file log CSV trên cùng file nhãn")
    # Giai đoạn 7: đường cong FROC/PR và đánh giá theo điều kiện
    ap.add_argument("--curves", action="store_true", help="Vẽ đường cong FROC và PR theo 1 tham số")
    ap.add_argument("--param", default="warn_closed_s",
                    choices=["warn_closed_s", "perclos_warn", "yawn_min_s", "score_warn"],
                    help="Tham số quét cho --curves")
    ap.add_argument("--grid", default="0.5:2.0:7", help="Lưới giá trị a:b:n cho --curves")
    ap.add_argument("--curves-csv", default="curves.csv", help="File CSV lưu đường cong")
    ap.add_argument("--curves-html", default="curves.html", help="File HTML SVG lưu đường cong")
    ap.add_argument("--by-condition", help="File conditions.csv (start_s,end_s,condition)")
    ap.add_argument("--min-events", type=int, default=5, help="Ngưỡng cảnh báo mẫu ít theo điều kiện")
    ap.add_argument("--condition-html", help="Xuất bảng đánh giá theo điều kiện ra HTML")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    min_level = Level.DANGER if args.min_level == "danger" else Level.WARNING
    labels = load_labels_csv(args.labels)

    if args.compare:
        path_a, path_b = args.compare
        _, m_a = evaluate_log(
            load_log_csv(path_a), labels, min_level=min_level,
            merge_gap=args.merge_gap, tolerance=args.tolerance,
        )
        _, m_b = evaluate_log(
            load_log_csv(path_b), labels, min_level=min_level,
            merge_gap=args.merge_gap, tolerance=args.tolerance,
        )
        print(format_compare_table(Path(path_a).name, m_a, Path(path_b).name, m_b))
        return 0

    if not args.log:
        print("Lỗi: cần truyền --log hoặc --compare.", file=sys.stderr)
        return 2

    log_rows = load_log_csv(args.log)
    match, metrics = evaluate_log(
        log_rows, labels, min_level=min_level,
        merge_gap=args.merge_gap, tolerance=args.tolerance,
    )
    print(format_metrics_table(metrics))

    if args.out:
        write_json_report(match, metrics, args.out)
        print(f"Đã ghi báo cáo JSON: {args.out}")
    if args.out_html:
        write_html_report(match, metrics, args.out_html)
        print(f"Đã ghi báo cáo HTML: {args.out_html}")

    if args.by_condition:
        conds = load_conditions_csv(args.by_condition)
        cm = evaluate_by_condition(match, conds, min_events=args.min_events)
        print("\n" + format_by_condition_table(cm, min_events=args.min_events))
        if args.condition_html:
            write_by_condition_html(cm, args.condition_html, min_events=args.min_events)
            print(f"Đã ghi báo cáo theo điều kiện HTML: {args.condition_html}")

    if args.curves:
        grid_vals = parse_grid_spec(args.grid)
        cdata = compute_curves(
            log_rows, labels, param=args.param, grid_values=grid_vals,
            min_level=min_level, merge_gap=args.merge_gap, tolerance=args.tolerance,
            max_fp_per_hour=args.max_fp_per_hour,
        )
        write_curves_csv(cdata, args.curves_csv)
        write_curves_html(cdata, args.curves_html)
        print(f"\n[CURVES {args.param}] PR-AUC={cdata['pr_auc']} | FROC-AUC={cdata['froc_auc']} | CSV={args.curves_csv} | HTML={args.curves_html}")
        if cdata["best_point"]:
            bp = cdata["best_point"]
            print(f"Điểm làm việc đề xuất (FP/h <= {args.max_fp_per_hour}): {args.param}={bp['param_value']} (Recall={_fmt(bp['recall'], pct=True)}, FP/h={_fmt(bp['fp_per_hour'], 2)})")

    if args.sweep:
        sweep_rows = sweep_thresholds(
            log_rows, labels, min_level=min_level,
            merge_gap=args.merge_gap, tolerance=args.tolerance,
        )
        write_sweep_csv(sweep_rows, args.sweep)
        print(f"\nĐã ghi bảng sweep ({len(sweep_rows)} tổ hợp): {args.sweep}")
        top5 = top_sweep_results(sweep_rows, max_fp_per_hour=args.max_fp_per_hour, top_k=5)
        print(f"=== TOP 5 THEO F1 (FP/h <= {args.max_fp_per_hour}) ===")
        if not top5:
            print("Không có tổ hợp nào thỏa mãn ràng buộc FP/h.")
        else:
            header = f"{'#':<3} {'warn_c':>6} {'dang_c':>6} {'p_warn':>6} {'p_dang':>6} {'yawn_s':>6} {'F1':>8} {'FP/h':>7}"
            print(header)
            print("-" * len(header))
            for i, r in enumerate(top5, 1):
                print(
                    f"{i:<3} {r['warn_closed_s']:>6.2f} {r['danger_closed_s']:>6.2f} "
                    f"{r['perclos_warn']:>6.2f} {r['perclos_danger']:>6.2f} {r['yawn_min_s']:>6.2f} "
                    f"{_fmt(r['f1'], pct=True):>8} {_fmt(r['fp_per_hour'], 2):>7}"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
