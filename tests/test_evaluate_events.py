"""Kiểm thử đánh giá theo sự kiện (scripts/evaluate_events.py) và định dạng log (drowsy/app.py).

Chạy:
    python tests/test_evaluate_events.py
"""
from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from drowsy.app import LOG_COLUMNS, format_log_row
from drowsy.config import TemporalCfg
from drowsy.detectors.base import Observation
from drowsy.monitor import DrowsinessMonitor, Level, State
from scripts.evaluate_events import (
    EventInterval,
    LogRow,
    compute_metrics,
    evaluate_log,
    extract_predicted_events,
    format_compare_table,
    format_metrics_table,
    load_labels_csv,
    load_log_csv,
    match_events,
    replay,
    sweep_thresholds,
    top_sweep_results,
    write_html_report,
    write_json_report,
    write_sweep_csv,
)


def _row(t: float, level: Level = Level.OK, face: bool = True,
         eyes_closed=False, mouth_open=False, reasons=()) -> LogRow:
    return LogRow(
        t=t, face=face, eyes_closed=eyes_closed, mouth_open=mouth_open,
        eye_score=0.25, level=level, perclos=None, closed_s=0.0, yawns=0, reasons=tuple(reasons),
    )


def test_empty_labels_and_no_alerts() -> None:
    rows = [_row(i * 0.5, Level.OK) for i in range(21)]
    match, m = evaluate_log(rows, [])
    assert m["tp"] == 0 and m["fp"] == 0 and m["fn"] == 0
    assert m["precision"] is None and m["recall"] is None and m["f1"] is None
    assert m["fp_per_hour"] == 0.0
    assert len(match.tp_pairs) == 0


def test_perfect_tp() -> None:
    preds = [EventInterval(11.0, 14.0, "alert", Level.DANGER, ("EYES_CLOSED",))]
    labels = [EventInterval(10.0, 13.0, "microsleep")]
    match = match_events(preds, labels, tolerance=2.0)
    m = compute_metrics(match, duration_s=60.0)
    assert m["tp"] == 1 and m["fp"] == 0 and m["fn"] == 0
    assert math.isclose(m["precision"], 1.0)
    assert math.isclose(m["recall"], 1.0)
    assert math.isclose(m["f1"], 1.0)
    assert math.isclose(m["latency"]["mean"], 1.0)
    assert math.isclose(m["latency"]["median"], 1.0)
    assert math.isclose(m["latency"]["p90"], 1.0)
    assert math.isclose(m["fp_per_hour"], 0.0)


def test_fn_missed_event() -> None:
    labels = [EventInterval(10.0, 13.0, "drowsy")]
    match = match_events([], labels, tolerance=2.0)
    m = compute_metrics(match, duration_s=60.0)
    assert m["tp"] == 0 and m["fp"] == 0 and m["fn"] == 1
    assert m["precision"] is None
    assert math.isclose(m["recall"], 0.0)
    assert m["f1"] is None


def test_fp_false_alarm() -> None:
    preds = [EventInterval(5.0, 7.0, "alert", Level.WARNING, ("NO_FACE",))]
    match = match_events(preds, [], tolerance=2.0)
    m = compute_metrics(match, duration_s=1800.0)  # 0.5 giờ -> 1 FP = 2.0 FP/giờ
    assert m["tp"] == 0 and m["fp"] == 1 and m["fn"] == 0
    assert math.isclose(m["precision"], 0.0)
    assert m["recall"] is None
    assert math.isclose(m["fp_per_hour"], 2.0)


def test_merge_close_segments() -> None:
    # Đoạn 1: 10..11, đoạn 2: 12.5..13.5 (gap = 1.5 < 2.0 -> gộp), đoạn 3: 16.0..17.0 (gap = 2.5 >= 2.0 -> tách)
    rows = [
        _row(10.0, Level.WARNING, reasons=("EYES_CLOSED",)),
        _row(11.0, Level.WARNING, reasons=("EYES_CLOSED",)),
        _row(11.5, Level.OK),
        _row(12.5, Level.DANGER, reasons=("PERCLOS",)),
        _row(13.5, Level.DANGER, reasons=("PERCLOS",)),
        _row(14.5, Level.OK),
        _row(16.0, Level.WARNING, reasons=("YAWNING",)),
        _row(17.0, Level.WARNING, reasons=("YAWNING",)),
    ]
    events = extract_predicted_events(rows, min_level=Level.WARNING, merge_gap=2.0)
    assert len(events) == 2, events
    assert math.isclose(events[0].start_s, 10.0) and math.isclose(events[0].end_s, 13.5)
    assert events[0].max_level == Level.DANGER
    assert "EYES_CLOSED" in events[0].reasons and "PERCLOS" in events[0].reasons
    assert math.isclose(events[1].start_s, 16.0) and math.isclose(events[1].end_s, 17.0)


def test_tolerance_boundary() -> None:
    labels = [EventInterval(10.0, 12.0, "drowsy")]
    # Đúng biên trên: pred.start_s == label.end_s + tolerance (14.0) -> phải khớp TP
    m_on_hi = match_events([EventInterval(14.0, 15.0)], labels, tolerance=2.0)
    assert len(m_on_hi.tp_pairs) == 1
    # Đúng biên dưới: pred.end_s == label.start_s - tolerance (8.0) -> phải khớp TP
    m_on_lo = match_events([EventInterval(6.0, 8.0)], labels, tolerance=2.0)
    assert len(m_on_lo.tp_pairs) == 1
    # Vượt biên trên 0.01s -> không khớp (1 FP, 1 FN)
    m_out = match_events([EventInterval(14.01, 15.0)], labels, tolerance=2.0)
    assert len(m_out.tp_pairs) == 0 and len(m_out.fp_preds) == 1 and len(m_out.fn_labels) == 1


def test_one_to_one_greedy_matching() -> None:
    labels = [EventInterval(10.0, 15.0, "drowsy")]
    preds = [EventInterval(10.5, 11.5), EventInterval(13.0, 14.0)]
    match = match_events(preds, labels, tolerance=2.0)
    # Mỗi nhãn chỉ ghép tối đa 1 dự đoán (ưu tiên sớm nhất), dự đoán còn lại là FP
    assert len(match.tp_pairs) == 1
    assert math.isclose(match.tp_pairs[0].pred.start_s, 10.5)
    assert len(match.fp_preds) == 1
    assert math.isclose(match.fp_preds[0].start_s, 13.0)
    assert len(match.fn_labels) == 0


def test_replay_matches_direct_monitor() -> None:
    cfg = TemporalCfg()
    mon = DrowsinessMonitor(cfg)
    direct_levels = []
    log_rows = []
    fps = 10
    for i in range(25 * fps):
        t = i / fps
        face = not (18.0 <= t < 22.0)
        closed = (4.0 <= t < 6.8) or (12.0 <= t < 13.5)
        mouth = False
        obs = Observation(t, face, closed if face else None, mouth if face else None, 0.15 if closed else 0.28)
        st = mon.update(obs)
        direct_levels.append(st.level)
        log_rows.append(
            LogRow(
                t=t, face=face, eyes_closed=obs.eyes_closed, mouth_open=obs.mouth_open,
                eye_score=obs.eye_score, level=st.level, perclos=st.perclos,
                closed_s=st.closed_s, yawns=st.yawn_count, reasons=tuple(st.reasons),
            )
        )
    replayed_states = replay(log_rows, cfg)
    replayed_levels = [s.level for s in replayed_states]
    assert replayed_levels == direct_levels


def test_zero_division_safe() -> None:
    match = match_events([], [], tolerance=2.0)
    m = compute_metrics(match, duration_s=0.0)
    assert m["precision"] is None
    assert m["recall"] is None
    assert m["f1"] is None
    assert m["fp_per_hour"] is None
    table = format_metrics_table(m)
    assert "n/a" in table


def test_fixtures_expected_numbers() -> None:
    log_path = ROOT / "tests" / "fixtures" / "log_example.csv"
    labels_path = ROOT / "tests" / "fixtures" / "labels_example.csv"
    rows = load_log_csv(log_path)
    labels = load_labels_csv(labels_path)
    assert len(rows) == 601 and len(labels) == 3

    match, m = evaluate_log(rows, labels, min_level=Level.WARNING, merge_gap=2.0, tolerance=2.0)
    # Tính tay:
    # - microsleep 10..13 -> WARNING từ 11.0 (TP, latency=1.0)
    # - drowsy 25..27.5 -> WARNING từ 26.0 (TP, latency=1.0)
    # - yawn 40..42 -> chỉ 1 cái ngáp, không báo (FN)
    # - mất mặt 50..54 -> NO_FACE WARNING từ 53.0..57.0 (FP)
    assert m["tp"] == 2 and m["fp"] == 1 and m["fn"] == 1, m
    assert math.isclose(m["precision"], 2.0 / 3.0, rel_tol=1e-4)
    assert math.isclose(m["recall"], 2.0 / 3.0, rel_tol=1e-4)
    assert math.isclose(m["f1"], 2.0 / 3.0, rel_tol=1e-4)
    assert math.isclose(m["duration_s"], 60.0, rel_tol=1e-4)
    assert math.isclose(m["fp_per_hour"], 60.0, rel_tol=1e-4)
    assert math.isclose(m["latency"]["mean"], 1.0, abs_tol=0.11)
    assert m["by_event"]["microsleep"]["tp"] == 1 and m["by_event"]["microsleep"]["fn"] == 0
    assert m["by_event"]["drowsy"]["tp"] == 1 and m["by_event"]["drowsy"]["fn"] == 0
    assert m["by_event"]["yawn"]["tp"] == 0 and m["by_event"]["yawn"]["fn"] == 1
    assert len(match.tp_pairs) == 2


def test_log_format_consistency() -> None:
    assert LOG_COLUMNS[:10] == [
        "t", "face", "eyes_closed", "mouth_open", "eye_score",
        "level", "perclos", "closed_s", "yawns", "reasons",
    ]
    assert LOG_COLUMNS[10:12] == ["pitch", "yaw"]
    assert LOG_COLUMNS[12:] == ["slow_blinks", "blink_dur_mean", "occlusion", "score"]
    obs1 = Observation(1.5, True, True, False, 0.1234, head_pitch=12.5, head_yaw=-4.25)
    st1 = State(Level.DANGER, ["EYES_CLOSED", "PERCLOS"], 2.1, 0.35, 12.0, 1, False, 0.0)
    r1 = format_log_row(1.5, obs1, st1)
    assert r1[2] == 1 and r1[3] == 0 and r1[9] == "EYES_CLOSED|PERCLOS"
    assert r1[10] == "12.50" and r1[11] == "-4.25"

    obs2 = Observation(2.0, False, None, None, None)
    st2 = State(Level.OK, [], 0.0, None, None, 0, False, 0.5)
    r2 = format_log_row(2.0, obs2, st2)
    assert r2[1] == 0 and r2[2] == "" and r2[3] == "" and r2[9] == "" and r2[10] == "" and r2[11] == ""


def test_reports_sweep_and_compare() -> None:
    log_path = ROOT / "tests" / "fixtures" / "log_example.csv"
    labels_path = ROOT / "tests" / "fixtures" / "labels_example.csv"
    rows = load_log_csv(log_path)
    labels = load_labels_csv(labels_path)
    match, m = evaluate_log(rows, labels)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        json_p = tmp_dir / "report.json"
        html_p = tmp_dir / "report.html"
        sweep_p = tmp_dir / "sweep.csv"

        write_json_report(match, m, json_p)
        write_html_report(match, m, html_p)
        assert json_p.exists() and json_p.stat().st_size > 0
        html_text = html_p.read_text(encoding="utf-8")
        assert "<svg" in html_text
        assert "http://" not in html_text and "https://" not in html_text

        small_grid = {
            "warn_closed_s": (0.8, 1.0),
            "danger_closed_s": (2.0,),
            "perclos_warn": (0.15,),
            "perclos_danger": (0.30,),
            "yawn_min_s": (1.5,),
        }
        sw = sweep_thresholds(rows, labels, grid=small_grid)
        assert len(sw) == 2
        write_sweep_csv(sw, sweep_p)
        assert sweep_p.exists()
        top = top_sweep_results(sw, max_fp_per_hour=100.0, top_k=5)
        assert len(top) == 2

        cmp_txt = format_compare_table("a.csv", m, "b.csv", m)
        assert "a.csv" in cmp_txt and "b.csv" in cmp_txt


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("PASS", fn.__name__)
    print(f"{len(fns)} test OK")
