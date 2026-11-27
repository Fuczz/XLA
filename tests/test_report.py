"""Kiểm thử báo cáo chuyến đi (drowsy/report.py).

Chạy:
    python tests/test_report.py
"""
from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from drowsy.monitor import Level, State
from drowsy.report import (
    TripReportRecorder,
    list_reports,
    load_report_json,
    render_report_html,
    save_report_html,
)


def test_trip_report_summary_and_html() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        rdir = Path(tmp)
        rec = TripReportRecorder(session_name="trip_test", reports_dir=rdir, perclos_sample_s=5.0, bucket_s=60.0)

        # 0..10s OK, 10..20s WARNING (EYES_CLOSED), 20..25s DANGER (EYES_CLOSED), 25..40s OK
        for t in range(41):
            if 10 <= t < 20:
                st = State(Level.WARNING, ["EYES_CLOSED"], 1.2, 0.18)
            elif 20 <= t < 25:
                st = State(Level.DANGER, ["EYES_CLOSED"], 2.5, 0.35)
            else:
                st = State(Level.OK, [], 0.0, 0.05)
            rec.update(float(t), st)

        summary = rec.summarize()
        assert math.isclose(summary["duration_s"], 40.0)
        assert summary["counts"]["WARNING"] == 1
        assert summary["counts"]["DANGER"] == 1
        assert math.isclose(summary["level_durations_s"]["OK"], 25.0)
        assert math.isclose(summary["level_durations_s"]["WARNING"], 10.0)
        assert math.isclose(summary["level_durations_s"]["DANGER"], 5.0)
        assert summary["peak_window"]["count"] == 2
        assert len(summary["perclos_series"]) >= 8

        jp = rec.save_json()
        assert jp.exists()
        assert len(list_reports(rdir)) == 1
        loaded = load_report_json(jp)
        assert loaded["session"] == "trip_test"

        html_doc = render_report_html(loaded)
        assert len(html_doc) > 200
        assert "<svg" in html_doc
        assert "http://" not in html_doc and "https://" not in html_doc

        hp = save_report_html(loaded, rdir / "trip_test.html")
        assert hp.exists()


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("PASS", fn.__name__)
    print(f"{len(fns)} test OK")
