"""Kiểm thử các hàm thuần của dashboard/streamlit_app.py (không cần chạy server Streamlit).

Nếu chưa cài streamlit trong môi trường hiện tại, kiểm tra các hàm thuần xong sẽ in SKIP: và thoát mã 0.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dashboard.streamlit_app import HistoryBuffer, banner_info, format_metrics_dict
from drowsy.detectors.base import Observation
from drowsy.monitor import Level, State
from drowsy.session import FrameResult


def test_dashboard_pure_helpers() -> None:
    buf = HistoryBuffer(maxlen=3)
    frame = np.zeros((10, 10, 3), dtype=np.uint8)
    for i in range(5):
        obs = Observation(float(i), True, False, False, 0.25, 0.2, [], head_pitch=5.0 + i)
        st = State(Level.OK, [], 0.0, 0.10, 14.0, 0, False, 0.0, 0, 0.0, 0.0)
        res = FrameResult(frame, obs, st, 25.0, float(i))
        buf.append(res)
    chart = buf.as_chart_dict()
    assert len(chart["EAR"]) == 3
    assert chart["PERCLOS (%)"][-1] == 10.0

    col_ok, txt_ok = banner_info(State(Level.OK))
    col_d, txt_d = banner_info(State(Level.DANGER, ["EYES_CLOSED"]))
    col_f, txt_f = banner_info(State(Level.OK), fault_reason="SYSTEM FAULT: NO_FRAME")
    assert col_ok != col_d and col_f != col_d
    assert "NGUY HIỂM" in txt_d and "LỖI HỆ THỐNG" in txt_f

    metrics = format_metrics_dict(res)
    assert metrics["PERCLOS"] == "10%" and metrics["FPS"] == "25.0"


if __name__ == "__main__":
    test_dashboard_pure_helpers()
    print("PASS test_dashboard_pure_helpers")
    try:
        import streamlit  # noqa: F401
        print("PASS test_streamlit_installed")
    except ImportError:
        print("SKIP: chưa cài streamlit (cài bằng `pip install -r requirements-dashboard.txt`)")
