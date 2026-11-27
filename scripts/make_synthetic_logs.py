"""Sinh bộ log và nhãn tổng hợp xác định (seed cố định) cho kiểm thử hồi quy (regression).

Chạy:
    python scripts/make_synthetic_logs.py
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Callable, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from drowsy.app import LOG_COLUMNS, format_log_row
from drowsy.config import TemporalCfg
from drowsy.detectors.base import Observation
from drowsy.monitor import DrowsinessMonitor

FPS = 10


def _write_scenario(
    out_dir: Path,
    name: str,
    seconds: float,
    obs_fn: Callable[[float], Observation],
    labels: Sequence[Tuple[float, float, str]],
) -> Tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    log_p = out_dir / f"{name}_log.csv"
    lbl_p = out_dir / f"{name}_labels.csv"

    mon = DrowsinessMonitor(TemporalCfg())
    with open(log_p, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(LOG_COLUMNS)
        for i in range(int(seconds * FPS) + 1):
            t = round(i / FPS, 3)
            obs = obs_fn(t)
            st = mon.update(obs)
            w.writerow(format_log_row(t, obs, st))

    with open(lbl_p, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["start_s", "end_s", "event"])
        for s, e, ev in labels:
            w.writerow([f"{s:.1f}", f"{e:.1f}", ev])

    return log_p, lbl_p


def generate_all(out_dir: str | Path = ROOT / "tests" / "regression" / "data") -> List[str]:
    """Sinh 5 kịch bản regression xác định và trả về danh sách tên kịch bản."""
    base = Path(out_dir)
    names: List[str] = []

    # 1. Chớp mắt bình thường (0.2s mỗi 4s) -> không có nhãn, không được báo nhầm
    _write_scenario(
        base, "normal_blinks", 60.0,
        lambda t: Observation(t, True, (t % 4.0) < 0.2, False, 0.15 if (t % 4.0) < 0.2 else 0.28),
        labels=[],
    )
    names.append("normal_blinks")

    # 2. Nhắm mắt dài (microsleep 10..13s và drowsy 30..32.8s)
    _write_scenario(
        base, "long_closure", 50.0,
        lambda t: Observation(
            t, True, (10.0 <= t < 13.0) or (30.0 <= t < 32.8), False,
            0.13 if ((10.0 <= t < 13.0) or (30.0 <= t < 32.8)) else 0.28,
        ),
        labels=[(10.0, 13.0, "microsleep"), (30.0, 32.8, "drowsy")],
    )
    names.append("long_closure")

    # 3. Nói chuyện (0.4s lặp lại, không báo) + 2 lần ngáp thật (25..27.5s, 32..34.5s)
    _write_scenario(
        base, "yawns_and_talking", 45.0,
        lambda t: Observation(
            t, True, False,
            ((t < 15.0) and ((t % 1.2) < 0.4)) or (25.0 <= t < 27.5) or (32.0 <= t < 34.5),
            0.28,
        ),
        labels=[(25.0, 34.5, "yawn")],
    )
    names.append("yawns_and_talking")

    # 4. Gật gù (cúi đầu 8..12.5s) và nhìn ngang (25..30s)
    _write_scenario(
        base, "head_nod_and_distract", 40.0,
        lambda t: Observation(
            t, True, False, False, 0.28,
            head_pitch=26.0 if (8.0 <= t < 12.5) else 0.0,
            head_yaw=42.0 if (25.0 <= t < 30.0) else 0.0,
        ),
        labels=[(8.0, 12.5, "nod"), (25.0, 30.0, "distract")],
    )
    names.append("head_nod_and_distract")

    # 5. Mất mặt / ánh sáng tối (15..21s)
    _write_scenario(
        base, "no_face_dark", 35.0,
        lambda t: Observation(
            t, not (15.0 <= t < 21.0),
            None if (15.0 <= t < 21.0) else False,
            None if (15.0 <= t < 21.0) else False,
            None if (15.0 <= t < 21.0) else 0.28,
            frame_brightness=8.0 if (15.0 <= t < 21.0) else 130.0,
            frame_contrast=3.0 if (15.0 <= t < 21.0) else 45.0,
        ),
        labels=[(15.0, 21.0, "drowsy")],
    )
    names.append("no_face_dark")

    return names


if __name__ == "__main__":
    done = generate_all()
    print(f"Đã sinh {len(done)} kịch bản regression trong tests/regression/data/: {', '.join(done)}")
