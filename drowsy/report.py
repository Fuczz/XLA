"""Ghi và tổng hợp báo cáo chuyến đi (chỉ lưu số liệu, KHÔNG lưu ảnh/video)."""
from __future__ import annotations

import html
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .monitor import Level, State

REPORTS_DIR = Path("reports")


class TripReportRecorder:
    """Thu thập số liệu sự kiện trong một phiên chạy để xuất JSON và HTML tự chứa."""

    def __init__(
        self,
        session_name: Optional[str] = None,
        reports_dir: str | Path = REPORTS_DIR,
        perclos_sample_s: float = 5.0,
        bucket_s: float = 300.0,
    ):
        self.session_name = session_name or f"trip_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.reports_dir = Path(reports_dir)
        self.perclos_sample_s = float(perclos_sample_s)
        self.bucket_s = float(bucket_s)
        self.created_at = datetime.now().isoformat(timespec="seconds")

        self._start_t: Optional[float] = None
        self._last_t: Optional[float] = None
        self._prev_level: Level = Level.OK
        self._last_perclos_sample_t: Optional[float] = None

        self.level_durations_s: Dict[str, float] = {"OK": 0.0, "WARNING": 0.0, "DANGER": 0.0}
        self.counts: Dict[str, int] = {"WARNING": 0, "DANGER": 0}
        self.events: List[Dict[str, Any]] = []
        self.perclos_series: List[Dict[str, Any]] = []
        self.max_score: float = 0.0

    def update(self, t: float, state: State) -> None:
        """Cập nhật báo cáo từ một State tại thời điểm t (giây)."""
        self.max_score = max(self.max_score, float(state.score))
        if self._start_t is None:
            self._start_t = t
            self._last_t = t
        else:
            dt = max(0.0, t - self._last_t)
            self.level_durations_s[self._prev_level.name] += dt
            self._last_t = t

        # Ghi sự kiện khi chuyển mức sang WARNING/DANGER (hoặc nâng mức)
        if state.level != self._prev_level and state.level >= Level.WARNING:
            self.counts[state.level.name] += 1
            self.events.append({
                "t": round(t - self._start_t, 3),
                "level": state.level.name,
                "reasons": list(state.reasons),
            })
        self._prev_level = state.level

        # Lấy mẫu PERCLOS mỗi perclos_sample_s giây
        if state.perclos is not None:
            if self._last_perclos_sample_t is None or (t - self._last_perclos_sample_t) >= self.perclos_sample_s:
                self.perclos_series.append({
                    "t": round(t - self._start_t, 2),
                    "perclos": round(float(state.perclos), 4),
                })
                self._last_perclos_sample_t = t

    def summarize(self) -> Dict[str, Any]:
        """Tổng hợp báo cáo thành dict sẵn sàng ghi JSON hoặc dựng HTML."""
        duration_s = 0.0 if (self._start_t is None or self._last_t is None) else max(0.0, self._last_t - self._start_t)

        # Tìm khung thời gian (bucket_s giây) có nhiều cảnh báo nhất
        buckets: Dict[int, int] = defaultdict(int)
        for ev in self.events:
            idx = int(ev["t"] // self.bucket_s) if self.bucket_s > 0 else 0
            buckets[idx] += 1
        if buckets:
            peak_idx = max(sorted(buckets), key=lambda k: buckets[k])
            peak_window = {
                "start_s": round(peak_idx * self.bucket_s, 1),
                "end_s": round((peak_idx + 1) * self.bucket_s, 1),
                "count": buckets[peak_idx],
            }
        else:
            peak_window = None

        return {
            "session": self.session_name,
            "created_at": self.created_at,
            "duration_s": round(duration_s, 2),
            "counts": dict(self.counts),
            "level_durations_s": {k: round(v, 2) for k, v in self.level_durations_s.items()},
            "peak_window": peak_window,
            "max_score": round(self.max_score, 2),
            "events": list(self.events),
            "perclos_series": list(self.perclos_series),
        }

    def save_json(self, path: Optional[str | Path] = None) -> Path:
        """Lưu báo cáo ra file JSON trong reports/<session>.json."""
        target = Path(path) if path is not None else (self.reports_dir / f"{self.session_name}.json")
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "w", encoding="utf-8") as f:
            json.dump(self.summarize(), f, ensure_ascii=False, indent=2)
        return target


def load_report_json(path: str | Path) -> Dict[str, Any]:
    """Đọc file báo cáo JSON."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def list_reports(reports_dir: str | Path = REPORTS_DIR) -> List[Path]:
    """Liệt kê các file reports/*.json mới nhất trước."""
    base = Path(reports_dir)
    if not base.exists():
        return []
    return sorted(base.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)


def render_report_html(summary: Dict[str, Any]) -> str:
    """Sinh báo cáo chuyến đi dạng HTML tự chứa (không CDN) kèm biểu đồ SVG."""
    dur = max(float(summary.get("duration_s", 0.0)), 1.0)
    series: Sequence[Dict[str, Any]] = summary.get("perclos_series", [])
    svg_w, svg_h = 820, 180
    pad_l, pad_r, pad_t, pad_b = 50, 20, 20, 30
    plot_w = svg_w - pad_l - pad_r
    plot_h = svg_h - pad_t - pad_b

    svg_parts = [
        f'<svg viewBox="0 0 {svg_w} {svg_h}" width="100%" height="{svg_h}">',
        f'<rect x="{pad_l}" y="{pad_t}" width="{plot_w}" height="{plot_h}" fill="#f9fafb" stroke="#e5e7eb"/>',
    ]
    for pct in (0.0, 0.15, 0.30, 0.50, 1.0):
        y = pad_t + plot_h * (1.0 - pct)
        col = "#fca5a5" if pct == 0.30 else ("#fcd34d" if pct == 0.15 else "#e5e7eb")
        svg_parts.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{pad_l + plot_w}" y2="{y:.1f}" stroke="{col}" stroke-dasharray="3,3"/>')
        svg_parts.append(f'<text x="{pad_l - 6}" y="{y + 4:.1f}" text-anchor="end" font-size="11" fill="#4b5563">{int(pct * 100)}%</text>')

    if series:
        pts = []
        for item in series:
            tx = pad_l + min(1.0, max(0.0, float(item["t"]) / dur)) * plot_w
            py = pad_t + (1.0 - min(1.0, max(0.0, float(item["perclos"])))) * plot_h
            pts.append(f"{tx:.1f},{py:.1f}")
        svg_parts.append(f'<polyline fill="none" stroke="#2563eb" stroke-width="2" points="{" ".join(pts)}"/>')
    else:
        svg_parts.append(
            f'<text x="{pad_l + plot_w / 2:.1f}" y="{pad_t + plot_h / 2:.1f}" text-anchor="middle" font-size="13" fill="#6b7280">Chưa đủ mẫu PERCLOS</text>'
        )
    svg_parts.append("</svg>")

    counts = summary.get("counts", {})
    lv_dur = summary.get("level_durations_s", {})
    peak = summary.get("peak_window")
    peak_txt = f"{peak['start_s']:.0f}s - {peak['end_s']:.0f}s ({peak['count']} cảnh báo)" if peak else "Không có"

    ev_rows = "".join(
        f"<tr><td>{ev['t']:.1f}s</td><td>{html.escape(str(ev['level']))}</td>"
        f"<td>{html.escape(', '.join(ev.get('reasons', [])))}</td></tr>"
        for ev in summary.get("events", [])
    )
    ev_table = (
        f"<table><thead><tr><th>Thời điểm</th><th>Mức</th><th>Lý do</th></tr></thead><tbody>{ev_rows}</tbody></table>"
        if ev_rows else "<p>Không ghi nhận sự kiện cảnh báo nào trong chuyến đi.</p>"
    )

    return f"""<!doctype html>
<html lang="vi">
<head>
<meta charset="utf-8">
<title>Báo cáo chuyến đi - {html.escape(str(summary.get('session', '')))}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 24px; color: #111827; }}
  .cards {{ display: flex; flex-wrap: wrap; gap: 12px; margin: 16px 0; }}
  .card {{ border: 1px solid #e5e7eb; border-radius: 8px; padding: 12px 16px; min-width: 140px; background: #f9fafb; }}
  .card .k {{ font-size: 12px; color: #6b7280; }}
  .card .v {{ font-size: 18px; font-weight: 600; margin-top: 4px; }}
  table {{ border-collapse: collapse; width: 100%; max-width: 820px; margin-top: 12px; }}
  th, td {{ border: 1px solid #e5e7eb; padding: 8px 10px; text-align: left; font-size: 14px; }}
  th {{ background: #f3f4f6; }}
</style>
</head>
<body>
  <h1>Báo cáo chuyến đi: {html.escape(str(summary.get('session', '')))}</h1>
  <p>Tạo lúc: {html.escape(str(summary.get('created_at', '')))} | Tổng thời lượng: {summary.get('duration_s', 0)} giây</p>
  <div class="cards">
    <div class="card"><div class="k">Cảnh báo WARNING</div><div class="v">{counts.get('WARNING', 0)}</div></div>
    <div class="card"><div class="k">Cảnh báo DANGER</div><div class="v">{counts.get('DANGER', 0)}</div></div>
    <div class="card"><div class="k">Thời lượng OK / WARN / DANGER</div><div class="v">{lv_dur.get('OK', 0)}s / {lv_dur.get('WARNING', 0)}s / {lv_dur.get('DANGER', 0)}s</div></div>
    <div class="card"><div class="k">Khung giờ nhiều cảnh báo nhất</div><div class="v">{html.escape(peak_txt)}</div></div>
  </div>
  <h2>Diễn biến PERCLOS (mỗi 5 giây)</h2>
  {''.join(svg_parts)}
  <h2>Danh sách sự kiện cảnh báo</h2>
  {ev_table}
</body>
</html>
"""


def save_report_html(summary: Dict[str, Any], path: str | Path) -> Path:
    """Ghi báo cáo HTML tự chứa ra đĩa."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(render_report_html(summary), encoding="utf-8")
    return target
