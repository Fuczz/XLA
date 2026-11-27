"""Đo hiệu năng từng chặng (capture, preprocess, infer, postprocess, monitor, draw) với chi phí = 0 khi tắt."""
from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional


def _percentile(vals: List[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    pos = (len(s) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return float(s[lo] + (s[hi] - s[lo]) * (pos - lo))


def read_system_stats() -> Dict[str, Optional[float]]:
    """Đọc CPU%, RAM (MB) qua psutil tùy chọn và nhiệt độ Linux (nếu có)."""
    cpu_pct: Optional[float] = None
    ram_mb: Optional[float] = None
    temp_c: Optional[float] = None
    try:
        import psutil  # lazy import
        proc = psutil.Process()
        cpu_pct = float(psutil.cpu_percent(interval=None))
        ram_mb = round(proc.memory_info().rss / (1024.0 * 1024.0), 1)
        if hasattr(psutil, "sensors_temperatures"):
            temps = psutil.sensors_temperatures() or {}
            for entries in temps.values():
                if entries:
                    temp_c = float(entries[0].current)
                    break
    except Exception:
        pass

    if temp_c is None:
        tz = Path("/sys/class/thermal/thermal_zone0/temp")
        if tz.exists():
            try:
                temp_c = round(float(tz.read_text(encoding="utf-8").strip()) / 1000.0, 1)
            except Exception:
                pass
    return {"cpu_pct": cpu_pct, "ram_mb": ram_mb, "temp_c": temp_c}


class StageProfiler:
    """Đo thời gian thực thi từng chặng; khi `enabled=False` hoàn toàn không phát sinh chi phí."""

    def __init__(self, enabled: bool = False, clock_fn: Callable[[], float] = time.perf_counter):
        self.enabled = bool(enabled)
        self._clock = clock_fn
        self._stages: Dict[str, List[float]] = defaultdict(list)
        self._frame_times: List[float] = []
        self._start_t: Optional[float] = None
        self._end_t: Optional[float] = None

    def measure(self, stage: str):
        if not self.enabled:
            return nullcontext()
        return self._measure_ctx(stage)

    @contextmanager
    def _measure_ctx(self, stage: str) -> Iterator[None]:
        t0 = self._clock()
        try:
            yield
        finally:
            dt_ms = (self._clock() - t0) * 1000.0
            self._stages[stage].append(dt_ms)

    def tick_frame(self) -> None:
        if not self.enabled:
            return
        now = self._clock()
        if self._start_t is None:
            self._start_t = now
        self._end_t = now
        self._frame_times.append(now)

    def summary(self) -> Dict[str, Any]:
        frames = len(self._frame_times)
        elapsed = 0.0 if (self._start_t is None or self._end_t is None) else max(0.0, self._end_t - self._start_t)
        fps = (frames - 1) / elapsed if (frames >= 2 and elapsed > 0.0) else 0.0
        stages_out: Dict[str, Dict[str, float]] = {}
        for name, vals in sorted(self._stages.items()):
            stages_out[name] = {
                "count": len(vals),
                "mean_ms": round(sum(vals) / len(vals), 3),
                "p50_ms": round(_percentile(vals, 0.50), 3),
                "p95_ms": round(_percentile(vals, 0.95), 3),
                "p99_ms": round(_percentile(vals, 0.99), 3),
            }
        return {
            "frames": frames,
            "elapsed_s": round(elapsed, 3),
            "fps": round(fps, 2),
            "stages": stages_out,
            "system": read_system_stats() if self.enabled else {},
        }

    def save_json(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.summary(), ensure_ascii=False, indent=2), encoding="utf-8")
        return p

    def format_summary(self) -> str:
        s = self.summary()
        lines = [f"=== PROFILER: {s['frames']} frames | {s['fps']:.1f} FPS ==="]
        for name, st in s["stages"].items():
            lines.append(
                f"  {name:<12}: p50={st['p50_ms']:6.2f}ms  p95={st['p95_ms']:6.2f}ms  p99={st['p99_ms']:6.2f}ms"
            )
        return "\n".join(lines)
