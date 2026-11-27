"""Đo hiệu năng (FPS, độ trễ p50/p95, RAM) các backend khả dụng trên video hoặc khung giả lập.

Ví dụ:
    python scripts/benchmark.py --frames 100 --min-fps 15 --out bench.csv
    python scripts/benchmark.py --video clip.mp4 --frames 200 --min-fps 15
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from drowsy.config import Config, load_config
from drowsy.profiler import StageProfiler, read_system_stats
from drowsy.session import build_detector


def _load_frames(video_path: Optional[str], n_frames: int, w: int = 640, h: int = 480) -> List[np.ndarray]:
    frames: List[np.ndarray] = []
    if video_path:
        cap = cv2.VideoCapture(video_path)
        while len(frames) < n_frames:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(f)
        cap.release()
    if not frames:
        rng = np.random.default_rng(0)
        base = rng.integers(40, 200, size=(h, w, 3), dtype=np.uint8)
        frames = [base for _ in range(n_frames)]
    return frames


def benchmark_backend(backend: str, frames: Sequence[np.ndarray], cfg: Config) -> Optional[Dict[str, Any]]:
    c = load_config(None)
    c.backend = backend
    c.yolo = cfg.yolo
    c.onnx = cfg.onnx
    c.mediapipe = cfg.mediapipe
    try:
        det = build_detector(c)
    except Exception as exc:
        print(f"[SKIP] backend={backend}: {exc}")
        return None

    prof = StageProfiler(enabled=True)
    try:
        # Warmup 3 khung
        for f in frames[: min(3, len(frames))]:
            det.detect(f, 0.0)
        for i, f in enumerate(frames):
            prof.tick_frame()
            with prof.measure("infer"):
                det.detect(f, i * 0.033)
    finally:
        det.close()

    s = prof.summary()
    st = s["stages"].get("infer", {})
    sys_s = read_system_stats()
    return {
        "backend": backend,
        "frames": len(frames),
        "fps": s["fps"],
        "p50_ms": st.get("p50_ms", 0.0),
        "p95_ms": st.get("p95_ms", 0.0),
        "ram_mb": sys_s.get("ram_mb"),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Benchmark FPS / độ trễ / RAM cho các backend")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--video", help="Đường dẫn video kiểm thử (bỏ trống sẽ dùng khung giả lập)")
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--backends", nargs="+", default=["mediapipe", "yolo", "onnx"])
    ap.add_argument("--min-fps", type=float, default=0.0, help="Thoát mã 1 nếu không backend nào đạt >= min-fps")
    ap.add_argument("--out", help="Xuất bảng kết quả ra CSV")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    frames = _load_frames(args.video, args.frames, cfg.frame_width, cfg.frame_height)

    results: List[Dict[str, Any]] = []
    for b in args.backends:
        r = benchmark_backend(b, frames, cfg)
        if r is not None:
            results.append(r)

    if not results:
        print("Không có backend nào khả dụng để benchmark.", file=sys.stderr)
        return 1

    print(f"\n{'Backend':<12} {'Frames':>6} {'FPS':>8} {'p50(ms)':>9} {'p95(ms)':>9} {'RAM(MB)':>9}")
    print("-" * 58)
    for r in results:
        ram = "n/a" if r["ram_mb"] is None else f"{r['ram_mb']:.1f}"
        print(f"{r['backend']:<12} {r['frames']:>6} {r['fps']:>8.1f} {r['p50_ms']:>9.2f} {r['p95_ms']:>9.2f} {ram:>9}")

    if args.out:
        with open(args.out, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["backend", "frames", "fps", "p50_ms", "p95_ms", "ram_mb"])
            w.writeheader()
            w.writerows(results)
        print(f"Đã ghi CSV benchmark: {args.out}")

    if args.min_fps > 0 and max(r["fps"] for r in results) < args.min_fps:
        print(f"[FAIL] Không backend nào đạt >= {args.min_fps} FPS.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
