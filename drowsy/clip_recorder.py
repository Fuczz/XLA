"""Ghi clip sự kiện DANGER (trước/sau sự kiện) ở luồng nền, bắt buộc bật tường minh + đồng ý."""
from __future__ import annotations

import json
import sys
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .config import ClipCfg
from .detectors.base import Box, Observation
from .monitor import Level, State


def blur_face_region(frame: np.ndarray, face_box: Optional[Box], pad: int = 12, ksize: int = 31) -> np.ndarray:
    """Chỉ làm mờ vùng khuôn mặt để bảo vệ danh tính; giữ nguyên phần nền xung quanh."""
    out = frame.copy()
    if face_box is None:
        return out
    h, w = out.shape[:2]
    x1 = max(0, face_box.x1 - pad)
    y1 = max(0, face_box.y1 - pad)
    x2 = min(w, face_box.x2 + pad)
    y2 = min(h, face_box.y2 + pad)
    if x2 <= x1 or y2 <= y1:
        return out
    k = ksize if ksize % 2 == 1 else ksize + 1
    out[y1:y2, x1:x2] = cv2.GaussianBlur(out[y1:y2, x1:x2], (k, k), 0)
    return out


def cleanup_old_clips(
    out_dir: str | Path,
    retention_days: int = 7,
    max_gb: float = 1.0,
    now_ts: Optional[float] = None,
) -> List[Path]:
    """Dọn clip quá hạn `retention_days` và vượt quá giới hạn dung lượng `max_gb` (cũ nhất xóa trước)."""
    root = Path(out_dir)
    if not root.exists():
        return []
    now = time.time() if now_ts is None else now_ts
    removed: List[Path] = []
    cutoff = now - max(0, retention_days) * 86400.0

    mp4s = sorted(root.rglob("*.mp4"), key=lambda p: p.stat().st_mtime)
    kept: List[Path] = []
    for mp4 in mp4s:
        if retention_days > 0 and mp4.stat().st_mtime < cutoff:
            _remove_clip_and_sidecar(mp4, removed)
        else:
            kept.append(mp4)

    max_bytes = max(0.0, max_gb) * (1024.0 ** 3)
    total_bytes = sum(p.stat().st_size for p in kept if p.exists())
    for mp4 in kept:
        if total_bytes <= max_bytes:
            break
        if mp4.exists():
            total_bytes -= mp4.stat().st_size
            _remove_clip_and_sidecar(mp4, removed)
    return removed


def _remove_clip_and_sidecar(mp4: Path, removed: List[Path]) -> None:
    sidecar = mp4.with_suffix(".json")
    for p in (mp4, sidecar):
        if p.exists():
            try:
                p.unlink()
                removed.append(p)
            except Exception:
                pass


def _default_write_clip(
    mp4_path: Path,
    json_path: Path,
    frames: Sequence[np.ndarray],
    meta: Dict[str, Any],
    fps: float,
) -> None:
    mp4_path.parent.mkdir(parents=True, exist_ok=True)
    if not frames:
        return
    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(str(mp4_path), fourcc, max(1.0, fps), (w, h))
    try:
        if not vw.isOpened():
            raise RuntimeError(f"Không mở được VideoWriter cho {mp4_path}")
        for f in frames:
            vw.write(f)
    finally:
        vw.release()
    json_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


class ClipRecorder:
    """Bộ đệm vòng lưu `pre_s` giây trước DANGER + `post_s` giây sau DANGER ở luồng nền.

    BẮT BUỘC cả `cfg.enabled=True` VÀ `consent=True` mới hoạt động; thiếu 1 trong 2 sẽ im lặng không ghi gì.
    """

    def __init__(
        self,
        cfg: ClipCfg,
        consent: bool = False,
        session_name: Optional[str] = None,
        config_hash: str = "",
        writer_fn: Optional[Callable[[Path, Path, Sequence[np.ndarray], Dict[str, Any], float], None]] = None,
        async_write: bool = True,
    ):
        self.cfg = cfg
        self.active = bool(cfg.enabled and consent)
        self.session_name = session_name or f"sess_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.config_hash = config_hash
        self._writer_fn = writer_fn or _default_write_clip
        self._async_write = async_write

        self._ring: Deque[Tuple[float, np.ndarray, int]] = deque()
        self._ring_bytes = 0
        self._last_trigger_t: float = -1e9
        self._pending: Optional[Dict[str, Any]] = None
        self.errors: List[str] = []
        self.saved_clips: List[Path] = []

        if self.active:
            out_path = (Path(cfg.out_dir) / self.session_name).resolve()
            print(f"[CLIPS] Đang bật ghi clip sự kiện DANGER tại: {out_path} (blur_face={cfg.blur_face})")
            cleanup_old_clips(cfg.out_dir, cfg.retention_days, cfg.max_gb)

    def update(self, frame_bgr: np.ndarray, obs: Observation, state: State, t: float) -> Optional[Path]:
        """Nạp 1 khung hình vào bộ đệm vòng và kích hoạt/hoàn tất ghi clip khi có DANGER."""
        if not self.active:
            return None

        img = frame_bgr
        if self.cfg.blur_face:
            face_box = next((b for b in obs.boxes if b.label == "face"), None)
            img = blur_face_region(frame_bgr, face_box)
        else:
            img = frame_bgr.copy()

        nbytes = int(img.nbytes)
        self._ring.append((t, img, nbytes))
        self._ring_bytes += nbytes

        # Giữ tối đa pre_s giây và không vượt max_buffer_mb
        max_bytes = int(self.cfg.max_buffer_mb * 1024 * 1024)
        while self._ring and (t - self._ring[0][0] > self.cfg.pre_s or self._ring_bytes > max_bytes):
            _, _, nb = self._ring.popleft()
            self._ring_bytes -= nb

        # Kích hoạt ghi mới khi vào DANGER và qua cooldown
        if (
            self._pending is None
            and state.level == Level.DANGER
            and (t - self._last_trigger_t) >= self.cfg.clip_cooldown_s
        ):
            self._last_trigger_t = t
            self._pending = {
                "trigger_t": t,
                "end_t": t + self.cfg.post_s,
                "frames": [f for _, f, _ in self._ring],
                "reasons": list(state.reasons),
                "meta": {
                    "trigger_t": round(t, 3),
                    "level": state.level.name,
                    "reasons": list(state.reasons),
                    "score": state.score,
                    "closed_s": round(state.closed_s, 2),
                    "config_hash": self.config_hash,
                },
            }
            return None

        # Đang thu giai đoạn post_s
        if self._pending is not None:
            self._pending["frames"].append(img)
            if t >= self._pending["end_t"]:
                return self._flush_pending()
        return None

    def _flush_pending(self) -> Optional[Path]:
        if self._pending is None:
            return None
        pend = self._pending
        self._pending = None

        reason_tag = "_".join(pend["reasons"])[:32] or "DANGER"
        safe_tag = "".join(c if (c.isalnum() or c in "-_") else "_" for c in reason_tag)
        ts_str = f"{pend['trigger_t']:.1f}s".replace(".", "_")
        base_dir = Path(self.cfg.out_dir) / self.session_name
        mp4_p = base_dir / f"{ts_str}_{safe_tag}.mp4"
        json_p = mp4_p.with_suffix(".json")
        frames = pend["frames"]
        meta = pend["meta"]

        def _worker() -> None:
            try:
                self._writer_fn(mp4_p, json_p, frames, meta, self.cfg.fps)
                self.saved_clips.append(mp4_p)
            except Exception as exc:
                msg = f"Lỗi ghi clip {mp4_p.name}: {exc}"
                self.errors.append(msg)
                print(f"[cảnh báo] {msg}", file=sys.stderr)

        if self._async_write:
            threading.Thread(target=_worker, daemon=True).start()
        else:
            _worker()
        return mp4_p
