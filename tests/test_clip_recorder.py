"""Kiểm thử ghi clip sự kiện DANGER (drowsy/clip_recorder.py) bằng writer giả, không ghi mp4 thật.

Chạy:
    python tests/test_clip_recorder.py
"""
from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from drowsy.clip_recorder import ClipRecorder, blur_face_region, cleanup_old_clips
from drowsy.config import ClipCfg
from drowsy.detectors.base import Box, Observation
from drowsy.monitor import Level, State


def test_no_consent_never_records() -> None:
    written = []
    cfg = ClipCfg(enabled=True, pre_s=2.0, post_s=2.0)
    rec = ClipRecorder(cfg, consent=False, writer_fn=lambda *a: written.append(a), async_write=False)
    assert rec.active is False
    frame = np.zeros((40, 40, 3), dtype=np.uint8)
    for t in range(10):
        rec.update(frame, Observation(float(t), True, True, False), State(Level.DANGER, ["EYES_CLOSED"]), float(t))
    assert written == []


def test_ring_buffer_pre_post_and_cooldown() -> None:
    written = []
    cfg = ClipCfg(enabled=True, pre_s=2.0, post_s=2.0, clip_cooldown_s=10.0, blur_face=False)
    rec = ClipRecorder(cfg, consent=True, session_name="s1", writer_fn=lambda *a: written.append(a), async_write=False)

    frame = np.zeros((40, 40, 3), dtype=np.uint8)
    # 0..4s OK, 5s DANGER -> giữ pre_s=2s (3,4,5) + post_s=2s (6,7) -> xuất 1 clip tại t=7
    for t in range(12):
        st = State(Level.DANGER, ["EYES_CLOSED"]) if t in (5, 8) else State(Level.OK)
        rec.update(frame, Observation(float(t), True, False, False), st, float(t))

    # Tại t=8 vẫn trong cooldown 10s kể từ t=5 -> chỉ được xuất đúng 1 clip!
    assert len(written) == 1
    mp4_p, json_p, frames, meta, _ = written[0]
    assert mp4_p.suffix == ".mp4" and json_p.suffix == ".json"
    assert len(frames) >= 4
    assert meta["level"] == "DANGER" and "EYES_CLOSED" in meta["reasons"]


def test_blur_only_face_region() -> None:
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    # Đặt sọc sáng trong vùng mặt và góc ngoài nền
    frame[30:70, 30:70:2] = 250
    frame[5, 5] = [10, 20, 30]
    out = blur_face_region(frame, Box("face", 35, 35, 65, 65), pad=0, ksize=15)
    # Góc nền giữ nguyên chính xác
    assert tuple(out[5, 5]) == (10, 20, 30)
    # Vùng mặt bị làm mờ (giảm độ biến thiên)
    assert float(out[35:65, 35:65].std()) < float(frame[35:65, 35:65].std())


def test_cleanup_retention_and_size() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        old_mp4 = d / "old.mp4"
        old_json = d / "old.json"
        new_mp4 = d / "new.mp4"
        old_mp4.write_bytes(b"x" * 2048)
        old_json.write_text("{}", encoding="utf-8")
        new_mp4.write_bytes(b"y" * 2048)

        now = time.time()
        os.utime(old_mp4, (now - 10 * 86400, now - 10 * 86400))
        removed = cleanup_old_clips(d, retention_days=7, max_gb=1.0, now_ts=now)
        assert old_mp4 in removed and old_json in removed
        assert new_mp4.exists()

        # Giới hạn dung lượng 0 GB -> xóa nốt file mới
        removed2 = cleanup_old_clips(d, retention_days=30, max_gb=0.0, now_ts=now)
        assert new_mp4 in removed2


def test_writer_exception_does_not_crash() -> None:
    def broken_writer(*_args):
        raise OSError("Đĩa đầy giả lập")

    cfg = ClipCfg(enabled=True, pre_s=1.0, post_s=1.0, clip_cooldown_s=1.0)
    rec = ClipRecorder(cfg, consent=True, writer_fn=broken_writer, async_write=False)
    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    for t in (0.0, 1.0, 2.0):
        st = State(Level.DANGER, ["EYES_CLOSED"]) if t == 1.0 else State(Level.OK)
        rec.update(frame, Observation(t, True, True, False), st, t)
    assert len(rec.errors) == 1


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("PASS", fn.__name__)
    print(f"{len(fns)} test OK")
