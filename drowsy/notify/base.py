"""Lớp cơ sở Notifier (hàng đợi không chặn, retry/backoff) và NotifyManager (lọc mức, dedupe, rate limit)."""
from __future__ import annotations

import json
import queue
import sys
import threading
import time
from abc import ABC, abstractmethod
from collections import deque
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence

from ..config import NotifyCfg
from ..monitor import Level, State


def redact_secrets(text: str, secrets: Sequence[str] = ()) -> str:
    """Ẩn toàn bộ token/mật khẩu khỏi chuỗi log/lỗi."""
    out = text
    for sec in secrets:
        if sec and len(sec) >= 4:
            out = out.replace(sec, "***REDACTED***")
    return out


class Notifier(ABC):
    """Kênh thông báo chạy trên luồng nền với hàng đợi không chặn và retry/backoff."""

    name: str = "base"

    def __init__(
        self,
        timeout_s: float = 5.0,
        max_retries: int = 2,
        backoff_base_s: float = 0.5,
        queue_size: int = 32,
        sleep_fn: Optional[Callable[[float], None]] = None,
    ):
        self.timeout_s = float(timeout_s)
        self.max_retries = max(0, int(max_retries))
        self.backoff_base_s = float(backoff_base_s)
        self._sleep = sleep_fn or time.sleep
        self._q: queue.Queue = queue.Queue(maxsize=queue_size)
        self._stop = threading.Event()
        self.logs: List[str] = []
        self._secrets: List[str] = []
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    @abstractmethod
    def _deliver(self, event: Dict[str, Any]) -> None: ...

    def send(self, event: Dict[str, Any]) -> bool:
        """Đẩy sự kiện vào hàng đợi (KHÔNG chặn vòng chính, KHÔNG ném ngoại lệ)."""
        try:
            self._q.put_nowait(dict(event))
            return True
        except queue.Full:
            self._log(f"[{self.name}] hàng đợi đầy, bỏ qua sự kiện.")
            return False

    def flush(self, timeout_s: float = 3.0) -> None:
        """Đợi hàng đợi xử lý xong (chủ yếu dùng trong unit test)."""
        end = time.monotonic() + timeout_s
        while not self._q.empty() and time.monotonic() < end:
            time.sleep(0.01)
        try:
            self._q.join()
        except Exception:
            pass

    def close(self) -> None:
        self._stop.set()
        try:
            self._q.put_nowait(None)
        except queue.Full:
            pass

    def _log(self, msg: str) -> None:
        safe = redact_secrets(msg, self._secrets)
        self.logs.append(safe)
        print(safe, file=sys.stderr)

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                item = self._q.get(timeout=0.2)
            except queue.Empty:
                continue
            if item is None:
                self._q.task_done()
                break
            try:
                self._deliver_with_retry(item)
            finally:
                self._q.task_done()

    def _deliver_with_retry(self, event: Dict[str, Any]) -> None:
        for attempt in range(self.max_retries + 1):
            try:
                self._deliver(event)
                return
            except Exception as exc:
                self._log(f"[{self.name}] lỗi gửi lần {attempt + 1}/{self.max_retries + 1}: {exc}")
                if attempt < self.max_retries:
                    self._sleep(self.backoff_base_s * (2 ** attempt))


class NotifyManager:
    """Điều phối gửi thông báo: lọc min_level, chống trùng dedupe_s, giới hạn max_per_hour, hỗ trợ dry_run."""

    def __init__(self, cfg: NotifyCfg, notifiers: Sequence[Notifier] = ()):
        self.cfg = cfg
        self.notifiers: List[Notifier] = list(notifiers)
        self._last_sent_key: Dict[str, float] = {}
        self._sent_times: Deque[float] = deque()
        self.dry_run_payloads: List[Dict[str, Any]] = []

    def build_payload(self, t: float, state: State) -> Dict[str, Any]:
        """Tạo payload tối giản (KHÔNG kèm ảnh/clip/thông tin cá nhân/bí mật)."""
        payload: Dict[str, Any] = {
            "t": round(float(t), 3),
            "level": state.level.name,
            "reasons": list(state.reasons),
            "score": round(float(state.score), 1),
        }
        if self.cfg.device_id:
            payload["device_id"] = self.cfg.device_id
        return payload

    def notify(self, t: float, state: State, now: Optional[float] = None) -> bool:
        """Kiểm tra điều kiện và đẩy payload tới các kênh đã bật (hoặc in dry-run)."""
        if not self.cfg.enabled and not self.cfg.dry_run:
            return False

        min_lv = Level.DANGER if self.cfg.min_level.upper() == "DANGER" else Level.WARNING
        if state.level < min_lv:
            return False

        ts = t if now is None else now
        # Giới hạn max_per_hour
        while self._sent_times and (ts - self._sent_times[0]) > 3600.0:
            self._sent_times.popleft()
        if len(self._sent_times) >= self.cfg.max_per_hour:
            return False

        # Chống trùng lặp trong dedupe_s
        key = f"{state.level.name}:{'|'.join(sorted(state.reasons))}"
        last_t = self._last_sent_key.get(key, -1e9)
        if (ts - last_t) < self.cfg.dedupe_s:
            return False

        self._last_sent_key[key] = ts
        self._sent_times.append(ts)
        payload = self.build_payload(t, state)

        if self.cfg.dry_run:
            self.dry_run_payloads.append(payload)
            print("[NOTIFY DRY-RUN]", json.dumps(payload, ensure_ascii=False))
            return True

        sent_any = False
        for n in self.notifiers:
            if n.send(payload):
                sent_any = True
        return sent_any

    def close(self) -> None:
        for n in self.notifiers:
            n.close()
