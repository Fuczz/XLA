"""Kiểm thử hệ thống kênh thông báo (drowsy/notify/): hàng đợi, retry/backoff, dedupe, rate limit, bảo mật token.

Chạy:
    python tests/test_notify.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from drowsy.config import NotifyCfg
from drowsy.monitor import Level, State
from drowsy.notify import GpioNotifier, NotifyManager, TelegramNotifier, WebhookNotifier


def test_webhook_retry_backoff_non_blocking() -> None:
    attempts = []
    sleeps = []

    def flaky_transport(url: str, body: bytes, timeout: float) -> None:
        attempts.append((url, body))
        if len(attempts) < 2:
            raise ConnectionError("Mạng chập chờn giả lập")

    wh = WebhookNotifier(
        "http://localhost:9999/hook",
        max_retries=2, backoff_base_s=0.1,
        transport_fn=flaky_transport, sleep_fn=sleeps.append,
    )
    assert wh.send({"level": "DANGER", "reasons": ["EYES_CLOSED"]}) is True
    wh.flush(2.0)
    wh.close()
    assert len(attempts) == 2
    assert sleeps == [0.1]


def test_dedupe_rate_limit_and_dry_run() -> None:
    cfg = NotifyCfg(enabled=True, min_level="WARNING", dedupe_s=30.0, max_per_hour=2, dry_run=True, device_id="car01")
    mgr = NotifyManager(cfg)

    st_warn = State(Level.WARNING, ["YAWNING"], score=45.0)
    st_danger = State(Level.DANGER, ["EYES_CLOSED"], score=88.0)

    assert mgr.notify(10.0, st_warn) is True
    assert mgr.notify(20.0, st_warn) is False    # trùng trong dedupe_s=30s
    assert mgr.notify(25.0, st_danger) is True   # khác key -> gửi được (đạt 2/2 mỗi giờ)
    assert mgr.notify(100.0, st_danger) is False # vượt max_per_hour=2
    assert len(mgr.dry_run_payloads) == 2
    assert mgr.dry_run_payloads[0]["device_id"] == "car01"
    assert "image" not in mgr.dry_run_payloads[0]


def test_telegram_token_never_leaks_in_logs() -> None:
    secret_tok = "123456:SUPER_SECRET_BOT_TOKEN_XYZ"
    os.environ["DROWSY_TELEGRAM_TOKEN"] = secret_tok
    os.environ["DROWSY_TELEGRAM_CHAT_ID"] = "987654321"
    try:
        def failing_transport(url: str, body: bytes, timeout: float) -> None:
            raise RuntimeError(f"HTTP 500 at {url}")

        tg = TelegramNotifier(max_retries=0, transport_fn=failing_transport, sleep_fn=lambda _: None)
        tg.send({"level": "DANGER", "reasons": ["EYES_CLOSED"], "score": 90.0, "t": 12.0})
        tg.flush(2.0)
        tg.close()
        assert len(tg.logs) >= 1
        assert all(secret_tok not in line for line in tg.logs), tg.logs
        assert any("***REDACTED***" in line for line in tg.logs)
    finally:
        os.environ.pop("DROWSY_TELEGRAM_TOKEN", None)
        os.environ.pop("DROWSY_TELEGRAM_CHAT_ID", None)


def test_gpio_simulates_safely_without_pi() -> None:
    gp = GpioNotifier()
    gp.send({"level": "DANGER", "reasons": ["EYES_CLOSED"]})
    gp.flush(2.0)
    gp.close()
    assert len(gp.simulated_events) == 1


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("PASS", fn.__name__)
    print(f"{len(fns)} test OK")
