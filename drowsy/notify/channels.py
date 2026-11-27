"""Các kênh thông báo cụ thể: Webhook (urllib), Telegram (env token), MQTT (tùy chọn), GPIO (tùy chọn)."""
from __future__ import annotations

import json
import os
import sys
import urllib.request
from typing import Any, Callable, Dict, List, Optional

from ..config import NotifyCfg
from .base import Notifier, NotifyManager


class WebhookNotifier(Notifier):
    """Đẩy JSON qua HTTP POST dùng thư viện chuẩn urllib."""

    name = "webhook"

    def __init__(
        self,
        url: str,
        timeout_s: float = 5.0,
        max_retries: int = 2,
        backoff_base_s: float = 0.5,
        transport_fn: Optional[Callable[[str, bytes, float], None]] = None,
        sleep_fn: Optional[Callable[[float], None]] = None,
    ):
        super().__init__(timeout_s=timeout_s, max_retries=max_retries, backoff_base_s=backoff_base_s, sleep_fn=sleep_fn)
        self.url = url
        self._transport = transport_fn

    def _deliver(self, event: Dict[str, Any]) -> None:
        body = json.dumps(event, ensure_ascii=False).encode("utf-8")
        if self._transport is not None:
            self._transport(self.url, body, self.timeout_s)
            return
        req = urllib.request.Request(
            self.url, data=body, headers={"Content-Type": "application/json"}, method="POST"
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s):
            pass


class TelegramNotifier(Notifier):
    """Gửi tin nhắn Telegram; token và chat_id CHỈ đọc từ biến môi trường, không lưu YAML."""

    name = "telegram"

    def __init__(
        self,
        timeout_s: float = 5.0,
        max_retries: int = 2,
        backoff_base_s: float = 0.5,
        transport_fn: Optional[Callable[[str, bytes, float], None]] = None,
        sleep_fn: Optional[Callable[[float], None]] = None,
    ):
        super().__init__(timeout_s=timeout_s, max_retries=max_retries, backoff_base_s=backoff_base_s, sleep_fn=sleep_fn)
        self._token = os.environ.get("DROWSY_TELEGRAM_TOKEN", "").strip()
        self._chat_id = os.environ.get("DROWSY_TELEGRAM_CHAT_ID", "").strip()
        if self._token:
            self._secrets.append(self._token)
        self._transport = transport_fn

    @property
    def configured(self) -> bool:
        return bool(self._token and self._chat_id)

    def _deliver(self, event: Dict[str, Any]) -> None:
        if not self.configured:
            raise RuntimeError("Thiếu biến môi trường DROWSY_TELEGRAM_TOKEN hoặc DROWSY_TELEGRAM_CHAT_ID")
        url = f"https://api.telegram.org/bot{self._token}/sendMessage"
        msg = (
            f"[{event.get('level')}] {', '.join(event.get('reasons', []))} "
            f"(score={event.get('score')}, t={event.get('t')}s)"
        )
        if event.get("device_id"):
            msg = f"[{event['device_id']}] " + msg
        body = json.dumps({"chat_id": self._chat_id, "text": msg}).encode("utf-8")
        if self._transport is not None:
            self._transport(url, body, self.timeout_s)
            return
        req = urllib.request.Request(
            url, data=body, headers={"Content-Type": "application/json"}, method="POST"
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s):
            pass


class MqttNotifier(Notifier):
    """Đẩy JSON lên MQTT broker (paho-mqtt tùy chọn, lazy import)."""

    name = "mqtt"

    def __init__(self, broker: str, port: int = 1883, topic: str = "drowsy/alerts", timeout_s: float = 5.0, max_retries: int = 1):
        super().__init__(timeout_s=timeout_s, max_retries=max_retries)
        self.broker = broker
        self.port = int(port)
        self.topic = topic

    def _deliver(self, event: Dict[str, Any]) -> None:
        try:
            import paho.mqtt.publish as publish  # lazy import
        except ImportError as exc:
            raise RuntimeError("Chưa cài paho-mqtt (cài bằng `pip install -r requirements-notify.txt`)") from exc
        publish.single(
            self.topic,
            payload=json.dumps(event, ensure_ascii=False),
            hostname=self.broker,
            port=self.port,
        )


class GpioNotifier(Notifier):
    """Bật LED/còi trên Raspberry Pi qua gpiozero (tùy chọn); tự mô phỏng trên PC thường."""

    name = "gpio"

    def __init__(self, led_pin: int = 17, buzzer_pin: int = 27):
        super().__init__(timeout_s=1.0, max_retries=0)
        self.led_pin = int(led_pin)
        self.buzzer_pin = int(buzzer_pin)
        self.simulated_events: List[Dict[str, Any]] = []
        self._led = None
        self._buzzer = None
        try:
            from gpiozero import Buzzer, LED  # lazy import
            self._led = LED(self.led_pin)
            self._buzzer = Buzzer(self.buzzer_pin)
        except Exception:
            # Không phải Raspberry Pi hoặc chưa cài gpiozero -> chế độ mô phỏng an toàn
            self._led = None
            self._buzzer = None

    def _deliver(self, event: Dict[str, Any]) -> None:
        if self._led is not None and self._buzzer is not None:
            is_danger = event.get("level") == "DANGER"
            self._led.blink(on_time=0.2, off_time=0.2, n=3 if is_danger else 1, background=True)
            self._buzzer.beep(on_time=0.2, off_time=0.2, n=3 if is_danger else 1, background=True)
        else:
            self.simulated_events.append(event)


def build_notify_manager(cfg: NotifyCfg) -> NotifyManager:
    """Khởi tạo NotifyManager với các kênh được bật trong NotifyCfg."""
    channels: List[Notifier] = []
    if cfg.enabled and not cfg.dry_run:
        webhook_url = cfg.webhook_url or os.environ.get("DROWSY_WEBHOOK_URL", "").strip()
        if webhook_url:
            channels.append(WebhookNotifier(webhook_url, timeout_s=cfg.timeout_s, max_retries=cfg.max_retries))
        if cfg.telegram_enabled:
            tg = TelegramNotifier(timeout_s=cfg.timeout_s, max_retries=cfg.max_retries)
            if tg.configured:
                channels.append(tg)
            else:
                print("[notify] Bỏ qua Telegram: thiếu biến môi trường DROWSY_TELEGRAM_TOKEN/CHAT_ID.", file=sys.stderr)
                tg.close()
        if cfg.mqtt_enabled and cfg.mqtt_broker:
            channels.append(MqttNotifier(cfg.mqtt_broker, cfg.mqtt_port, cfg.mqtt_topic, timeout_s=cfg.timeout_s, max_retries=cfg.max_retries))
        if cfg.gpio_enabled:
            channels.append(GpioNotifier(cfg.gpio_led_pin, cfg.gpio_buzzer_pin))
        if channels:
            print(f"[NOTIFY] Đang bật kênh thông báo: {', '.join(c.name for c in channels)}")
    return NotifyManager(cfg, notifiers=channels)
