"""Kiểm thử API FastAPI dịch vụ headless (drowsy/service.py).

Chạy:
    python tests/test_service_api.py
Nếu chưa cài fastapi/httpx -> kiểm tra các hàm thuần rồi in `SKIP:` và thoát mã 0.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from drowsy.config import Config
from drowsy.detectors.base import Observation
from drowsy.monitor import Level, State
from drowsy.service import PostRateLimiter, ServiceRuntime, create_app, safe_config_dict, verify_bearer_token
from drowsy.session import FrameResult


def test_pure_service_helpers() -> None:
    assert verify_bearer_token("Bearer abc123", "abc123") is True
    assert verify_bearer_token("Bearer wrong", "abc123") is False
    assert verify_bearer_token(None, "abc123") is False
    assert verify_bearer_token(None, "") is True

    cfg = Config()
    cfg.notify.webhook_url = "https://example.com/secret-hook"
    sc = safe_config_dict(cfg)
    assert sc["notify"]["webhook_url"] == "***CONFIGURED***"

    lim = PostRateLimiter(max_per_min=2)
    assert lim.allow(0.0) is True
    assert lim.allow(1.0) is True
    assert lim.allow(2.0) is False
    assert lim.allow(61.0) is True

    rt = ServiceRuntime(cfg)
    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    rt.update_from_result(
        FrameResult(frame, Observation(1.0, True, True, False), State(Level.DANGER, ["EYES_CLOSED"], 2.2, score=90.0), 20.0, 1.0),
        wall=10.0,
    )
    assert rt.state_dict()["level"] == "DANGER"
    assert len(rt.events_list()) == 1
    assert "drowsy_level 2" in rt.prometheus_metrics(now=10.5)


def test_fastapi_endpoints_with_testclient() -> None:
    try:
        from fastapi.testclient import TestClient
    except ImportError:
        print("SKIP: chưa cài fastapi/httpx (cài bằng `pip install -r requirements-service.txt`)")
        return

    cfg = Config()
    cfg.service.max_post_bytes = 64
    cfg.service.max_post_per_min = 3
    rt = ServiceRuntime(cfg, serve_video=False, consent=False)
    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    rt.update_from_result(
        FrameResult(frame, Observation(1.0, True, False, False), State(Level.WARNING, ["YAWNING"], score=50.0), 25.0, 1.0),
        wall=100.0,
    )
    app = create_app(rt, api_token="test-secret-token")
    client = TestClient(app)

    # /health luôn mở không cần token
    r_h = client.get("/health")
    assert r_h.status_code == 200 and "status" in r_h.json()

    # Thiếu token hoặc sai token -> 401
    assert client.get("/state").status_code == 401
    assert client.get("/state", headers={"Authorization": "Bearer wrong"}).status_code == 401

    hdr = {"Authorization": "Bearer test-secret-token"}
    assert client.get("/state", headers=hdr).json()["level"] == "WARNING"
    assert len(client.get("/events?limit=10", headers=hdr).json()["events"]) == 1
    assert client.get("/config", headers=hdr).status_code == 200
    assert "drowsy_level 1" in client.get("/metrics", headers=hdr).text

    # /video bị từ chối (403) khi thiếu --serve-video & --i-consent
    assert client.get("/video", headers=hdr).status_code == 403

    # /control hợp lệ + kiểm tra giới hạn kích thước (413) + rate limit (429)
    assert client.post("/control/mute", headers=hdr).status_code == 200
    assert client.post("/control/ack", headers=hdr, content=b"x" * 100).status_code == 413
    assert client.post("/control/ack", headers=hdr).status_code == 200
    assert client.post("/control/reset", headers=hdr).status_code == 200
    assert client.post("/control/calibrate", headers=hdr).status_code == 429

    # WebSocket nhận state JSON
    with client.websocket_connect("/ws?token=test-secret-token") as ws:
        msg = ws.receive_json()
        assert msg["level"] == "WARNING"
    print("PASS test_fastapi_endpoints_with_testclient")


if __name__ == "__main__":
    test_pure_service_helpers()
    print("PASS test_pure_service_helpers")
    test_fastapi_endpoints_with_testclient()
