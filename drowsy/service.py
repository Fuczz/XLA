"""Dịch vụ headless FastAPI chạy nền cho hệ thống phát hiện buồn ngủ của tài xế.

Chạy:
    python -m drowsy.service --host 127.0.0.1 --port 8000 --source 0 --backend mediapipe

Bảo mật:
  - Mặc định chỉ bind 127.0.0.1, CORS tắt, không phát video (`/video` cần đủ `--serve-video` và `--i-consent`).
  - Đặt biến môi trường `DROWSY_API_TOKEN` để yêu cầu header `Authorization: Bearer <token>` cho mọi endpoint (trừ `/health`).
"""
from __future__ import annotations

import argparse
import asyncio
import dataclasses as dc
import hmac
import os
import signal
import sys
import threading
import time
from collections import deque
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple

import cv2

from .config import Config, ServiceCfg, load_config
from .monitor import Level, State
from .session import DetectionSession, FrameResult


class CameraWatchdog:
    """Giám sát luồng camera: nếu khung đứng quá `watchdog_s` -> báo fault và thử mở lại theo backoff."""

    def __init__(self, watchdog_s: float = 5.0, backoff_base_s: float = 1.0, backoff_max_s: float = 30.0):
        self.watchdog_s = float(watchdog_s)
        self.backoff_base_s = float(backoff_base_s)
        self.backoff_max_s = float(backoff_max_s)
        self.last_frame_t: Optional[float] = None
        self.fault_active: bool = False
        self.attempts: int = 0
        self.next_retry_t: float = -1e9

    def on_frame(self, now: float) -> None:
        self.last_frame_t = now
        self.fault_active = False
        self.attempts = 0
        self.next_retry_t = -1e9

    def check(self, now: float, reopen_fn: Optional[Callable[[], bool]] = None) -> Tuple[bool, bool]:
        """Kiểm tra treo khung tại thời điểm `now`; trả về `(fault_active, reopened)`."""
        if self.last_frame_t is None:
            self.last_frame_t = now
            return False, False
        if (now - self.last_frame_t) < self.watchdog_s:
            return False, False

        self.fault_active = True
        reopened = False
        if reopen_fn is not None and now >= self.next_retry_t:
            self.attempts += 1
            delay = min(self.backoff_max_s, self.backoff_base_s * (2 ** (self.attempts - 1)))
            self.next_retry_t = now + delay
            try:
                if reopen_fn():
                    self.on_frame(now)
                    reopened = True
            except Exception:
                pass
        return self.fault_active, reopened


class PostRateLimiter:
    """Giới hạn tần suất yêu cầu POST trong cửa sổ 60 giây."""

    def __init__(self, max_per_min: int = 60):
        self.max_per_min = max(1, int(max_per_min))
        self._times: Deque[float] = deque()

    def allow(self, now: Optional[float] = None) -> bool:
        t = time.monotonic() if now is None else now
        while self._times and (t - self._times[0]) > 60.0:
            self._times.popleft()
        if len(self._times) >= self.max_per_min:
            return False
        self._times.append(t)
        return True


def verify_bearer_token(auth_header: Optional[str], expected_token: Optional[str]) -> bool:
    """So sánh Bearer token theo hằng thời gian (constant-time)."""
    if not expected_token:
        return True
    if not auth_header or not auth_header.startswith("Bearer "):
        return False
    provided = auth_header[7:].strip()
    return hmac.compare_digest(provided.encode("utf-8"), expected_token.encode("utf-8"))


def safe_config_dict(cfg: Config) -> Dict[str, Any]:
    """Xuất cấu hình dưới dạng dict đã lược bỏ các trường nhạy cảm (URL/token/mật khẩu)."""
    data = dc.asdict(cfg)
    if "notify" in data and isinstance(data["notify"], dict):
        if data["notify"].get("webhook_url"):
            data["notify"]["webhook_url"] = "***CONFIGURED***"
    return data


class ServiceRuntime:
    """Kho trạng thái an toàn luồng cho các endpoint của dịch vụ headless."""

    def __init__(self, cfg: Config, session: Optional[DetectionSession] = None, serve_video: bool = False, consent: bool = False):
        self.cfg = cfg
        self.session = session
        self.video_enabled = bool(serve_video and consent)
        self._lock = threading.Lock()
        self._state: State = State()
        self._fps: float = 0.0
        self._last_frame_wall: Optional[float] = None
        self._fault_reason: Optional[str] = None
        self._events: Deque[Dict[str, Any]] = deque(maxlen=200)
        self._alert_total: int = 0
        self._prev_level: Level = Level.OK
        self._last_jpeg: Optional[bytes] = None

    def update_from_result(self, res: FrameResult, wall: Optional[float] = None) -> None:
        now = time.monotonic() if wall is None else wall
        with self._lock:
            self._state = res.state
            self._fps = res.fps
            self._last_frame_wall = now
            self._fault_reason = res.fault_reason
            if res.state.level >= Level.WARNING and res.state.level != self._prev_level:
                self._alert_total += 1
                self._events.append({
                    "t": round(res.t, 3),
                    "level": res.state.level.name,
                    "reasons": list(res.state.reasons),
                    "score": res.state.score,
                })
            self._prev_level = res.state.level
            if self.video_enabled and res.frame_bgr is not None:
                ok, buf = cv2.imencode(".jpg", res.frame_bgr)
                if ok:
                    self._last_jpeg = buf.tobytes()

    def set_fault(self, reason: Optional[str]) -> None:
        with self._lock:
            self._fault_reason = reason

    def health_dict(self, now: Optional[float] = None) -> Dict[str, Any]:
        t = time.monotonic() if now is None else now
        with self._lock:
            age = None if self._last_frame_wall is None else round(max(0.0, t - self._last_frame_wall), 3)
            if self._fault_reason:
                status = "fault"
            elif age is not None and age > self.cfg.service.watchdog_s:
                status = "degraded"
            else:
                status = "ok"
            return {
                "status": status,
                "fps": round(self._fps, 2),
                "frame_age_s": age,
                "fault_reason": self._fault_reason,
            }

    def state_dict(self) -> Dict[str, Any]:
        with self._lock:
            s = self._state
            return {
                "level": s.level.name,
                "reasons": list(s.reasons),
                "score": s.score,
                "closed_s": round(s.closed_s, 3),
                "perclos": s.perclos,
                "blink_rate": s.blink_rate,
                "yawn_count": s.yawn_count,
                "nod_count": s.nod_count,
                "slow_blink_count": s.slow_blink_count,
                "eyes_reliable": s.eyes_reliable,
                "occlusion": s.occlusion.value,
                "fps": round(self._fps, 2),
            }

    def events_list(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._lock:
            items = list(self._events)
            return items[-max(1, limit) :]

    def prometheus_metrics(self, now: Optional[float] = None) -> str:
        h = self.health_dict(now)
        with self._lock:
            lv = int(self._state.level)
            sc = float(self._state.score)
            alerts = self._alert_total
            fps = float(self._fps)
        age = 0.0 if h["frame_age_s"] is None else float(h["frame_age_s"])
        return "\n".join([
            "# TYPE drowsy_level gauge",
            f"drowsy_level {lv}",
            "# TYPE drowsy_score gauge",
            f"drowsy_score {sc:.2f}",
            "# TYPE drowsy_fps gauge",
            f"drowsy_fps {fps:.2f}",
            "# TYPE drowsy_alerts_total counter",
            f"drowsy_alerts_total {alerts}",
            "# TYPE drowsy_frame_age_seconds gauge",
            f"drowsy_frame_age_seconds {age:.3f}",
            "",
        ])

    def control(self, action: str) -> Dict[str, Any]:
        if self.session is None:
            return {"action": action, "ok": True, "note": "no_active_session"}
        now = time.monotonic()
        if action == "mute":
            self.session.alerter.muted = not self.session.alerter.muted
            return {"action": action, "muted": self.session.alerter.muted}
        if action == "ack":
            self.session.acknowledge(now)
            return {"action": action, "acked": True}
        if action == "calibrate":
            started = self.session.start_calibration(now)
            return {"action": action, "started": started}
        if action == "reset":
            self.session.monitor.reset()
            return {"action": action, "reset": True}
        raise ValueError(f"Lệnh điều khiển không hợp lệ: {action}")

    def latest_jpeg(self) -> Optional[bytes]:
        with self._lock:
            return self._last_jpeg


def create_app(
    runtime: ServiceRuntime,
    api_token: Optional[str] = None,
):
    """Tạo ứng dụng FastAPI (lazy import fastapi để không phụ thuộc lúc chạy CLI mặc định)."""
    try:
        from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
        from fastapi.responses import PlainTextResponse, StreamingResponse
    except ImportError as exc:
        raise ImportError(
            "Chưa cài FastAPI. Hãy chạy: pip install -r requirements-service.txt"
        ) from exc

    token = api_token if api_token is not None else os.environ.get("DROWSY_API_TOKEN", "").strip()
    limiter = PostRateLimiter(runtime.cfg.service.max_post_per_min)
    max_bytes = runtime.cfg.service.max_post_bytes

    app = FastAPI(title="Drowsiness Detector Service", version="1.0.0")

    def _check_auth(request: Request) -> None:
        if token and not verify_bearer_token(request.headers.get("authorization"), token):
            raise HTTPException(status_code=401, detail="Unauthorized")

    @app.get("/health")
    def get_health():
        return runtime.health_dict()

    @app.get("/state")
    def get_state(request: Request):
        _check_auth(request)
        return runtime.state_dict()

    @app.get("/events")
    def get_events(request: Request, limit: int = 50):
        _check_auth(request)
        return {"events": runtime.events_list(limit=limit)}

    @app.get("/config")
    def get_config(request: Request):
        _check_auth(request)
        return safe_config_dict(runtime.cfg)

    @app.get("/metrics", response_class=PlainTextResponse)
    def get_metrics(request: Request):
        _check_auth(request)
        return runtime.prometheus_metrics()

    @app.post("/control/{action}")
    async def post_control(action: str, request: Request):
        _check_auth(request)
        body = await request.body()
        if len(body) > max_bytes:
            raise HTTPException(status_code=413, detail="Payload quá lớn")
        if not limiter.allow():
            raise HTTPException(status_code=429, detail="Quá giới hạn tần suất yêu cầu")
        if action not in ("mute", "ack", "calibrate", "reset"):
            raise HTTPException(status_code=400, detail="Hành động không hợp lệ")
        return runtime.control(action)

    @app.get("/video")
    def get_video(request: Request):
        _check_auth(request)
        if not runtime.video_enabled:
            raise HTTPException(
                status_code=403,
                detail="Phát video bị tắt mặc định; cần truyền đồng thời --serve-video và --i-consent.",
            )

        def _gen():
            for _ in range(100000):
                jpg = runtime.latest_jpeg()
                if jpg:
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
                time.sleep(0.05)

        return StreamingResponse(_gen(), media_type="multipart/x-mixed-replace; boundary=frame")

    @app.websocket("/ws")
    async def ws_state(ws: WebSocket):
        if token:
            auth = ws.headers.get("authorization") or (
                f"Bearer {ws.query_params.get('token', '')}" if ws.query_params.get("token") else None
            )
            if not verify_bearer_token(auth, token):
                await ws.close(code=1008)
                return
        await ws.accept()
        interval = 1.0 / max(0.5, float(runtime.cfg.service.ws_hz))
        try:
            while True:
                await ws.send_json(runtime.state_dict())
                await asyncio.sleep(interval)
        except WebSocketDisconnect:
            pass

    return app


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Chạy dịch vụ headless FastAPI cho drowsy-detector")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--source", default="0")
    ap.add_argument("--backend", choices=["mediapipe", "yolo", "onnx"])
    ap.add_argument("--ws-hz", type=float, default=5.0)
    ap.add_argument("--serve-video", action="store_true", help="Bật endpoint /video (phải kèm --i-consent)")
    ap.add_argument("--i-consent", action="store_true", help="Xác nhận đồng ý phát luồng video")
    args = ap.parse_args(argv)

    try:
        import uvicorn
    except ImportError:
        print("Chưa cài uvicorn/fastapi. Hãy chạy: pip install -r requirements-service.txt", file=sys.stderr)
        return 1

    cfg = load_config(args.config)
    if args.backend:
        cfg.backend = args.backend
    cfg.service.host = args.host
    cfg.service.port = args.port
    cfg.service.ws_hz = args.ws_hz

    source: int | str = int(args.source) if str(args.source).isdigit() else args.source
    video_ok = bool(args.serve_video and args.i_consent)
    if args.serve_video and not args.i_consent:
        print("[SERVICE] Từ chối bật /video: phải truyền ĐỒNG THỜI --serve-video và --i-consent.", file=sys.stderr)

    session = DetectionSession(cfg, source=source)
    runtime = ServiceRuntime(cfg, session=session, serve_video=video_ok, consent=args.i_consent)
    watchdog = CameraWatchdog(
        cfg.service.watchdog_s, cfg.service.watchdog_backoff_base_s, cfg.service.watchdog_backoff_max_s
    )
    stop_ev = threading.Event()

    def _capture_loop() -> None:
        if not session.open():
            runtime.set_fault("SYSTEM FAULT: CAMERA_OPEN_FAILED")
        while not stop_ev.is_set():
            res = session.read_and_process(draw=video_ok)
            now = time.monotonic()
            if res is not None:
                watchdog.on_frame(now)
                runtime.update_from_result(res, wall=now)
            else:
                fault, _ = watchdog.check(now, reopen_fn=session.open)
                if fault:
                    runtime.set_fault("SYSTEM FAULT: WATCHDOG_NO_FRAME")
                    session.alerter.notify_fault("SYSTEM FAULT: WATCHDOG_NO_FRAME", now)
                time.sleep(0.1)

    worker = threading.Thread(target=_capture_loop, daemon=True)
    worker.start()

    def _handle_sig(_sig, _frame) -> None:
        stop_ev.set()

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    app = create_app(runtime)
    try:
        uvicorn.run(app, host=args.host, port=args.port)
    finally:
        stop_ev.set()
        worker.join(timeout=2.0)
        session.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
