"""Phiên chạy phát hiện buồn ngủ dùng chung giữa CLI (app.py) và Dashboard (Streamlit)."""
from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

from .adaptive import AdaptiveBaseline
from .alert import Alerter
from .calibration import Calibrator
from .clip_recorder import ClipRecorder
from .config import Config, save_config
from .detectors.base import Detector, Observation
from .frame_quality import compute_frame_stats
from .head_pose import MediaPipeHeadPoseEstimator
from .i18n import t as tr, translate_reasons
from .lighting import LightingManager, LightingMode
from .monitor import DrowsinessMonitor, Level, State
from .notify import NotifyManager, build_notify_manager
from .profiler import StageProfiler
from .profiles import save_profile
from .report import TripReportRecorder
from .rest_advisor import RestAdvisor
from .scheduler import AdaptiveScheduler
from .smoothing import BoxSmoother
from .text_render import TextRenderer

COLORS = {Level.OK: (0, 170, 0), Level.WARNING: (0, 140, 255), Level.DANGER: (0, 0, 220)}
FAULT_COLOR = (160, 0, 180)
BOX_COLORS = {
    "face": (255, 200, 0),
    "eye_open": (0, 200, 0),
    "eye_closed": (0, 0, 255),
    "mouth_closed": (0, 200, 0),
    "yawn": (0, 140, 255),
}


@dataclass
class FrameResult:
    """Kết quả xử lý một khung hình."""

    frame_bgr: np.ndarray
    obs: Observation
    state: State
    fps: float
    t: float
    fault_reason: Optional[str] = None
    alert_kind: Optional[str] = None
    calib_result: Optional[dict] = None


class HybridHeadPoseDetector(Detector):
    """Bọc detector YOLO/ONNX để bổ sung tư thế đầu (pitch/yaw/roll) mà giữ nguyên nhận diện mắt/miệng của YOLO."""

    def __init__(self, base: Detector, alpha: float = 0.4):
        self.base = base
        self.supports_calibration = getattr(base, "supports_calibration", False)
        self.pose = MediaPipeHeadPoseEstimator(alpha=alpha)

    def detect(self, frame_bgr, t: float) -> Observation:
        obs = self.base.detect(frame_bgr, t)
        if obs.face_found and obs.head_pitch is None and self.pose.available:
            angles = self.pose.estimate(frame_bgr)
            if angles is not None:
                obs.head_pitch, obs.head_yaw, obs.head_roll = angles
        return obs

    def close(self) -> None:
        self.pose.close()
        self.base.close()


def format_backend_summary(cfg: Config) -> str:
    """Tạo dòng tóm tắt ngắn backend, đường dẫn weights và metadata model/dataset lúc khởi động."""
    backend = cfg.backend
    if backend == "mediapipe":
        return "[backend] mediapipe (MediaPipe FaceMesh EAR/MAR)"
    if backend in ("yolo", "onnx"):
        weights = cfg.yolo.weights if backend == "yolo" else cfg.onnx.weights
        hp = cfg.yolo.head_pose if backend == "yolo" else cfg.onnx.head_pose
        parts = [f"[backend] {backend}", f"weights={weights}"]
        if hp:
            parts.append("head_pose=hybrid")
        meta_p = Path(weights).with_suffix(".json")
        if meta_p.exists():
            try:
                meta = json.loads(meta_p.read_text(encoding="utf-8"))
                ds_ver = meta.get("dataset_version", "unknown")
                ds_hash = meta.get("dataset_hash", "unknown")
                git_rev = meta.get("git_commit", "unknown")
                parts.append(f"dataset={ds_ver} (hash={ds_hash})")
                parts.append(f"git={git_rev}")
            except Exception:
                parts.append("metadata=unreadable")
        else:
            parts.append("metadata=none")
        return " | ".join(parts)
    return f"[backend] {backend}"


def build_detector(cfg: Config) -> Detector:
    if cfg.backend == "yolo":
        from .detectors.yolo_backend import YoloDetector
        det: Detector = YoloDetector(cfg.yolo, driver_cfg=cfg.driver_select)
        return HybridHeadPoseDetector(det, alpha=cfg.mediapipe.head_pose_alpha) if cfg.yolo.head_pose else det
    if cfg.backend == "onnx":
        from .detectors.onnx_backend import OnnxDetector
        det = OnnxDetector(cfg.onnx, driver_cfg=cfg.driver_select)
        return HybridHeadPoseDetector(det, alpha=cfg.mediapipe.head_pose_alpha) if cfg.onnx.head_pose else det
    if cfg.backend == "mediapipe":
        from .detectors.mediapipe_backend import MediaPipeDetector
        return MediaPipeDetector(cfg.mediapipe, driver_cfg=cfg.driver_select, eyewear_cfg=cfg.eyewear)
    raise ValueError(f"backend không hợp lệ: {cfg.backend}")


def open_capture(source: int | str, cfg: Config) -> cv2.VideoCapture:
    if isinstance(source, int):
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW) if sys.platform == "win32" else cv2.VideoCapture(source)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.frame_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.frame_height)
    else:
        cap = cv2.VideoCapture(source)
    return cap


def put_text(frame: np.ndarray, text: str, y: int, color=(255, 255, 255), scale: float = 0.55) -> None:
    cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def draw_overlay(
    frame: np.ndarray,
    obs: Observation,
    state: State,
    cfg: Config,
    fps: float,
    calib: Calibrator,
    now: float,
    muted: bool,
    fault_reason: Optional[str] = None,
    acked: bool = False,
    lighting_mode: LightingMode = LightingMode.DAY,
    rest_message: Optional[str] = None,
    renderer: Optional[TextRenderer] = None,
) -> np.ndarray:
    """Vẽ hộp nhận diện và thanh trạng thái lên khung hình (hỗ trợ tiếng Việt khi ui.language='vi')."""
    # Vẽ các khuôn mặt khác (hành khách) bằng viền xám mờ
    for ob in obs.other_faces:
        cv2.rectangle(frame, (ob.x1, ob.y1), (ob.x2, ob.y2), (140, 140, 140), 1)
    for b in obs.boxes:
        col = BOX_COLORS.get(b.label, (200, 200, 200))
        cv2.rectangle(frame, (b.x1, b.y1), (b.x2, b.y2), col, 2)
        if cfg.backend == "yolo":
            cv2.putText(
                frame, f"{b.label} {b.conf:.2f}", (b.x1, max(12, b.y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA,
            )

    w = frame.shape[1]
    lang = cfg.ui.language
    banner_col = FAULT_COLOR if fault_reason else COLORS[state.level]
    cv2.rectangle(frame, (0, 0), (w, 34), banner_col, -1)
    if fault_reason:
        header = fault_reason
    else:
        reasons = ", ".join(translate_reasons(state.reasons, lang=lang))
        header = f"{tr(state.level.name, lang=lang)}  {reasons}"

    if lang == "vi" and renderer is not None:
        renderer.draw_lines(frame, [(header, (10, 6), (255, 255, 255))])
    else:
        cv2.putText(frame, header, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

    perclos = "n/a" if state.perclos is None else f"{state.perclos * 100:.0f}%"
    br = "n/a" if state.blink_rate is None else f"{state.blink_rate:.0f}"
    y = 58
    put_text(frame, f"Eyes closed: {state.closed_s:.1f}s   PERCLOS: {perclos}", y); y += 20
    put_text(frame, f"Blinks/min: {br}   Yawns(5m): {state.yawn_count}", y); y += 20
    if cfg.backend == "mediapipe":
        m = cfg.mediapipe
        ear = "-" if obs.eye_score is None else f"{obs.eye_score:.2f}"
        mar = "-" if obs.mouth_score is None else f"{obs.mouth_score:.2f}"
        put_text(frame, f"EAR {ear} (thr {m.ear_thresh:.2f})  MAR {mar} (thr {m.mar_thresh:.2f})", y)
    else:
        put_text(frame, f"conf eye_closed {cfg.yolo.conf['eye_closed']:.2f}  yawn {cfg.yolo.conf['yawn']:.2f}", y)
    y += 20
    if obs.head_pitch is not None and obs.head_yaw is not None and obs.head_roll is not None:
        rp = obs.head_pitch - cfg.mediapipe.pitch0
        ry = obs.head_yaw - cfg.mediapipe.yaw0
        put_text(frame, f"Head P:{rp:+.0f} Y:{ry:+.0f} R:{obs.head_roll:+.0f}  Nods:{state.nod_count}", y)
        y += 20
    flags = f"  [{cfg.backend.upper()}]"
    if cfg.lighting.enabled:
        flags += f"  [{lighting_mode.value}]"
    if muted:
        flags += "  [MUTED]"
    if acked:
        flags += "  [ACK]"
    put_text(frame, f"Score {state.score:.0f}/100  SlowBlinks:{state.slow_blink_count}  FPS {fps:.0f}{flags}", y)
    if rest_message:
        cv2.rectangle(frame, (0, frame.shape[0] - 58), (w, frame.shape[0] - 32), (180, 120, 0), -1)
        if lang == "vi" and renderer is not None:
            renderer.draw_lines(frame, [(rest_message, (10, frame.shape[0] - 54), (255, 255, 255))])
        else:
            put_text(frame, rest_message, frame.shape[0] - 40, (255, 255, 255), 0.48)
    if calib.active:
        put_text(
            frame, f"CALIBRATING {calib.progress(now) * 100:.0f}% - look straight, mouth closed",
            frame.shape[0] - 30, (0, 255, 255), 0.6,
        )
    else:
        put_text(
            frame, tr("HELP_KEYS", lang="en"),
            frame.shape[0] - 10, scale=0.45,
        )
    return frame


class DetectionSession:
    """Quản lý vòng đời một phiên giám sát: nguồn video, detector, monitor, alerter, báo cáo."""

    def __init__(
        self,
        cfg: Config,
        detector: Optional[Detector] = None,
        source: Optional[int | str] = None,
        profile_name: Optional[str] = None,
        record_report: bool = False,
        reports_dir: str | Path = "reports",
        sound_fn: Optional[Callable[[str], None]] = None,
        tts_fn: Optional[Callable[[str], None]] = None,
        clip_consent: bool = False,
    ):
        self.cfg = cfg
        self.source: int | str = cfg.source if source is None else source
        self.is_file = not isinstance(self.source, int)
        self.profile_name = profile_name

        self.detector: Detector = detector if detector is not None else build_detector(cfg)
        self.monitor = DrowsinessMonitor(
            cfg.temporal,
            pitch0=cfg.mediapipe.pitch0,
            yaw0=cfg.mediapipe.yaw0,
            score_cfg=cfg.score,
            eyewear_cfg=cfg.eyewear,
        )
        self.lighting = LightingManager(cfg.lighting)
        self.adaptive = AdaptiveBaseline(cfg.adaptive, cfg)
        self.alerter = Alerter(cfg.alert, sound_fn=sound_fn, tts_fn=tts_fn)
        self.alerter.muted = self.is_file  # phát lại video: không bíp mặc định
        self.calib = Calibrator(cfg.mediapipe)
        self.recorder: Optional[TripReportRecorder] = (
            TripReportRecorder(reports_dir=reports_dir) if record_report else None
        )
        self.clip_recorder = ClipRecorder(cfg.clip, consent=clip_consent)
        self.rest_advisor = RestAdvisor(cfg.rest)
        self.notifier: NotifyManager = build_notify_manager(cfg.notify)
        self.renderer: Optional[TextRenderer] = (
            TextRenderer(cfg.ui.font_path, cfg.ui.font_size) if cfg.ui.language == "vi" else None
        )
        self.smoother = BoxSmoother(cfg.smoothing)
        self.scheduler = AdaptiveScheduler(cfg.scheduler)
        self.profiler = StageProfiler(enabled=cfg.profiler.enabled)
        self._last_level: Level = Level.OK
        self._prev_eyes_closed: Optional[bool] = None

        self.cap: Optional[cv2.VideoCapture] = None
        self.fps: float = 0.0
        self._last_wall: Optional[float] = None
        self._last_ok_frame_wall: Optional[float] = None
        self._low_fps_since: Optional[float] = None
        self.fault_reason: Optional[str] = None

    def open(self) -> bool:
        self.cap = open_capture(self.source, self.cfg)
        return self.cap.isOpened()

    def start_calibration(self, wall: Optional[float] = None) -> bool:
        if not self.detector.supports_calibration:
            return False
        self.calib.start(time.monotonic() if wall is None else wall)
        return True

    def acknowledge(self, wall: Optional[float] = None) -> None:
        self.alerter.acknowledge(time.monotonic() if wall is None else wall)

    def save_active_config(self, config_path: str | Path = "configs/default.yaml") -> Path:
        if self.profile_name:
            return save_profile(self.profile_name, self.cfg)
        save_config(self.cfg, config_path)
        return Path(config_path)

    def check_no_frame(self, wall: float) -> Optional[str]:
        """Kiểm tra lỗi mất luồng khung hình quá `fault_no_frame_s` giây."""
        if self._last_ok_frame_wall is None:
            self._last_ok_frame_wall = wall
            return None
        if wall - self._last_ok_frame_wall >= self.cfg.alert.fault_no_frame_s:
            self.fault_reason = "SYSTEM FAULT: NO_FRAME"
            self.alerter.notify_fault(self.fault_reason, wall)
            return self.fault_reason
        return None

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        t: float,
        wall: Optional[float] = None,
        draw: bool = True,
    ) -> FrameResult:
        """Xử lý 1 khung hình (thuần logic, không cần camera để test)."""
        now = t if wall is None else wall
        self._last_ok_frame_wall = now

        if self._last_wall is not None:
            dt = now - self._last_wall
            if dt > 0:
                inst = 1.0 / dt
                self.fps = 0.9 * self.fps + 0.1 * inst if self.fps else inst
        self._last_wall = now

        self.profiler.tick_frame()
        with self.profiler.measure("preprocess"):
            light_mode = self.lighting.update(frame_bgr, now)
            proc_frame = self.lighting.preprocess(frame_bgr)

        eyes_changing = False
        if self.scheduler.should_detect(t, level=self._last_level, eyes_changing=eyes_changing):
            t_inf0 = time.perf_counter()
            with self.profiler.measure("infer"):
                with self.lighting.apply_overrides(self.cfg):
                    obs = self.detector.detect(proc_frame, t)
            t_inf1 = time.perf_counter()
            obs = self.smoother.smooth(obs)
            self.scheduler.record_detection(t, t_inf1 - t_inf0, obs)
        else:
            obs = self.scheduler.make_stale_observation(t)

        if obs.frame_brightness is None or obs.frame_contrast is None:
            stats = compute_frame_stats(frame_bgr)
            obs.frame_brightness = stats.brightness
            obs.frame_contrast = stats.contrast

        calib_res: Optional[dict] = None
        if self.calib.active:
            calib_res = self.calib.feed(obs, now)
            if calib_res is not None and "error" not in calib_res:
                self.cfg.mediapipe.ear_thresh = calib_res["ear_thresh"]
                self.cfg.mediapipe.mar_thresh = calib_res["mar_thresh"]
                self.cfg.mediapipe.pitch0 = calib_res.get("pitch0", 0.0)
                self.cfg.mediapipe.yaw0 = calib_res.get("yaw0", 0.0)
                self.monitor.set_neutral_pose(self.cfg.mediapipe.pitch0, self.cfg.mediapipe.yaw0)
                self.adaptive.reset(self.cfg)
                self.monitor.reset()

        with self.profiler.measure("monitor"):
            state = self.monitor.update(obs)
        self._last_level = state.level
        self._prev_eyes_closed = obs.eyes_closed
        self.adaptive.update(obs, state, self.cfg, yaw0=self.cfg.mediapipe.yaw0)
        if self.recorder is not None:
            self.recorder.update(t, state)

        # Kiểm tra FPS thấp kéo dài -> SYSTEM FAULT
        fault: Optional[str] = None
        if self.fps > 0.0 and self.fps < self.cfg.alert.min_fps:
            if self._low_fps_since is None:
                self._low_fps_since = now
            elif now - self._low_fps_since >= self.cfg.alert.low_fps_fault_s:
                fault = "SYSTEM FAULT: LOW_FPS"
        else:
            self._low_fps_since = None
        self.fault_reason = fault

        if fault:
            self.alerter.notify_fault(fault, now)
        else:
            self.alerter.notify(state.level, now)

        rest_msg = self.rest_advisor.update(now, state, obs.face_found, lang=self.cfg.ui.language)
        self.clip_recorder.update(frame_bgr, obs, state, t)
        self.notifier.notify(t, state, now=now)

        out_frame = frame_bgr.copy() if draw else frame_bgr
        if draw:
            draw_overlay(
                out_frame, obs, state, self.cfg, self.fps, self.calib, now,
                self.alerter.muted, fault_reason=fault, acked=self.alerter.is_acknowledged(now),
                lighting_mode=light_mode, rest_message=rest_msg, renderer=self.renderer,
            )
        return FrameResult(
            frame_bgr=out_frame,
            obs=obs,
            state=state,
            fps=self.fps,
            t=t,
            fault_reason=fault,
            alert_kind=self.alerter.last_alert_kind,
            calib_result=calib_res,
        )

    def read_and_process(self, draw: bool = True) -> Optional[FrameResult]:
        """Đọc 1 khung hình từ nguồn mở sẵn và xử lý. Trả None khi hết video."""
        if self.cap is None:
            raise RuntimeError("Nguồn video chưa được mở. Gọi open() trước.")
        ok, frame = self.cap.read()
        wall = time.monotonic()
        if not ok:
            if not self.is_file:
                self.check_no_frame(wall)
            return None
        t = self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0 if self.is_file else wall
        if self.cfg.mirror and not self.is_file:
            frame = cv2.flip(frame, 1)
        return self.process_frame(frame, t, wall=wall, draw=draw)

    def save_report(self) -> Optional[Path]:
        if self.recorder is None:
            return None
        return self.recorder.save_json()

    def close(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.notifier.close()
        self.detector.close()
