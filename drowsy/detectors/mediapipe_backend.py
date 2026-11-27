"""Backend baseline: MediaPipe FaceMesh + EAR/MAR. Chạy được ngay, không cần train."""
from __future__ import annotations

import cv2
import numpy as np

from ..config import DriverSelectCfg, EyewearCfg
from ..driver_select import DriverSelector
from ..eyewear import detect_sunglasses
from ..head_pose import AngleSmoother, estimate_head_pose
from .base import Box, Detector, Observation

# 6 điểm / mắt theo thứ tự p1..p6 của công thức EAR
LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
MOUTH = {"top": 13, "bottom": 14, "left": 78, "right": 308}  # môi trong


def _ear(p: np.ndarray) -> float:
    v = np.linalg.norm(p[1] - p[5]) + np.linalg.norm(p[2] - p[4])
    h = np.linalg.norm(p[0] - p[3]) + 1e-6
    return float(v / (2.0 * h))


def _mar(pts: np.ndarray) -> float:
    v = np.linalg.norm(pts[MOUTH["top"]] - pts[MOUTH["bottom"]])
    h = np.linalg.norm(pts[MOUTH["left"]] - pts[MOUTH["right"]]) + 1e-6
    return float(v / h)


def _bbox(pts: np.ndarray, label: str, conf: float = 1.0, pad: int = 0) -> Box:
    x1, y1 = pts.min(axis=0) - pad
    x2, y2 = pts.max(axis=0) + pad
    return Box(label, int(x1), int(y1), int(x2), int(y2), conf)


class MediaPipeDetector(Detector):
    supports_calibration = True

    def __init__(self, cfg, driver_cfg: DriverSelectCfg | None = None, eyewear_cfg: EyewearCfg | None = None):
        import mediapipe as mp
        self.cfg = cfg
        self.eyewear_cfg = eyewear_cfg or EyewearCfg()
        self.selector = DriverSelector(driver_cfg or DriverSelectCfg())
        self.pose_smoother = AngleSmoother(alpha=cfg.head_pose_alpha)
        self.mesh = mp.solutions.face_mesh.FaceMesh(
            max_num_faces=max(1, int(getattr(cfg, "max_num_faces", 1))),
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def detect(self, frame_bgr, t: float) -> Observation:
        h, w = frame_bgr.shape[:2]
        res = self.mesh.process(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        if not res.multi_face_landmarks:
            self.pose_smoother.reset()
            self.selector.select([], (h, w), t)
            return Observation(t, False, None, None)

        all_pts = [
            np.array([[p.x * w, p.y * h] for p in face_lm.landmark], dtype=np.float32)
            for face_lm in res.multi_face_landmarks
        ]
        face_boxes = [_bbox(pts, "face") for pts in all_pts]
        idx = self.selector.select(face_boxes, (h, w), t)
        if idx is None:
            return Observation(t, False, None, None)

        pts = all_pts[idx]
        driver_face = face_boxes[idx]
        other_faces = [b for i, b in enumerate(face_boxes) if i != idx]

        le, re_ = pts[LEFT_EYE], pts[RIGHT_EYE]
        ear = (_ear(le) + _ear(re_)) / 2.0
        mar = _mar(pts)
        closed = ear < self.cfg.ear_thresh
        yawn = mar > self.cfg.mar_thresh

        pose = estimate_head_pose(pts, w, h)
        if pose is not None:
            head_pitch, head_yaw, head_roll = self.pose_smoother.update(*pose)
        else:
            head_pitch = head_yaw = head_roll = None

        eye_label = "eye_closed" if closed else "eye_open"
        eye_boxes = [_bbox(le, eye_label, pad=6), _bbox(re_, eye_label, pad=6)]
        eyewear = detect_sunglasses(frame_bgr, driver_face, eye_boxes, self.eyewear_cfg)

        boxes = [
            driver_face,
            eye_boxes[0],
            eye_boxes[1],
            _bbox(pts[list(MOUTH.values())], "yawn" if yawn else "mouth_closed", pad=8),
        ]
        return Observation(
            t, True, closed, yawn, ear, mar, boxes,
            head_pitch=head_pitch, head_yaw=head_yaw, head_roll=head_roll,
            eyewear=eyewear, other_faces=other_faces,
        )

    def close(self) -> None:
        self.mesh.close()
