"""Ước lượng tư thế đầu (pitch, yaw, roll) từ 6 điểm mốc khuôn mặt bằng cv2.solvePnP.

Quy ước dấu (theo hệ tọa độ ảnh OpenCV: X sang phải, Y hướng xuống, Z đi vào trong ảnh):
  - pitch (độ, [-90, 90]): dương (+) = cúi đầu xuống, âm (-) = ngẩng đầu lên.
  - yaw   (độ, [-90, 90]): dương (+) = quay mặt sang phải của người dùng (trái ảnh khi chưa lật),
                           âm (-) = quay mặt sang trái của người dùng.
  - roll  (độ, [-90, 90]): dương (+) = nghiêng đầu theo chiều kim đồng hồ trên ảnh.
"""
from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

# 6 điểm mốc MediaPipe FaceMesh: mũi, cằm, khóe mắt ngoài phải, khóe mắt ngoài trái, khóe miệng phải, khóe miệng trái
HEAD_POSE_INDICES: Tuple[int, ...] = (1, 152, 33, 263, 61, 291)

# Mô hình khuôn mặt 3D chuẩn (đơn vị mm) theo hệ tọa độ OpenCV (X phải, Y xuống, Z ra sau/vào trong ảnh)
# Đầu mũi nhô về phía camera (z = 0), mắt/miệng/cằm lùi về sau (z > 0).
MODEL_POINTS_3D: np.ndarray = np.array(
    [
        (0.0, 0.0, 0.0),          # 1: Đầu mũi
        (0.0, 63.6, 12.5),        # 152: Cằm
        (-43.3, -32.7, 26.0),     # 33: Khóe mắt ngoài phải (bên trái ảnh)
        (43.3, -32.7, 26.0),      # 263: Khóe mắt ngoài trái (bên phải ảnh)
        (-28.9, 28.9, 24.1),      # 61: Khóe miệng phải
        (28.9, 28.9, 24.1),       # 291: Khóe miệng trái
    ],
    dtype=np.float64,
)


def normalize_angle(angle_deg: float) -> float:
    """Chuẩn hóa góc (độ) về đoạn [-90, 90], loại bỏ hiện tượng nhảy quanh ±180."""
    a = ((angle_deg + 180.0) % 360.0) - 180.0
    if a > 90.0:
        a -= 180.0
    elif a < -90.0:
        a += 180.0
    return float(a)


def rotation_matrix_to_euler_deg(rot_mat: np.ndarray) -> Tuple[float, float, float]:
    """Tách góc (pitch, yaw, roll) theo độ từ ma trận xoay 3x3 (thứ tự R = Rz @ Ry @ Rx)."""
    sy = math.sqrt(float(rot_mat[0, 0] ** 2 + rot_mat[1, 0] ** 2))
    if sy > 1e-6:
        pitch = math.degrees(math.atan2(float(rot_mat[2, 1]), float(rot_mat[2, 2])))
        yaw = math.degrees(math.atan2(float(-rot_mat[2, 0]), sy))
        roll = math.degrees(math.atan2(float(rot_mat[1, 0]), float(rot_mat[0, 0])))
    else:
        pitch = math.degrees(math.atan2(float(-rot_mat[1, 2]), float(rot_mat[1, 1])))
        yaw = math.degrees(math.atan2(float(-rot_mat[2, 0]), sy))
        roll = 0.0
    return normalize_angle(pitch), normalize_angle(yaw), normalize_angle(roll)


def camera_matrix_approx(frame_w: int, frame_h: int) -> np.ndarray:
    """Tạo ma trận nội tham camera xấp xỉ: focal = chiều rộng ảnh, tâm tại giữa ảnh."""
    focal = float(frame_w)
    cx = float(frame_w) / 2.0
    cy = float(frame_h) / 2.0
    return np.array(
        [[focal, 0.0, cx], [0.0, focal, cy], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def estimate_head_pose(
    landmarks_px: np.ndarray | Sequence[Sequence[float]],
    frame_w: int,
    frame_h: int,
) -> Optional[Tuple[float, float, float]]:
    """Ước lượng (pitch, yaw, roll) theo độ từ landmark pixel.

    landmarks_px có thể là mảng đầy đủ của FaceMesh (>= 292 điểm, shape (N, 2))
    hoặc mảng đúng 6 điểm tương ứng HEAD_POSE_INDICES (shape (6, 2)).
    Trả về None nếu dữ liệu không hợp lệ hoặc solvePnP thất bại.
    """
    if frame_w <= 0 or frame_h <= 0:
        return None
    pts = np.asarray(landmarks_px, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 2:
        return None

    if pts.shape[0] == len(HEAD_POSE_INDICES):
        image_points = pts[:, :2]
    elif pts.shape[0] > max(HEAD_POSE_INDICES):
        image_points = pts[list(HEAD_POSE_INDICES), :2]
    else:
        return None

    if not np.all(np.isfinite(image_points)):
        return None

    cam_mat = camera_matrix_approx(frame_w, frame_h)
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    # Khởi tạo góc xoay bằng 0 và dịch chuyển theo trục +Z để tránh nghiệm lật sau camera
    rvec_init = np.zeros((3, 1), dtype=np.float64)
    tvec_init = np.array([[0.0], [0.0], [500.0]], dtype=np.float64)

    ok, rvec, tvec = cv2.solvePnP(
        MODEL_POINTS_3D,
        image_points,
        cam_mat,
        dist_coeffs,
        rvec=rvec_init,
        tvec=tvec_init,
        useExtrinsicGuess=True,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok:
        return None

    rot_mat, _ = cv2.Rodrigues(rvec)
    return rotation_matrix_to_euler_deg(rot_mat)


class AngleSmoother:
    """Làm mượt bộ 3 góc (pitch, yaw, roll) bằng trung bình trượt hàm mũ (EMA)."""

    def __init__(self, alpha: float = 0.4):
        self.alpha = float(min(1.0, max(0.01, alpha)))
        self._state: Optional[Tuple[float, float, float]] = None

    def reset(self) -> None:
        self._state = None

    def update(self, pitch: float, yaw: float, roll: float) -> Tuple[float, float, float]:
        if self._state is None:
            self._state = (float(pitch), float(yaw), float(roll))
        else:
            a = self.alpha
            p0, y0, r0 = self._state
            self._state = (
                a * pitch + (1.0 - a) * p0,
                a * yaw + (1.0 - a) * y0,
                a * roll + (1.0 - a) * r0,
            )
        return self._state


class MediaPipeHeadPoseEstimator:
    """Bộ ước lượng tư thế đầu nhẹ (chỉ lấy 6 điểm mốc) dùng để bổ sung cho backend YOLO/ONNX."""

    def __init__(self, alpha: float = 0.4):
        self._smoother = AngleSmoother(alpha=alpha)
        self._mesh = None
        self.available = False
        try:
            import mediapipe as mp
            self._mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=1,
                refine_landmarks=False,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            self.available = True
        except Exception:
            self._mesh = None
            self.available = False

    def estimate(self, frame_bgr: np.ndarray) -> Optional[Tuple[float, float, float]]:
        if not self.available or self._mesh is None:
            return None
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        res = self._mesh.process(rgb)
        if not res.multi_face_landmarks:
            self._smoother.reset()
            return None
        lm = res.multi_face_landmarks[0].landmark
        pts6 = np.array([[lm[i].x * w, lm[i].y * h] for i in HEAD_POSE_INDICES], dtype=np.float64)
        pose = estimate_head_pose(pts6, w, h)
        if pose is None:
            return None
        return self._smoother.update(*pose)

    def close(self) -> None:
        if self._mesh is not None:
            try:
                self._mesh.close()
            except Exception:
                pass
            self._mesh = None
            self.available = False
