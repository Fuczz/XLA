"""Kiểm thử ước lượng tư thế đầu (drowsy/head_pose.py) và hiệu chỉnh góc trung tính.

Chạy:
    python tests/test_head_pose.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from drowsy.calibration import Calibrator
from drowsy.config import MediaPipeCfg
from drowsy.detectors.base import Observation
from drowsy.head_pose import (
    HEAD_POSE_INDICES,
    MODEL_POINTS_3D,
    AngleSmoother,
    camera_matrix_approx,
    estimate_head_pose,
    normalize_angle,
)


def _euler_to_rot_mat(pitch_deg: float, yaw_deg: float, roll_deg: float) -> np.ndarray:
    px, py, pz = map(math.radians, (pitch_deg, yaw_deg, roll_deg))
    rx = np.array([[1, 0, 0], [0, math.cos(px), -math.sin(px)], [0, math.sin(px), math.cos(px)]], dtype=np.float64)
    ry = np.array([[math.cos(py), 0, math.sin(py)], [0, 1, 0], [-math.sin(py), 0, math.cos(py)]], dtype=np.float64)
    rz = np.array([[math.cos(pz), -math.sin(pz), 0], [math.sin(pz), math.cos(pz), 0], [0, 0, 1]], dtype=np.float64)
    return rz @ ry @ rx


def _project_pose(pitch: float, yaw: float, roll: float, w: int = 640, h: int = 480) -> np.ndarray:
    rot = _euler_to_rot_mat(pitch, yaw, roll)
    rvec, _ = cv2.Rodrigues(rot)
    tvec = np.array([[0.0], [0.0], [500.0]], dtype=np.float64)
    cam = camera_matrix_approx(w, h)
    dist = np.zeros((4, 1), dtype=np.float64)
    pts_2d, _ = cv2.projectPoints(MODEL_POINTS_3D, rvec, tvec, cam, dist)
    return pts_2d.reshape(-1, 2)


def test_project_and_estimate_known_poses() -> None:
    cases = [
        (0.0, 0.0, 0.0),
        (25.0, 0.0, 0.0),
        (-20.0, 0.0, 0.0),
        (0.0, 35.0, 0.0),
        (15.0, -30.0, 12.0),
        (-10.0, 20.0, -15.0),
    ]
    for exp_p, exp_y, exp_r in cases:
        pts_2d = _project_pose(exp_p, exp_y, exp_r, 640, 480)
        res = estimate_head_pose(pts_2d, 640, 480)
        assert res is not None, f"solvePnP thất bại với {(exp_p, exp_y, exp_r)}"
        est_p, est_y, est_r = res
        assert abs(est_p - exp_p) <= 3.0, f"pitch: {est_p} vs {exp_p}"
        assert abs(est_y - exp_y) <= 3.0, f"yaw: {est_y} vs {exp_y}"
        assert abs(est_r - exp_r) <= 3.0, f"roll: {est_r} vs {exp_r}"


def test_full_facemesh_landmark_array() -> None:
    pts6 = _project_pose(22.0, -18.0, 5.0, 640, 480)
    full = np.zeros((468, 2), dtype=np.float32)
    for idx_6, fm_idx in enumerate(HEAD_POSE_INDICES):
        full[fm_idx] = pts6[idx_6]
    res = estimate_head_pose(full, 640, 480)
    assert res is not None
    est_p, est_y, est_r = res
    assert abs(est_p - 22.0) <= 3.0 and abs(est_y - (-18.0)) <= 3.0 and abs(est_r - 5.0) <= 3.0


def test_normalize_angle_around_180() -> None:
    assert math.isclose(normalize_angle(0.0), 0.0)
    assert math.isclose(normalize_angle(178.0), -2.0)
    assert math.isclose(normalize_angle(-175.0), 5.0)
    assert math.isclose(normalize_angle(185.0), 5.0)
    assert math.isclose(normalize_angle(-185.0), -5.0)
    assert math.isclose(normalize_angle(90.0), 90.0)
    assert math.isclose(normalize_angle(-90.0), -90.0)
    for raw in (-350, -179.5, -91, 91, 179.5, 350):
        n = normalize_angle(raw)
        assert -90.0 <= n <= 90.0, (raw, n)


def test_angle_smoother_convergence() -> None:
    sm = AngleSmoother(alpha=0.3)
    p, y, r = sm.update(0.0, 0.0, 0.0)
    assert (p, y, r) == (0.0, 0.0, 0.0)
    for _ in range(30):
        p, y, r = sm.update(25.0, -30.0, 10.0)
    assert abs(p - 25.0) < 0.01 and abs(y - (-30.0)) < 0.01 and abs(r - 10.0) < 0.01
    sm.reset()
    assert sm.update(5.0, 6.0, 7.0) == (5.0, 6.0, 7.0)


def test_invalid_inputs_return_none() -> None:
    pts6 = _project_pose(0.0, 0.0, 0.0)
    assert estimate_head_pose(pts6, 0, 480) is None
    assert estimate_head_pose(pts6[:3], 640, 480) is None
    bad = pts6.copy()
    bad[0, 0] = np.nan
    assert estimate_head_pose(bad, 640, 480) is None


def test_calibrator_neutral_pose() -> None:
    cfg = MediaPipeCfg(calib_duration_s=2.0)
    cal = Calibrator(cfg)
    cal.start(0.0)
    res = None
    for i in range(65):
        t = i * 0.04
        obs = Observation(t, True, False, False, 0.30, 0.20, [], head_pitch=6.5, head_yaw=-4.0, head_roll=0.5)
        res = cal.feed(obs, t)
        if res is not None:
            break
    assert res is not None and "error" not in res, res
    assert math.isclose(res["pitch0"], 6.5, abs_tol=0.1)
    assert math.isclose(res["yaw0"], -4.0, abs_tol=0.1)


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("PASS", fn.__name__)
    print(f"{len(fns)} test OK")
