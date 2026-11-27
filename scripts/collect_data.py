"""Công cụ thu thập dữ liệu, tạo pseudo-label, active learning và trích hard-negative.

BẮT BUỘC truyền cờ `--i-consent` để xác nhận sự đồng ý của người được ghi hình.

Ví dụ:
    python scripts/collect_data.py --mode capture --i-consent --session subject01
    python scripts/collect_data.py --mode uncertain --i-consent --source clip.mp4
    python scripts/collect_data.py --mode falsealarm --i-consent --log out.csv --labels labels.csv --video clip.mp4
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from drowsy.config import CollectCfg, Config, load_config
from drowsy.constants import CLASS_NAMES, EXTENDED_CLASS_NAMES
from drowsy.detectors.base import Box, Observation
from drowsy.detectors.mediapipe_backend import LEFT_EYE, MOUTH, RIGHT_EYE, _bbox
from drowsy.monitor import Level

CLASS_TO_ID: Dict[str, int] = {name: i for i, name in enumerate(EXTENDED_CLASS_NAMES)}
SESSION_STATES: Dict[str, str] = {
    "1": "alert",
    "2": "drowsy",
    "3": "yawn",
    "4": "talk",
}
CONDITION_KEYS: Dict[str, str] = {
    "5": "normal",
    "6": "night",
    "7": "glasses",
    "8": "talking",
}


def format_frame_stem(session_name: str, frame_idx: int) -> str:
    """Sinh tên file khớp `--group-regex '^(.+?)_frame'` của split_dataset.py."""
    safe_session = "".join(c if (c.isalnum() or c in "-_") else "_" for c in session_name).strip("_") or "session"
    return f"{safe_session}_frame{frame_idx:06d}"


def boxes_to_yolo_lines(
    boxes: Sequence[Box],
    frame_w: int,
    frame_h: int,
    min_size: float = 0.005,
) -> List[str]:
    """Chuyển danh sách Box pixel sang định dạng nhãn YOLO `cls cx cy w h` chuẩn hóa [0,1]."""
    if frame_w <= 0 or frame_h <= 0:
        return []
    lines: List[str] = []
    for b in boxes:
        cid = CLASS_TO_ID.get(b.label)
        if cid is None:
            continue
        x1 = max(0.0, min(float(frame_w), float(b.x1)))
        y1 = max(0.0, min(float(frame_h), float(b.y1)))
        x2 = max(0.0, min(float(frame_w), float(b.x2)))
        y2 = max(0.0, min(float(frame_h), float(b.y2)))
        w = (x2 - x1) / frame_w
        h = (y2 - y1) / frame_h
        if w < min_size or h < min_size:
            continue
        cx = ((x1 + x2) / 2.0) / frame_w
        cy = ((y1 + y2) / 2.0) / frame_h
        cx = max(0.0, min(1.0, cx))
        cy = max(0.0, min(1.0, cy))
        w = max(0.0, min(1.0, w))
        h = max(0.0, min(1.0, h))
        lines.append(f"{cid} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    return lines


def landmarks_to_yolo_lines(
    pts_px: np.ndarray,
    ear: float,
    mar: float,
    ear_thresh: float,
    mar_thresh: float,
    frame_w: int,
    frame_h: int,
    min_size: float = 0.005,
) -> List[str]:
    """Sinh pseudo-label 5 lớp YOLO từ landmark FaceMesh + giá trị EAR/MAR."""
    pts = np.asarray(pts_px, dtype=np.float32)
    eye_label = "eye_closed" if ear < ear_thresh else "eye_open"
    mouth_label = "yawn" if mar > mar_thresh else "mouth_closed"
    le = pts[LEFT_EYE]
    re_ = pts[RIGHT_EYE]
    mouth_pts = pts[list(MOUTH.values())]
    boxes = [
        _bbox(pts, "face"),
        _bbox(le, eye_label, pad=6),
        _bbox(re_, eye_label, pad=6),
        _bbox(mouth_pts, mouth_label, pad=8),
    ]
    return boxes_to_yolo_lines(boxes, frame_w, frame_h, min_size=min_size)


def is_duplicate_frame(
    prev_frame: Optional[np.ndarray],
    curr_frame: np.ndarray,
    min_diff: float = 4.0,
) -> bool:
    """Trả về True nếu khung hình hiện tại quá giống khung đã lưu liền trước."""
    if prev_frame is None:
        return False
    g1 = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY) if prev_frame.ndim == 3 else prev_frame
    g2 = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY) if curr_frame.ndim == 3 else curr_frame
    s1 = cv2.resize(g1, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
    s2 = cv2.resize(g2, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
    diff = float(np.mean(np.abs(s1 - s2)))
    return diff < min_diff


def blur_background(
    frame: np.ndarray,
    face_box: Optional[Box],
    ksize: int = 31,
    pad: int = 20,
) -> np.ndarray:
    """Làm mờ toàn bộ nền bên ngoài vùng mặt để bảo vệ quyền riêng tư bối cảnh."""
    k = ksize if ksize % 2 == 1 else ksize + 1
    blurred = cv2.GaussianBlur(frame, (k, k), 0)
    if face_box is None:
        return blurred
    h, w = frame.shape[:2]
    x1 = max(0, face_box.x1 - pad)
    y1 = max(0, face_box.y1 - pad)
    x2 = min(w, face_box.x2 + pad)
    y2 = min(h, face_box.y2 + pad)
    if x2 > x1 and y2 > y1:
        blurred[y1:y2, x1:x2] = frame[y1:y2, x1:x2]
    return blurred


def check_uncertain(
    yolo_boxes: Sequence[Box],
    yolo_obs: Optional[Observation] = None,
    mp_obs: Optional[Observation] = None,
    low: float = 0.30,
    high: float = 0.55,
    conflict_conf: float = 0.30,
) -> List[str]:
    """Kiểm tra khung hình có thuộc diện 'không chắc chắn' cho active learning hay không.

    Trả về danh sách lý do (rỗng nếu không chọn):
      - low_conf: có box với độ tin cậy nằm trong [low, high].
      - eye_conflict: cả eye_open và eye_closed cùng xuất hiện với conf > conflict_conf.
      - backend_disagree: YOLO và MediaPipe bất đồng trạng thái mắt hoặc miệng.
    """
    reasons: List[str] = []
    if any(low <= b.conf <= high for b in yolo_boxes):
        reasons.append("low_conf")

    has_open = any(b.label == "eye_open" and b.conf > conflict_conf for b in yolo_boxes)
    has_closed = any(b.label == "eye_closed" and b.conf > conflict_conf for b in yolo_boxes)
    if has_open and has_closed:
        reasons.append("eye_conflict")

    if yolo_obs is not None and mp_obs is not None and yolo_obs.face_found and mp_obs.face_found:
        eye_diff = (
            yolo_obs.eyes_closed is not None
            and mp_obs.eyes_closed is not None
            and yolo_obs.eyes_closed != mp_obs.eyes_closed
        )
        mouth_diff = (
            yolo_obs.mouth_open is not None
            and mp_obs.mouth_open is not None
            and yolo_obs.mouth_open != mp_obs.mouth_open
        )
        if eye_diff or mouth_diff:
            reasons.append("backend_disagree")
    return reasons


class SessionEventTracker:
    """Ghi lại các khoảng trạng thái phiên (alert/drowsy/yawn/talk) thành danh sách (start_s, end_s, event)."""

    def __init__(self) -> None:
        self.current_event: Optional[str] = None
        self._start_s: Optional[float] = None
        self.intervals: List[Tuple[float, float, str]] = []

    def set_event(self, event: Optional[str], t: float) -> None:
        if event == self.current_event:
            return
        self.close(t)
        if event is not None:
            self.current_event = event
            self._start_s = t

    def close(self, t: float) -> None:
        if self.current_event is not None and self._start_s is not None and t >= self._start_s:
            self.intervals.append((round(self._start_s, 3), round(t, 3), self.current_event))
        self.current_event = None
        self._start_s = None

    def write_csv(self, path: str | Path, col_name: str = "event") -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["start_s", "end_s", col_name])
            for s, e, ev in self.intervals:
                w.writerow([f"{s:.3f}", f"{e:.3f}", ev])


def _open_video(source: int | str, cfg: Config) -> cv2.VideoCapture:
    if isinstance(source, int):
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW) if sys.platform == "win32" else cv2.VideoCapture(source)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.frame_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.frame_height)
    else:
        cap = cv2.VideoCapture(source)
    return cap


def _save_sample(img_dir: Path, lbl_dir: Path, stem: str, frame: np.ndarray, yolo_lines: Sequence[str]) -> None:
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(img_dir / f"{stem}.jpg"), frame)
    (lbl_dir / f"{stem}.txt").write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8")


def _run_capture(args: argparse.Namespace, cfg: Config) -> int:
    from drowsy.detectors.mediapipe_backend import MediaPipeDetector

    session = args.session or f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out_root = Path(args.out or cfg.collect.out_dir)
    img_dir = out_root / "images" / session
    lbl_dir = out_root / "labels" / session
    sessions_csv = out_root / f"sessions_{session}.csv"
    conditions_csv = out_root / f"conditions_{session}.csv"

    print(f"[THU DỮ LIỆU] Chế độ capture | Phiên: {session}")
    print(f"  - Ảnh lưu tại : {img_dir.resolve()}")
    print(f"  - Nhãn lưu tại: {lbl_dir.resolve()}")
    print(f"  - File phiên  : {sessions_csv.resolve()}")
    print(f"  - Điều kiện   : {conditions_csv.resolve()} (mặc định: {args.condition})")

    source: int | str = int(args.source) if str(args.source).isdigit() else args.source
    cap = _open_video(source, cfg)
    if not cap.isOpened():
        print(f"Lỗi: không mở được nguồn video/camera: {source}", file=sys.stderr)
        return 1

    detector = MediaPipeDetector(cfg.mediapipe)
    tracker = SessionEventTracker()
    cond_tracker = SessionEventTracker()
    cond_tracker.set_event(args.condition, 0.0)
    recording = True
    prev_saved: Optional[np.ndarray] = None
    frame_idx = 0
    saved_count = 0
    t0 = time.monotonic()
    every = max(1, args.every if args.every is not None else cfg.collect.every)
    is_file = not isinstance(source, int)
    win_created = False

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if cfg.mirror and not is_file:
                frame = cv2.flip(frame, 1)
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0 if is_file else (time.monotonic() - t0)
            obs = detector.detect(frame, t)
            h, w = frame.shape[:2]

            if recording and frame_idx % every == 0 and obs.face_found:
                if not is_duplicate_frame(prev_saved, frame, cfg.collect.min_frame_diff):
                    save_img = frame
                    if args.blur_background:
                        face_box = next((b for b in obs.boxes if b.label == "face"), None)
                        save_img = blur_background(frame, face_box)
                    lines = boxes_to_yolo_lines(obs.boxes, w, h, min_size=cfg.collect.min_box_size_norm)
                    if lines:
                        stem = format_frame_stem(session, saved_count + 1)
                        _save_sample(img_dir, lbl_dir, stem, save_img, lines)
                        prev_saved = frame.copy()
                        saved_count += 1

            frame_idx += 1
            if not args.no_display:
                vis = frame.copy()
                for b in obs.boxes:
                    cv2.rectangle(vis, (b.x1, b.y1), (b.x2, b.y2), (0, 220, 0), 2)
                st_txt = f"{'REC' if recording else 'PAUSE'} | saved:{saved_count} | tag:{tracker.current_event or '-'}"
                cv2.putText(vis, st_txt, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                            (0, 0, 255) if recording else (180, 180, 180), 2, cv2.LINE_AA)
                cv2.putText(vis, "space rec | 1:alert 2:drowsy 3:yawn 4:talk | q quit",
                            (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
                if not win_created:
                    cv2.namedWindow("Collect Data", cv2.WINDOW_NORMAL)
                    cv2.setWindowProperty("Collect Data", cv2.WND_PROP_TOPMOST, 1)
                    win_created = True
                cv2.imshow("Collect Data", vis)
                k = cv2.waitKey(1) & 0xFF
                if k == ord("q"):
                    break
                elif k == ord(" "):
                    recording = not recording
                elif chr(k) in SESSION_STATES:
                    tracker.set_event(SESSION_STATES[chr(k)], t)
                elif chr(k) in CONDITION_KEYS:
                    cond_tracker.set_event(CONDITION_KEYS[chr(k)], t)
    finally:
        end_t = time.monotonic() - t0 if not is_file else t
        tracker.close(end_t)
        cond_tracker.close(end_t)
        if tracker.intervals:
            tracker.write_csv(sessions_csv, col_name="event")
            print(f"Đã ghi {len(tracker.intervals)} khoảng nhãn phiên vào {sessions_csv}")
        if cond_tracker.intervals:
            cond_tracker.write_csv(conditions_csv, col_name="condition")
            print(f"Đã ghi {len(cond_tracker.intervals)} khoảng điều kiện vào {conditions_csv}")
        cap.release()
        detector.close()
        cv2.destroyAllWindows()

    print(f"Hoàn tất capture: đã lưu {saved_count} ảnh/nhãn.")
    return 0


def _run_uncertain(args: argparse.Namespace, cfg: Config) -> int:
    from drowsy.detectors.mediapipe_backend import MediaPipeDetector
    from drowsy.detectors.yolo_backend import YoloDetector

    session = args.session or f"uncertain_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out_root = Path(args.out or cfg.collect.out_dir)
    img_dir = out_root / "images" / session
    lbl_dir = out_root / "labels" / session
    manifest_csv = out_root / f"manifest_{session}.csv"

    print(f"[ACTIVE LEARNING] Chế độ uncertain | Phiên: {session}")
    print(f"  - Ảnh lưu tại     : {img_dir.resolve()}")
    print(f"  - Nhãn lưu tại    : {lbl_dir.resolve()}")
    print(f"  - Manifest lưu tại: {manifest_csv.resolve()}")

    source: int | str = int(args.source) if str(args.source).isdigit() else args.source
    cap = _open_video(source, cfg)
    if not cap.isOpened():
        print(f"Lỗi: không mở được nguồn video/camera: {source}", file=sys.stderr)
        return 1

    try:
        yolo_det = YoloDetector(cfg.yolo)
    except Exception as exc:
        cap.release()
        print(f"Lỗi: không nạp được model YOLO ({exc}). Hãy train và đặt models/best.pt trước.", file=sys.stderr)
        return 1

    mp_det = MediaPipeDetector(cfg.mediapipe) if not args.no_mediapipe else None
    low = args.low if args.low is not None else cfg.collect.uncertain_low
    high = args.high if args.high is not None else cfg.collect.uncertain_high
    max_pm = args.max_per_minute if args.max_per_minute is not None else cfg.collect.max_per_minute
    saved_times: deque = deque()
    saved_count = 0
    manifest_rows: List[Tuple[str, float, str]] = []
    t0 = time.monotonic()
    is_file = not isinstance(source, int)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0 if is_file else (time.monotonic() - t0)
            y_obs = yolo_det.detect(frame, t)
            m_obs = mp_det.detect(frame, t) if mp_det is not None else None
            reasons = check_uncertain(
                y_obs.boxes, y_obs, m_obs, low=low, high=high, conflict_conf=cfg.collect.conflict_conf
            )
            while saved_times and t - saved_times[0] > 60.0:
                saved_times.popleft()
            if reasons and len(saved_times) < max_pm:
                h, w = frame.shape[:2]
                lines = boxes_to_yolo_lines(y_obs.boxes, w, h, min_size=cfg.collect.min_box_size_norm)
                stem = format_frame_stem(session, saved_count + 1)
                _save_sample(img_dir, lbl_dir, stem, frame, lines)
                saved_times.append(t)
                saved_count += 1
                manifest_rows.append((f"{stem}.jpg", t, "|".join(reasons)))
    finally:
        cap.release()
        yolo_det.close()
        if mp_det is not None:
            mp_det.close()

    if manifest_rows:
        manifest_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(manifest_csv, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["filename", "t", "reasons"])
            for fn, ts, rsn in manifest_rows:
                w.writerow([fn, f"{ts:.3f}", rsn])
    print(f"Hoàn tất uncertain: đã lưu {saved_count} khung hình không chắc chắn.")
    return 0


def _run_falsealarm(args: argparse.Namespace, cfg: Config) -> int:
    from scripts.evaluate_events import evaluate_log, load_labels_csv, load_log_csv

    if not args.log or not args.labels or not args.video:
        print("Lỗi: --mode falsealarm yêu cầu đủ --log, --labels và --video.", file=sys.stderr)
        return 2

    out_root = Path(args.out or cfg.collect.out_dir) / "hard_negatives"
    img_dir = out_root / "images"
    lbl_dir = out_root / "labels"
    print(f"[HARD NEGATIVES] Trích các đoạn báo nhầm (FP) từ {args.video}")
    print(f"  - Ảnh lưu tại : {img_dir.resolve()}")
    print(f"  - Nhãn lưu tại: {lbl_dir.resolve()}")

    rows = load_log_csv(args.log)
    labels = load_labels_csv(args.labels)
    match, _ = evaluate_log(rows, labels, min_level=Level.WARNING)
    if not match.fp_preds:
        print("Không có đoạn FP nào để trích.")
        return 0

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"Lỗi: không mở được video {args.video}", file=sys.stderr)
        return 1

    mp_det = None
    if args.keep_pseudo:
        from drowsy.detectors.mediapipe_backend import MediaPipeDetector
        mp_det = MediaPipeDetector(cfg.mediapipe)

    every = max(1, args.every if args.every is not None else cfg.collect.every)
    saved_count = 0
    frame_idx = 0
    session = args.session or Path(args.video).stem

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            in_fp = any(fp.start_s <= t <= fp.end_s for fp in match.fp_preds)
            if in_fp and frame_idx % every == 0:
                h, w = frame.shape[:2]
                lines: List[str] = []
                if mp_det is not None:
                    obs = mp_det.detect(frame, t)
                    lines = boxes_to_yolo_lines(obs.boxes, w, h, min_size=cfg.collect.min_box_size_norm)
                stem = format_frame_stem(f"fp_{session}", saved_count + 1)
                _save_sample(img_dir, lbl_dir, stem, frame, lines)
                saved_count += 1
            frame_idx += 1
    finally:
        cap.release()
        if mp_det is not None:
            mp_det.close()

    print(f"Hoàn tất falsealarm: đã trích {saved_count} khung hình từ {len(match.fp_preds)} đoạn FP.")
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Thu thập dữ liệu, pseudo-label và active learning cho YOLO")
    ap.add_argument("--mode", choices=["capture", "uncertain", "falsealarm"], required=True)
    ap.add_argument("--i-consent", action="store_true",
                    help="BẮT BUỘC: xác nhận người được ghi hình đã đồng ý lưu ảnh/video")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--source", default="0", help="Chỉ số camera (0,1,...) hoặc đường dẫn video")
    ap.add_argument("--session", help="Tên phiên thu dữ liệu (dùng làm tiền tố tên file)")
    ap.add_argument("--out", help="Thư mục gốc lưu dữ liệu (mặc định: datasets/raw)")
    ap.add_argument("--every", type=int, help="Lưu mỗi N khung hình")
    ap.add_argument("--blur-background", action="store_true", help="Làm mờ nền ngoài vùng mặt")
    ap.add_argument("--condition", default="normal", help="Điều kiện mặc định ghi vào conditions.csv (vd: normal/night/glasses)")
    ap.add_argument("--no-display", action="store_true", help="Chạy không cửa sổ hiển thị")
    # Tham số cho uncertain
    ap.add_argument("--low", type=float, help="Ngưỡng conf thấp cho active learning")
    ap.add_argument("--high", type=float, help="Ngưỡng conf cao cho active learning")
    ap.add_argument("--max-per-minute", type=int, help="Giới hạn số khung lưu mỗi phút")
    ap.add_argument("--no-mediapipe", action="store_true", help="Không so sánh với MediaPipe ở chế độ uncertain")
    # Tham số cho falsealarm
    ap.add_argument("--log", help="File log CSV cho chế độ falsealarm")
    ap.add_argument("--labels", help="File nhãn sự kiện CSV cho chế độ falsealarm")
    ap.add_argument("--video", help="File video gốc cho chế độ falsealarm")
    ap.add_argument("--keep-pseudo", action="store_true", help="Ghi pseudo-label MediaPipe thay vì nhãn rỗng")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if not args.i_consent:
        print(
            "Từ chối chạy: phải truyền cờ `--i-consent` để xác nhận người được ghi hình đã đồng ý "
            "lưu ảnh/dữ liệu vào ổ đĩa.",
            file=sys.stderr,
        )
        return 2

    cfg = load_config(args.config)
    if args.mode == "capture":
        return _run_capture(args, cfg)
    if args.mode == "uncertain":
        return _run_uncertain(args, cfg)
    if args.mode == "falsealarm":
        return _run_falsealarm(args, cfg)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
