"""Ứng dụng webcam / video. Chạy:  python -m drowsy  [--backend mediapipe|yolo] [--source 0|video.mp4] [--profile ten]

Phím tắt: q thoát | c hiệu chỉnh | s lưu cấu hình/hồ sơ | x tắt/bật âm | a tạm dừng âm | j/k ngưỡng mắt -/+ | u/i ngưỡng miệng -/+
(Overlay dùng chữ không dấu vì cv2.putText không vẽ được tiếng Việt có dấu.)
"""
from __future__ import annotations

import argparse
import csv
import sys
import time

import cv2

from .config import load_config
from .profiles import load_profile
from .session import (
    BOX_COLORS,
    COLORS,
    DetectionSession,
    build_detector,
    draw_overlay as draw,
    format_backend_summary,
    open_capture,
    put_text as put,
)

LOG_COLUMNS = [
    "t", "face", "eyes_closed", "mouth_open", "eye_score", "level",
    "perclos", "closed_s", "yawns", "reasons", "pitch", "yaw",
    "slow_blinks", "blink_dur_mean", "occlusion", "score",
]


def format_log_row(t: float, obs, state) -> list:
    """Định dạng một dòng log CSV nhất quán: bool -> 1/0/rỗng, cột mới luôn thêm ở cuối."""
    def _opt_bool(val):
        return "" if val is None else int(bool(val))

    return [
        f"{t:.3f}",
        int(obs.face_found),
        _opt_bool(obs.eyes_closed),
        _opt_bool(obs.mouth_open),
        "" if obs.eye_score is None else f"{obs.eye_score:.4f}",
        state.level.name,
        "" if state.perclos is None else f"{state.perclos:.4f}",
        f"{state.closed_s:.2f}",
        state.yawn_count,
        "|".join(state.reasons),
        "" if obs.head_pitch is None else f"{obs.head_pitch:.2f}",
        "" if obs.head_yaw is None else f"{obs.head_yaw:.2f}",
        state.slow_blink_count,
        "" if state.blink_dur_mean is None else f"{state.blink_dur_mean:.3f}",
        state.occlusion.value,
        f"{state.score:.1f}",
    ]


def adjust(cfg, which: str, sign: int) -> None:
    if cfg.backend == "mediapipe":
        m = cfg.mediapipe
        if which == "eye":
            m.ear_thresh = round(min(0.40, max(0.05, m.ear_thresh + 0.01 * sign)), 3)
        else:
            m.mar_thresh = round(min(1.2, max(0.2, m.mar_thresh + 0.02 * sign)), 3)
    else:
        key = "eye_closed" if which == "eye" else "yawn"
        cfg.yolo.conf[key] = round(min(0.95, max(0.05, cfg.yolo.conf[key] + 0.05 * sign)), 2)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Phát hiện buồn ngủ của tài xế")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--profile", help="tên hồ sơ tài xế trong profiles/<tên>.yaml")
    ap.add_argument("--backend", choices=["mediapipe", "yolo", "onnx"])
    ap.add_argument("--source", help="chỉ số camera (0,1,..) hoặc đường dẫn video")
    ap.add_argument("--no-sound", action="store_true")
    ap.add_argument("--no-display", action="store_true", help="chạy không giao diện (hữu ích khi đánh giá video)")
    ap.add_argument("--log", help="ghi log CSV từng khung hình")
    ap.add_argument("--report", action="store_true", help="lưu báo cáo chuyến đi JSON vào reports/")
    ap.add_argument("--lang", choices=["en", "vi"], help="ngôn ngữ giao diện (mặc định theo config)")
    ap.add_argument("--save-clips", action="store_true", help="bật ghi clip DANGER (phải kèm --i-consent)")
    ap.add_argument("--i-consent", action="store_true", help="xác nhận sự đồng ý của người được ghi hình")
    ap.add_argument("--clip-blur-face", action="store_true", help="làm mờ vùng mặt trong clip sự kiện")
    ap.add_argument("--clip-retention-days", type=int, help="số ngày giữ clip cũ")
    ap.add_argument("--clip-max-gb", type=float, help="dung lượng tối đa (GB) cho thư mục clips")
    ap.add_argument("--notify-dry-run", action="store_true", help="chỉ in payload thông báo ra màn hình")
    ap.add_argument("--profile-perf", nargs="?", const="profile.json", default=None,
                    help="bật đo hiệu năng từng chặng và ghi JSON khi thoát (mặc định: profile.json)")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    if args.profile:
        try:
            cfg = load_profile(args.profile, base_cfg=cfg)
            print(f"[profile] đã nạp hồ sơ: {args.profile}")
        except FileNotFoundError:
            print(f"[profile] chưa có hồ sơ '{args.profile}', dùng ngưỡng mặc định (nhấn 's' để lưu).")
        except ValueError as exc:
            sys.exit(f"Lỗi tên hồ sơ: {exc}")

    if args.backend:
        cfg.backend = args.backend
    source = cfg.source
    if args.source is not None:
        source = int(args.source) if args.source.isdigit() else args.source
    if args.no_sound:
        cfg.alert.sound = False
    if args.lang:
        cfg.ui.language = args.lang
    if args.notify_dry_run:
        cfg.notify.dry_run = True
    if args.profile_perf:
        cfg.profiler.enabled = True
        cfg.profiler.out_path = args.profile_perf

    clip_consent = False
    if args.save_clips:
        if not args.i_consent:
            print("[CLIPS] Bỏ qua ghi clip: phải truyền ĐỒNG THỜI --save-clips và --i-consent.", file=sys.stderr)
            cfg.clip.enabled = False
        else:
            cfg.clip.enabled = True
            clip_consent = True
            if args.clip_blur_face:
                cfg.clip.blur_face = True
            if args.clip_retention_days is not None:
                cfg.clip.retention_days = args.clip_retention_days
            if args.clip_max_gb is not None:
                cfg.clip.max_gb = args.clip_max_gb
    else:
        cfg.clip.enabled = False

    print(format_backend_summary(cfg))
    session = DetectionSession(
        cfg, source=source, profile_name=args.profile, record_report=args.report, clip_consent=clip_consent,
    )
    if not session.open():
        session.close()
        sys.exit(f"Không mở được nguồn video: {source}")

    log_f = log_w = None
    if args.log:
        log_f = open(args.log, "w", newline="", encoding="utf-8")
        log_w = csv.writer(log_f)
        log_w.writerow(LOG_COLUMNS)

    try:
        while True:
            res = session.read_and_process(draw=not args.no_display)
            if res is None:
                break
            if res.calib_result is not None:
                print("[calib]", res.calib_result.get("error", res.calib_result))
            if log_w:
                log_w.writerow(format_log_row(res.t, res.obs, res.state))

            if not args.no_display:
                cv2.imshow("Drowsiness Detector", res.frame_bgr)
                k = cv2.waitKey(1) & 0xFF
                wall = time.monotonic()
                if k == ord("q"):
                    break
                elif k == ord("c"):
                    if not session.start_calibration(wall):
                        print("[calib] backend yolo không dùng hiệu chỉnh EAR; hãy chỉnh ngưỡng bằng j/k/u/i")
                elif k == ord("s"):
                    saved_p = session.save_active_config(args.config)
                    print(f"[config] đã lưu {saved_p}")
                elif k == ord("x"):
                    session.alerter.muted = not session.alerter.muted
                elif k == ord("a"):
                    session.acknowledge(wall)
                    print(f"[alert] đã tạm dừng âm thanh {cfg.alert.ack_pause_s:.0f}s (DANGER mới vẫn báo)")
                elif k == ord("r"):
                    session.rest_advisor.dismiss(wall)
                    print("[rest] đã bỏ qua gợi ý nghỉ ngơi")
                elif k == ord("j"):
                    adjust(cfg, "eye", -1)
                elif k == ord("k"):
                    adjust(cfg, "eye", +1)
                elif k == ord("u"):
                    adjust(cfg, "mouth", -1)
                elif k == ord("i"):
                    adjust(cfg, "mouth", +1)
    finally:
        rep_path = session.save_report()
        if rep_path is not None:
            print(f"[report] đã lưu báo cáo chuyến đi: {rep_path}")
        if session.profiler.enabled:
            print(session.profiler.format_summary())
            prof_p = session.profiler.save_json(cfg.profiler.out_path)
            print(f"[profiler] đã ghi {prof_p}")
        session.close()
        if log_f:
            log_f.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
