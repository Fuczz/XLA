"""Giao diện Dashboard Streamlit cho hệ thống phát hiện buồn ngủ của tài xế.

Cài đặt:
    pip install -r requirements-dashboard.txt
Chạy:
    streamlit run dashboard/streamlit_app.py
"""
from __future__ import annotations

import sys
import tempfile
import time
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import cv2

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from drowsy.config import Config, load_config
from drowsy.monitor import Level, State
from drowsy.profiles import delete_profile, list_profiles, load_profile, save_profile, validate_profile_name
from drowsy.report import list_reports, load_report_json, render_report_html
from drowsy.session import DetectionSession, FrameResult


# --- Các hàm thuần (tách riêng khỏi Streamlit để dễ kiểm thử) ---

class HistoryBuffer:
    """Bộ đệm cuộn lưu tối đa `maxlen` mẫu cho biểu đồ thời gian thực (EAR, PERCLOS, pitch)."""

    def __init__(self, maxlen: int = 180):
        self.ear: Deque[Optional[float]] = deque(maxlen=maxlen)
        self.perclos: Deque[Optional[float]] = deque(maxlen=maxlen)
        self.pitch: Deque[Optional[float]] = deque(maxlen=maxlen)

    def append(self, res: FrameResult) -> None:
        self.ear.append(res.obs.eye_score)
        self.perclos.append(None if res.state.perclos is None else round(res.state.perclos * 100.0, 1))
        self.pitch.append(res.obs.head_pitch)

    def clear(self) -> None:
        self.ear.clear()
        self.perclos.clear()
        self.pitch.clear()

    def as_chart_dict(self) -> Dict[str, List[float]]:
        """Trả dữ liệu dạng dict số thực cho biểu đồ đường."""
        return {
            "EAR": [0.0 if v is None else float(v) for v in self.ear],
            "PERCLOS (%)": [0.0 if v is None else float(v) for v in self.perclos],
            "Pitch (độ)": [0.0 if v is None else float(v) for v in self.pitch],
        }


def banner_info(state: State, fault_reason: Optional[str] = None) -> Tuple[str, str]:
    """Trả về (màu nền hex, tiêu đề tiếng Việt) cho banner cảnh báo."""
    if fault_reason:
        return "#7e22ce", f"LỖI HỆ THỐNG — {fault_reason}"
    reasons = ", ".join(state.reasons) if state.reasons else "Tỉnh táo"
    if state.level == Level.DANGER:
        return "#dc2626", f"NGUY HIỂM (DANGER) — {reasons}"
    if state.level == Level.WARNING:
        return "#ea580c", f"CẢNH BÁO (WARNING) — {reasons}"
    return "#16a34a", f"BÌNH THƯỜNG (OK) — {reasons}"


def format_metrics_dict(res: FrameResult) -> Dict[str, str]:
    """Định dạng bảng chỉ số hiển thị trực tiếp."""
    st = res.state
    return {
        "Điểm buồn ngủ": f"{st.score:.0f}/100",
        "Nhắm mắt (s)": f"{st.closed_s:.1f}",
        "PERCLOS": "n/a" if st.perclos is None else f"{st.perclos * 100:.0f}%",
        "Chớp mắt / phút": "n/a" if st.blink_rate is None else f"{st.blink_rate:.0f}",
        "Chớp chậm (1p)": str(st.slow_blink_count),
        "Số ngáp (5p)": str(st.yawn_count),
        "Số lần gật (1p)": str(st.nod_count),
        "FPS": f"{res.fps:.1f}",
    }


def run_app() -> None:
    try:
        import streamlit as st
    except ImportError:
        print(
            "Chưa cài đặt Streamlit. Hãy chạy:\n"
            "    pip install -r requirements-dashboard.txt",
            file=sys.stderr,
        )
        raise SystemExit(1)

    st.set_page_config(page_title="Giám sát buồn ngủ tài xế", layout="wide")
    st.title("Hệ thống Phát hiện Buồn ngủ của Tài xế")

    # Khởi tạo trạng thái phiên Streamlit
    if "cfg" not in st.session_state:
        st.session_state.cfg = load_config("configs/default.yaml")
    if "running" not in st.session_state:
        st.session_state.running = False
    if "session" not in st.session_state:
        st.session_state.session = None
    if "history" not in st.session_state:
        st.session_state.history = HistoryBuffer(maxlen=180)
    if "active_profile" not in st.session_state:
        st.session_state.active_profile = ""
    if "temp_video_path" not in st.session_state:
        st.session_state.temp_video_path = None
    if "alert_events" not in st.session_state:
        st.session_state.alert_events = []
    if "exported_video_bytes" not in st.session_state:
        st.session_state.exported_video_bytes = None

    cfg: Config = st.session_state.cfg

    # --- SIDEBAR ---
    with st.sidebar:
        st.header("Cấu hình & Điều khiển")

        # Hồ sơ người dùng
        st.subheader("Hồ sơ tài xế")
        profiles = ["(Mặc định)"] + list_profiles()
        sel_profile = st.selectbox("Chọn hồ sơ", profiles, index=0)
        col_p1, col_p2 = st.columns(2)
        if col_p1.button("Nạp hồ sơ") and sel_profile != "(Mặc định)":
            st.session_state.cfg = load_profile(sel_profile, base_cfg=load_config("configs/default.yaml"))
            st.session_state.active_profile = sel_profile
            st.success(f"Đã nạp hồ sơ: {sel_profile}")
            st.rerun()
        if col_p2.button("Xóa hồ sơ") and sel_profile != "(Mặc định)":
            delete_profile(sel_profile)
            if st.session_state.active_profile == sel_profile:
                st.session_state.active_profile = ""
            st.warning(f"Đã xóa hồ sơ: {sel_profile}")
            st.rerun()

        new_profile_name = st.text_input("Tên hồ sơ để lưu", value=st.session_state.active_profile)
        if st.button("Lưu hồ sơ"):
            try:
                safe = validate_profile_name(new_profile_name.strip())
                save_profile(safe, cfg)
                st.session_state.active_profile = safe
                st.success(f"Đã lưu hồ sơ: profiles/{safe}.yaml")
            except ValueError as exc:
                st.error(str(exc))

        st.divider()
        # Nguồn & Backend
        src_mode = st.radio("Nguồn đầu vào", ["Webcam", "Tải video lên"], horizontal=True)
        source_val: int | str = 0
        if src_mode == "Webcam":
            source_val = int(st.number_input("Chỉ số camera", min_value=0, max_value=10, value=0, step=1))
        else:
            uploaded = st.file_uploader("Chọn file video (.mp4, .avi)", type=["mp4", "avi", "mov", "mkv"])
            if uploaded is not None:
                tmp = tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded.name).suffix)
                tmp.write(uploaded.read())
                tmp.close()
                st.session_state.temp_video_path = tmp.name
            source_val = st.session_state.temp_video_path or ""

        backends = ["yolo", "onnx", "mediapipe"]
        cur_b_idx = backends.index(cfg.backend) if cfg.backend in backends else 0
        cfg.backend = st.selectbox("Backend nhận diện", backends, index=cur_b_idx)

        if cfg.backend == "onnx" and Path("models/best_320.onnx").exists():
            onnx_mode = st.radio(
                "Tốc độ ONNX",
                ["Nhanh CPU (320×320)", "Chuẩn (640×640)"],
                index=0 if cfg.onnx.imgsz <= 320 else 1,
                horizontal=True,
            )
            if onnx_mode.startswith("Nhanh"):
                cfg.onnx.weights = "models/best_320.onnx"
                cfg.onnx.imgsz = 320
            else:
                cfg.onnx.weights = "models/best.onnx"
                cfg.onnx.imgsz = 640

        # Tùy chọn nâng cao (Hybrid tư thế đầu, CLAHE ban đêm, làm mượt, xuất video)
        st.subheader("Tùy chọn nâng cao")
        if cfg.backend in ("yolo", "onnx"):
            hp_cur = cfg.yolo.head_pose if cfg.backend == "yolo" else cfg.onnx.head_pose
            hp_on = st.checkbox("Tư thế đầu Hybrid (gật gù / quay đầu)", value=bool(hp_cur))
            if cfg.backend == "yolo":
                cfg.yolo.head_pose = hp_on
            else:
                cfg.onnx.head_pose = hp_on
        cfg.lighting.enabled = st.checkbox("Tăng sáng ban đêm (CLAHE)", value=bool(cfg.lighting.enabled))
        cfg.smoothing.enabled = st.checkbox("Làm mượt khung hình (Smoothing)", value=bool(cfg.smoothing.enabled))
        export_video_opt = False
        if src_mode == "Tải video lên":
            export_video_opt = st.checkbox("Xuất video kết quả (.mp4)", value=True)

        # Thanh trượt ngưỡng
        st.subheader("Ngưỡng cảnh báo")
        if cfg.backend == "mediapipe":
            cfg.mediapipe.ear_thresh = st.slider("Ngưỡng EAR (nhắm mắt)", 0.10, 0.35, float(cfg.mediapipe.ear_thresh), 0.01)
            cfg.mediapipe.mar_thresh = st.slider("Ngưỡng MAR (ngáp)", 0.30, 1.00, float(cfg.mediapipe.mar_thresh), 0.02)
        else:
            conf_map = cfg.yolo.conf if cfg.backend == "yolo" else cfg.onnx.conf
            conf_map["eye_closed"] = st.slider("Conf eye_closed", 0.10, 0.90, float(conf_map["eye_closed"]), 0.05)
            conf_map["yawn"] = st.slider("Conf yawn", 0.10, 0.90, float(conf_map["yawn"]), 0.05)

        cfg.temporal.warn_closed_s = st.slider("Nhắm mắt WARNING (s)", 0.5, 3.0, float(cfg.temporal.warn_closed_s), 0.1)
        cfg.temporal.danger_closed_s = st.slider("Nhắm mắt DANGER (s)", 1.0, 5.0, float(cfg.temporal.danger_closed_s), 0.1)
        cfg.temporal.perclos_warn = st.slider("PERCLOS WARNING", 0.05, 0.50, float(cfg.temporal.perclos_warn), 0.01)
        cfg.temporal.perclos_danger = st.slider("PERCLOS DANGER", 0.10, 0.70, float(cfg.temporal.perclos_danger), 0.01)
        cfg.temporal.nod_pitch_deg = st.slider("Góc cúi đầu gật (độ)", 10.0, 45.0, float(cfg.temporal.nod_pitch_deg), 1.0)
        cfg.temporal.distract_yaw_deg = st.slider("Góc quay mất tập trung (độ)", 15.0, 60.0, float(cfg.temporal.distract_yaw_deg), 1.0)

        mute_toggle = st.checkbox("Tắt âm thanh cảnh báo", value=not cfg.alert.sound)
        cfg.alert.sound = not mute_toggle

        st.divider()
        c1, c2 = st.columns(2)
        start_btn = c1.button("Bắt đầu", type="primary", use_container_width=True)
        stop_btn = c2.button("Dừng", use_container_width=True)
        c3, c4 = st.columns(2)
        calib_btn = c3.button("Hiệu chỉnh 6s", use_container_width=True)
        ack_btn = c4.button("Tạm dừng âm (Ack)", use_container_width=True)

    # Xử lý nút điều khiển
    if stop_btn and st.session_state.session is not None:
        rep = st.session_state.session.save_report()
        st.session_state.session.close()
        st.session_state.session = None
        st.session_state.running = False
        if rep is not None:
            st.toast(f"Đã lưu báo cáo chuyến đi: {rep.name}")

    if start_btn and not st.session_state.running:
        if src_mode == "Tải video lên" and not source_val:
            st.error("Vui lòng tải lên một file video trước khi bấm Bắt đầu.")
        else:
            try:
                sess = DetectionSession(
                    cfg, source=source_val,
                    profile_name=st.session_state.active_profile or None,
                    record_report=True,
                )
                if not sess.open():
                    sess.close()
                    st.error(f"Không mở được camera/nguồn video: {source_val}. Vui lòng kiểm tra kết nối thiết bị.")
                else:
                    st.session_state.session = sess
                    st.session_state.history.clear()
                    st.session_state.alert_events = []
                    st.session_state.exported_video_bytes = None
                    st.session_state.running = True
            except Exception as exc:
                st.error(f"Không thể khởi tạo phiên giám sát: {exc}")

    if calib_btn and st.session_state.session is not None:
        if st.session_state.session.start_calibration():
            st.toast("Đang hiệu chỉnh 6 giây — hãy nhìn thẳng và ngậm miệng.")
        else:
            st.warning("Backend YOLO không hỗ trợ hiệu chỉnh EAR/MAR.")

    if ack_btn and st.session_state.session is not None:
        st.session_state.session.acknowledge()
        st.toast(f"Đã tạm dừng âm thanh {cfg.alert.ack_pause_s:.0f} giây.")

    # --- KHU VỰC CHÍNH: 2 TAB ---
    tab_live, tab_reports = st.tabs(["Giám sát trực tiếp", "Báo cáo"])

    with tab_live:
        banner_slot = st.empty()
        col_vid, col_stat = st.columns([2, 1])
        video_slot = col_vid.empty()
        metrics_slot = col_stat.empty()
        chart_slot = st.empty()
        events_slot = st.empty()

        if st.session_state.running and st.session_state.session is not None:
            sess: DetectionSession = st.session_state.session
            frame_i = 0
            prev_level = Level.OK
            writer = None
            out_vid_path = None
            try:
                while st.session_state.running:
                    res = sess.read_and_process(draw=True)
                    if res is None:
                        rep = sess.save_report()
                        sess.close()
                        st.session_state.session = None
                        st.session_state.running = False
                        if writer is not None:
                            writer.release()
                            writer = None
                            if out_vid_path and Path(out_vid_path).exists():
                                st.session_state.exported_video_bytes = Path(out_vid_path).read_bytes()
                        if rep is not None:
                            st.info(f"Kết thúc nguồn video. Đã lưu báo cáo: {rep.name}")
                        break

                    if export_video_opt and sess.is_file:
                        if writer is None:
                            fh, fw = res.frame_bgr.shape[:2]
                            vid_fps = (sess.cap.get(cv2.CAP_PROP_FPS) if sess.cap is not None else 0.0) or 20.0
                            tmp_out = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
                            out_vid_path = tmp_out.name
                            tmp_out.close()
                            writer = cv2.VideoWriter(
                                out_vid_path, cv2.VideoWriter_fourcc(*"mp4v"), float(vid_fps), (fw, fh)
                            )
                        writer.write(res.frame_bgr)

                    if res.state.level != Level.OK and res.state.level != prev_level:
                        st.session_state.alert_events.append({
                            "Thời điểm (s)": round(res.t, 2),
                            "Mức": res.state.level.name,
                            "Lý do": ", ".join(res.state.reasons),
                            "Điểm": f"{res.state.score:.0f}/100",
                        })
                    prev_level = res.state.level

                    bg, text = banner_info(res.state, res.fault_reason)
                    banner_slot.markdown(
                        f'<div style="background:{bg};color:white;padding:12px 16px;border-radius:8px;'
                        f'font-weight:700;font-size:18px;margin-bottom:10px;">{text}</div>',
                        unsafe_allow_html=True,
                    )
                    rgb = cv2.cvtColor(res.frame_bgr, cv2.COLOR_BGR2RGB)
                    video_slot.image(rgb, channels="RGB", use_column_width=True)

                    st.session_state.history.append(res)
                    if frame_i % 3 == 0:
                        metrics_slot.table(format_metrics_dict(res))
                    if frame_i % 6 == 0:
                        chart_slot.line_chart(st.session_state.history.as_chart_dict(), height=200)
                        if st.session_state.alert_events:
                            events_slot.dataframe(st.session_state.alert_events[-15:], use_container_width=True)
                    frame_i += 1
                    time.sleep(0.01)
            finally:
                if writer is not None:
                    writer.release()
        else:
            banner_slot.info("Nhấn **Bắt đầu** ở thanh bên trái để mở camera hoặc phân tích video.")
            if st.session_state.alert_events:
                st.subheader("Lịch sử cảnh báo phiên gần nhất")
                events_slot.dataframe(st.session_state.alert_events, use_container_width=True)
            if st.session_state.exported_video_bytes:
                st.download_button(
                    "Tải video kết quả đã vẽ khung (.mp4)",
                    data=st.session_state.exported_video_bytes,
                    file_name="drowsy_annotated_result.mp4",
                    mime="video/mp4",
                )

    with tab_reports:
        st.subheader("Lịch sử báo cáo chuyến đi (`reports/*.json`)")
        rep_files = list_reports()
        if not rep_files:
            st.info("Chưa có báo cáo nào. Khi dừng một phiên giám sát, báo cáo sẽ xuất hiện tại đây.")
        else:
            chosen = st.selectbox("Chọn báo cáo", rep_files, format_func=lambda p: p.name)
            if chosen is not None:
                summary = load_report_json(chosen)
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Thời lượng (s)", f"{summary.get('duration_s', 0):.1f}")
                c2.metric("Cảnh báo WARNING", summary.get("counts", {}).get("WARNING", 0))
                c3.metric("Cảnh báo DANGER", summary.get("counts", {}).get("DANGER", 0))
                peak = summary.get("peak_window")
                c4.metric("Khung giờ cao điểm", f"{peak['count']} lần" if peak else "0")

                html_doc = render_report_html(summary)
                st.download_button(
                    "Tải báo cáo HTML (tự chứa)",
                    data=html_doc.encode("utf-8"),
                    file_name=chosen.with_suffix(".html").name,
                    mime="text/html",
                )
                if summary.get("events"):
                    st.dataframe(summary["events"], use_container_width=True)


if __name__ == "__main__":
    run_app()
