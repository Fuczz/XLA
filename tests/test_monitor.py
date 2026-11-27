"""Kiểm thử logic thời gian bằng dữ liệu giả lập (không cần camera/model).  Chạy: python tests/test_monitor.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from drowsy.config import TemporalCfg
from drowsy.detectors.base import Observation
from drowsy.monitor import DrowsinessMonitor, Level

FPS = 30


def run(events, seconds, cfg=None):
    """events(t) -> (eyes_closed, mouth_open, face_found). Trả về (danh sách level, state cuối)."""
    mon = DrowsinessMonitor(cfg or TemporalCfg())
    levels, st = [], None
    for i in range(int(seconds * FPS)):
        t = i / FPS
        closed, mouth, face = events(t)
        st = mon.update(Observation(t, face, closed if face else None, mouth if face else None))
        levels.append(st.level)
    return levels, st


def test_normal_blinks_do_not_alert():
    # chớp mắt 0.2s mỗi 4s, 60s liên tục
    levels, st = run(lambda t: ((t % 4) < 0.2, False, True), 60)
    assert max(levels) == Level.OK, st
    assert st.blink_rate is not None and 10 <= st.blink_rate <= 18


def test_long_closure_triggers_danger():
    levels, st = run(lambda t: (5 <= t < 8, False, True), 12)
    assert Level.WARNING in levels and Level.DANGER in levels


def test_single_frame_glitch_does_not_break_closure():
    # nhắm mắt 5-8s nhưng có khung "mở" nhiễu mỗi 0.5s
    levels, _ = run(lambda t: (5 <= t < 8 and int(t * FPS) % 15 != 0, False, True), 12)
    assert Level.DANGER in levels


def test_talking_is_not_yawning():
    # há miệng 0.4s rồi ngậm, lặp lại: giống nói chuyện
    levels, st = run(lambda t: (False, (t % 1.0) < 0.4, True), 20)
    assert max(levels) == Level.OK and st.yawn_count == 0


def test_two_yawns_warn():
    levels, st = run(lambda t: (False, (3 <= t < 5.5) or (10 <= t < 12.5), True), 16)
    assert st.yawn_count == 2 and Level.WARNING in levels


def test_hysteresis_holds_then_clears():
    levels, _ = run(lambda t: (5 <= t < 7.5, False, True), 20)
    i_danger = levels.index(Level.DANGER)
    # Sau khi mở mắt lại (7.5s), mức phải còn giữ ~clear_s rồi mới hạ
    t_clear = next(i for i in range(i_danger, len(levels)) if levels[i] == Level.OK) / FPS
    assert 7.5 + 2.5 <= t_clear <= 7.5 + 4.5, t_clear


def test_no_face_warns():
    levels, st = run(lambda t: (False, False, t < 5), 12)
    assert Level.WARNING in levels


def _run_pose(events, seconds, cfg=None, pitch0=0.0, yaw0=0.0):
    """events(t) -> (eyes_closed, mouth_open, face_found, pitch, yaw)."""
    mon = DrowsinessMonitor(cfg or TemporalCfg(), pitch0=pitch0, yaw0=yaw0)
    states = []
    for i in range(int(seconds * FPS)):
        t = i / FPS
        closed, mouth, face, pitch, yaw = events(t)
        obs = Observation(
            t, face, closed if face else None, mouth if face else None,
            head_pitch=pitch if face else None, head_yaw=yaw if face else None,
        )
        states.append(mon.update(obs))
    return states


def test_repeated_head_nods_warn():
    # 3 lần gật đầu (mỗi lần cúi 0.8s >= nod_min_s=0.4s), kể cả khi eyes_closed=None
    def ev(t):
        nod = (2 <= t < 2.8) or (6 <= t < 6.8) or (10 <= t < 10.8)
        return (None, False, True, 25.0 if nod else 0.0, 0.0)

    states = _run_pose(ev, 14)
    assert any(s.level == Level.WARNING and "HEAD_NOD" in s.reasons for s in states)
    assert states[-1].nod_count == 3


def test_prolonged_head_down_danger():
    # Cúi đầu liên tục 5s (>= head_down_danger_s=4.0s), mắt bị kính che (eyes_closed=None)
    states = _run_pose(lambda t: (None, False, True, 26.0 if 2 <= t < 7 else 0.0, 0.0), 10)
    assert any(s.level == Level.WARNING and "HEAD_NOD" in s.reasons for s in states)
    assert any(s.level == Level.DANGER and "HEAD_NOD" in s.reasons for s in states)


def test_distracted_look_away_warns():
    # Quay ngang 5s (|yaw| >= 35 độ, >= distract_warn_s=3.0s) -> WARNING với reason DISTRACTED
    states = _run_pose(lambda t: (False, False, True, 0.0, 42.0 if 2 <= t < 7 else 0.0), 10)
    assert any(s.level == Level.WARNING and "DISTRACTED" in s.reasons for s in states)
    assert all(s.level != Level.DANGER for s in states)


def test_brief_head_turn_does_not_alert():
    # Quay đầu thoáng 1 giây (nhìn gương chiếu hậu) -> không cảnh báo
    states = _run_pose(lambda t: (False, False, True, 0.0, -45.0 if 3 <= t < 4 else 0.0), 10)
    assert all(s.level == Level.OK for s in states)


def test_head_none_preserves_legacy_behavior():
    # Khi head_pitch/head_yaw là None (như backend YOLO), mọi trường đầu bằng 0 và logic mắt không đổi
    states = _run_pose(lambda t: (4 <= t < 6.5, False, True, None, None), 12)
    assert any(s.level == Level.DANGER and "EYES_CLOSED" in s.reasons for s in states)
    assert all(s.nod_count == 0 and s.head_down_s == 0.0 and s.distracted_s == 0.0 for s in states)


def test_relative_pose_with_calibration_offset():
    # Trung tính pitch0 = 10 độ: cúi tới 25 độ (tương đối 15 < 20) không cảnh báo; tới 32 độ (tương đối 22 >= 20) -> cảnh báo
    s_ok = _run_pose(lambda t: (False, False, True, 25.0 if 2 <= t < 5 else 10.0, 0.0), 8, pitch0=10.0)
    assert all(s.level == Level.OK for s in s_ok)
    s_warn = _run_pose(lambda t: (False, False, True, 32.0 if 2 <= t < 5 else 10.0, 0.0), 8, pitch0=10.0)
    assert any(s.level == Level.WARNING and "HEAD_NOD" in s.reasons for s in s_warn)


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("PASS", fn.__name__)
    print(f"{len(fns)} test OK")
