"""Bảng chuỗi đa ngôn ngữ (vi / en) dùng chung cho overlay CLI và Dashboard."""
from __future__ import annotations

from typing import Dict, List, Sequence

STRINGS: Dict[str, Dict[str, str]] = {
    "en": {
        "OK": "OK",
        "WARNING": "WARNING",
        "DANGER": "DANGER",
        "EYES_CLOSED": "EYES_CLOSED",
        "PERCLOS": "PERCLOS",
        "YAWNING": "YAWNING",
        "BLINK_RATE": "BLINK_RATE",
        "SLOW_BLINK": "SLOW_BLINK",
        "HEAD_NOD": "HEAD_NOD",
        "DISTRACTED": "DISTRACTED",
        "NO_FACE": "NO_FACE",
        "NO_FACE:CAMERA_BLOCKED": "CAMERA_BLOCKED",
        "NO_FACE:FACE_TURNED_AWAY": "FACE_TURNED_AWAY",
        "NO_FACE:FACE_LOST": "FACE_LOST",
        "EYES_OCCLUDED_SUNGLASSES": "SUNGLASSES",
        "EYES_NOT_MONITORED": "EYES_NOT_MONITORED",
        "SCORE": "SCORE",
        "SYSTEM FAULT": "SYSTEM FAULT",
        "REST_SUGGESTION": "Rest suggestion: please take a short break (press 'r' to dismiss)",
        "HELP_KEYS": "q quit | c calib | s save | x mute | a ack | r rest | j/k eye | u/i mouth",
    },
    "vi": {
        "OK": "BÌNH THƯỜNG",
        "WARNING": "CẢNH BÁO",
        "DANGER": "NGUY HIỂM",
        "EYES_CLOSED": "Nhắm mắt lâu",
        "PERCLOS": "Tỉ lệ nhắm mắt cao",
        "YAWNING": "Ngáp nhiều",
        "BLINK_RATE": "Chớp mắt bất thường",
        "SLOW_BLINK": "Chớp mắt chậm",
        "HEAD_NOD": "Gật gù / cúi đầu",
        "DISTRACTED": "Mất tập trung",
        "NO_FACE": "Không thấy mặt",
        "NO_FACE:CAMERA_BLOCKED": "Camera bị che / quá tối",
        "NO_FACE:FACE_TURNED_AWAY": "Quay mặt đi chỗ khác",
        "NO_FACE:FACE_LOST": "Mất dấu khuôn mặt",
        "EYES_OCCLUDED_SUNGLASSES": "Đeo kính râm (tạm bỏ qua mắt)",
        "EYES_NOT_MONITORED": "Mắt không được giám sát",
        "SCORE": "Điểm buồn ngủ cao",
        "SYSTEM FAULT": "LỖI HỆ THỐNG",
        "REST_SUGGESTION": "Gợi ý nghỉ ngơi: bạn nên dừng xe nghỉ vài phút (nhấn 'r' để bỏ qua)",
        "HELP_KEYS": "q thoát | c hiệu chỉnh | s lưu | x tắt âm | a tạm dừng | r bỏ gợi ý",
    },
}


def t(key: str, lang: str = "en") -> str:
    """Tra chuỗi theo ngôn ngữ `lang` ('vi'|'en'); thiếu khóa thì trả về khóa gốc, không lỗi."""
    table = STRINGS.get(lang, STRINGS["en"])
    if key in table:
        return table[key]
    return STRINGS["en"].get(key, key)


def translate_reasons(reasons: Sequence[str], lang: str = "en") -> List[str]:
    """Dịch danh sách mã lý do sang ngôn ngữ mục tiêu."""
    return [t(r, lang=lang) for r in reasons]
