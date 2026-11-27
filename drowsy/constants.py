"""Định nghĩa lớp (class) dùng chung cho gán nhãn, huấn luyện và suy luận."""

CLASS_NAMES = [
    "face",          # 0 khuôn mặt tài xế
    "eye_open",      # 1 mắt mở
    "eye_closed",    # 2 mắt nhắm
    "mouth_closed",  # 3 miệng ngậm / nói chuyện bình thường
    "yawn",          # 4 miệng há rộng kiểu ngáp
]

# Bộ lớp mở rộng (Giai đoạn 6) cho kính & kính râm; KHÔNG đổi CLASS_NAMES để giữ tương thích model 5 lớp cũ
EXTENDED_CLASS_NAMES = CLASS_NAMES + [
    "glasses",       # 5 kính thường
    "sunglasses",    # 6 kính râm
]
