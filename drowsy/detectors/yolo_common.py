"""Logic chuyển danh sách Box YOLO -> Observation dùng chung cho yolo_backend và onnx_backend."""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

from ..driver_select import DriverSelector
from .base import Box, Observation


def box_center_inside(b: Box, face: Box) -> bool:
    cx, cy = (b.x1 + b.x2) / 2.0, (b.y1 + b.y2) / 2.0
    return face.x1 <= cx <= face.x2 and face.y1 <= cy <= face.y2


def max_conf_for_label(boxes: Sequence[Box], label: str) -> float:
    return max((b.conf for b in boxes if b.label == label), default=0.0)


def detections_to_observation(
    dets: Sequence[Box],
    frame_shape: Tuple[int, int],
    t: float,
    selector: DriverSelector,
    has_eyewear_classes: bool = False,
) -> Observation:
    """Chọn khuôn mặt tài xế, lọc mắt/miệng nằm trong mặt và tổng hợp thành Observation."""
    faces = [d for d in dets if d.label == "face"]
    idx = selector.select(faces, frame_shape, t)
    if idx is None:
        return Observation(t, False, None, None, boxes=list(dets))

    face = faces[idx]
    other_faces = [f for i, f in enumerate(faces) if i != idx]
    inner = [d for d in dets if d.label != "face" and box_center_inside(d, face)]

    eo = max_conf_for_label(inner, "eye_open")
    ec = max_conf_for_label(inner, "eye_closed")
    # Bảo thủ: chỉ kết luận nhắm/mở khi chỉ có một trạng thái xuất hiện trong vùng mặt;
    # nếu không có detection nào hoặc cả eye_open và eye_closed cùng xuất hiện (mâu thuẫn / chỉ 1 mắt nhắm) -> None.
    if eo > 0.0 and ec > 0.0:
        eyes_closed: Optional[bool] = None
    elif ec > 0.0:
        eyes_closed = True
    elif eo > 0.0:
        eyes_closed = False
    else:
        eyes_closed = None

    mc = max_conf_for_label(inner, "mouth_closed")
    yw = max_conf_for_label(inner, "yawn")
    # Bảo thủ tương tự cho miệng: cả mouth_closed và yawn cùng xuất hiện -> mâu thuẫn -> None.
    if mc > 0.0 and yw > 0.0:
        mouth_open: Optional[bool] = None
    elif yw > 0.0:
        mouth_open = True
    elif mc > 0.0:
        mouth_open = False
    else:
        mouth_open = None

    eyewear: Optional[str] = None
    if has_eyewear_classes:
        sg = max_conf_for_label(inner, "sunglasses")
        gl = max_conf_for_label(inner, "glasses")
        if sg > 0.0 and sg >= gl:
            eyewear = "sunglasses"
        elif gl > 0.0:
            eyewear = "glasses"
        else:
            eyewear = "none"

    return Observation(
        t, True, eyes_closed, mouth_open, ec, yw, [face] + inner,
        eyewear=eyewear, other_faces=other_faces,
    )
