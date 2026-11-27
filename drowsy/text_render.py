"""Vẽ chữ tiếng Việt có dấu lên khung hình OpenCV bằng Pillow (kèm cache và fallback không dấu)."""
from __future__ import annotations

import os
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

SYSTEM_FONT_CANDIDATES = (
    # Windows
    r"C:\Windows\Fonts\segoeui.ttf",
    r"C:\Windows\Fonts\arial.ttf",
    r"C:\Windows\Fonts\tahoma.ttf",
    # Linux
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    # macOS
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/Library/Fonts/Arial.ttf",
)


def strip_accents(text: str) -> str:
    """Bỏ dấu tiếng Việt để vẽ an toàn bằng cv2.putText khi thiếu Pillow/font."""
    replaced = text.replace("đ", "d").replace("Đ", "D")
    nfd = unicodedata.normalize("NFD", replaced)
    return "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")


def find_system_font(preferred: str = "") -> Optional[str]:
    """Tìm file font TTF khả dụng từ đường dẫn ưu tiên hoặc danh sách font hệ thống."""
    if preferred and Path(preferred).is_file():
        return str(preferred)
    for cand in SYSTEM_FONT_CANDIDATES:
        if os.path.isfile(cand):
            return cand
    return None


class TextRenderer:
    """Vẽ nhiều dòng chữ trong một lượt PIL duy nhất (có cache); tự fallback về cv2.putText."""

    def __init__(self, font_path: str = "", font_size: int = 18, force_fallback: bool = False):
        self.font_size = int(font_size)
        self._pil_available = False
        self._font = None
        self._cache: Dict[Tuple[str, Tuple[int, int, int]], np.ndarray] = {}
        self.using_pil = False

        if not force_fallback:
            self._init_pil(font_path)

    def _init_pil(self, font_path: str) -> None:
        try:
            from PIL import ImageFont  # lazy import
            fp = find_system_font(font_path)
            if fp is None:
                return
            self._font = ImageFont.truetype(fp, self.font_size)
            self._pil_available = True
            self.using_pil = True
        except Exception:
            self._pil_available = False
            self.using_pil = False

    def draw_lines(
        self,
        frame_bgr: np.ndarray,
        lines: Sequence[Tuple[str, Tuple[int, int], Tuple[int, int, int]]],
    ) -> np.ndarray:
        """Vẽ danh sách `(text, (x, y), color_bgr)` lên `frame_bgr`.

        Tự động chuyển sang `strip_accents` + `cv2.putText` nếu không có Pillow hoặc font.
        """
        if not lines:
            return frame_bgr

        if self._pil_available and self._font is not None:
            try:
                from PIL import Image, ImageDraw
                rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(rgb)
                draw = ImageDraw.Draw(pil_img)
                for text, (x, y), col_bgr in lines:
                    col_rgb = (int(col_bgr[2]), int(col_bgr[1]), int(col_bgr[0]))
                    # Viền đen nhẹ cho dễ đọc
                    draw.text((x + 1, y + 1), text, font=self._font, fill=(0, 0, 0))
                    draw.text((x, y), text, font=self._font, fill=col_rgb)
                res_bgr = cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)
                frame_bgr[:] = res_bgr
                return frame_bgr
            except Exception:
                self._pil_available = False
                self.using_pil = False

        # Fallback không dấu bằng cv2.putText
        for text, (x, y), col_bgr in lines:
            plain = strip_accents(text)
            cv2.putText(frame_bgr, plain, (x, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(frame_bgr, plain, (x, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col_bgr, 1, cv2.LINE_AA)
        return frame_bgr
