"""Quản lý hồ sơ người dùng (tài xế) trong thư mục profiles/<tên>.yaml.

Mỗi hồ sơ lưu riêng phần ngưỡng & hiệu chỉnh (yolo, mediapipe, temporal, alert).
Kiểm tra nghiêm ngặt tên hồ sơ để chặn path traversal.
"""
from __future__ import annotations

import copy
import dataclasses as dc
import re
from pathlib import Path
from typing import List, Optional

import yaml

from .config import Config, _update

PROFILES_DIR = Path("profiles")
_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,40}$")
_PROFILE_SECTIONS = ("yolo", "mediapipe", "temporal", "alert")


def validate_profile_name(name: str) -> str:
    """Kiểm tra tên hồ sơ an toàn: chỉ chữ, số, '_', '-', độ dài 1..40; chặn path traversal."""
    if not isinstance(name, str) or not name:
        raise ValueError("Tên hồ sơ không được rỗng.")
    if any(tok in name for tok in ("..", "/", "\\", ":", "\x00")):
        raise ValueError(f"Tên hồ sơ không hợp lệ (chứa ký tự đường dẫn): {name!r}")
    if not _NAME_RE.match(name):
        raise ValueError(
            f"Tên hồ sơ {name!r} không hợp lệ. Chỉ dùng chữ cái, số, '_' hoặc '-' (tối đa 40 ký tự)."
        )
    return name


def profile_path(name: str, profiles_dir: str | Path = PROFILES_DIR) -> Path:
    """Trả về đường dẫn YAML an toàn nằm chắc chắn trong profiles_dir."""
    safe = validate_profile_name(name)
    base = Path(profiles_dir).resolve()
    target = (base / f"{safe}.yaml").resolve()
    if target.parent != base:
        raise ValueError(f"Đường dẫn hồ sơ thoát khỏi thư mục cho phép: {name!r}")
    return target


def list_profiles(profiles_dir: str | Path = PROFILES_DIR) -> List[str]:
    """Liệt kê tên tất cả hồ sơ hợp lệ hiện có."""
    base = Path(profiles_dir)
    if not base.exists():
        return []
    names: List[str] = []
    for p in sorted(base.glob("*.yaml")):
        try:
            names.append(validate_profile_name(p.stem))
        except ValueError:
            continue
    return names


def save_profile(name: str, cfg: Config, profiles_dir: str | Path = PROFILES_DIR) -> Path:
    """Lưu phần ngưỡng/hiệu chỉnh của Config vào profiles/<name>.yaml."""
    target = profile_path(name, profiles_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    full = dc.asdict(cfg)
    payload = {k: full[k] for k in _PROFILE_SECTIONS if k in full}
    with open(target, "w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, sort_keys=False, allow_unicode=True)
    return target


def load_profile(
    name: str,
    base_cfg: Optional[Config] = None,
    profiles_dir: str | Path = PROFILES_DIR,
) -> Config:
    """Nạp hồ sơ vào bản sao Config (hoặc Config mặc định nếu không truyền base_cfg)."""
    target = profile_path(name, profiles_dir)
    if not target.exists():
        raise FileNotFoundError(f"Không tìm thấy hồ sơ: {name}")
    cfg = copy.deepcopy(base_cfg) if base_cfg is not None else Config()
    with open(target, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    filtered = {k: v for k, v in data.items() if k in _PROFILE_SECTIONS}
    _update(cfg, filtered)
    return cfg


def delete_profile(name: str, profiles_dir: str | Path = PROFILES_DIR) -> bool:
    """Xóa file hồ sơ; trả về True nếu đã xóa, False nếu không tồn tại."""
    target = profile_path(name, profiles_dir)
    if target.exists():
        target.unlink()
        return True
    return False
