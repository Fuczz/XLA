"""Kiểm thử quản lý hồ sơ người dùng (drowsy/profiles.py).

Chạy:
    python tests/test_profiles.py
"""
from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from drowsy.config import Config
from drowsy.profiles import (
    delete_profile,
    list_profiles,
    load_profile,
    save_profile,
    validate_profile_name,
)


def test_valid_profile_names() -> None:
    for name in ("driver_1", "An-Nguyen", "A", "tai_xe_01-night", "x" * 40):
        assert validate_profile_name(name) == name


def test_malicious_and_invalid_names_blocked() -> None:
    bad_names = [
        "",
        "../secret",
        "..\\secret",
        "a/b",
        "a\\b",
        "/etc/passwd",
        "C:\\Windows\\system32",
        "..",
        ".hidden",
        "has space",
        "x" * 41,
        "name\x00evil",
    ]
    for bad in bad_names:
        raised = False
        try:
            validate_profile_name(bad)
        except ValueError:
            raised = True
        assert raised, f"Tên độc hại không bị chặn: {bad!r}"


def test_save_load_list_delete_roundtrip() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        pdir = Path(tmp)
        cfg = Config()
        cfg.mediapipe.ear_thresh = 0.185
        cfg.mediapipe.pitch0 = 4.5
        cfg.temporal.warn_closed_s = 1.3
        cfg.alert.ack_pause_s = 45.0

        saved = save_profile("driver_A", cfg, profiles_dir=pdir)
        assert saved.exists()
        assert list_profiles(pdir) == ["driver_A"]

        loaded = load_profile("driver_A", profiles_dir=pdir)
        assert math.isclose(loaded.mediapipe.ear_thresh, 0.185)
        assert math.isclose(loaded.mediapipe.pitch0, 4.5)
        assert math.isclose(loaded.temporal.warn_closed_s, 1.3)
        assert math.isclose(loaded.alert.ack_pause_s, 45.0)

        assert delete_profile("driver_A", profiles_dir=pdir) is True
        assert delete_profile("driver_A", profiles_dir=pdir) is False
        assert list_profiles(pdir) == []


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("PASS", fn.__name__)
    print(f"{len(fns)} test OK")
