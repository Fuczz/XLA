"""Kiểm thử tĩnh PyInstaller spec, systemd unit và quét toàn repo đảm bảo không có bí mật ghi cứng.

Chạy:
    python tests/test_packaging_static.py
"""
from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_pyinstaller_spec_valid_ast() -> None:
    spec = (ROOT / "packaging" / "drowsy.spec").read_text(encoding="utf-8")
    ast.parse(spec, filename="drowsy.spec")
    assert "Analysis" in spec and "COLLECT" in spec and "ONNX_ONLY" in spec


def test_systemd_unit_fields() -> None:
    unit = (ROOT / "packaging" / "drowsy.service").read_text(encoding="utf-8")
    for required in ("User=drowsy", "Restart=on-failure", "EnvironmentFile=", "-m drowsy.service"):
        assert required in unit, f"Thiếu chỉ thị systemd: {required}"


def test_no_hardcoded_secrets_in_repo() -> None:
    # Quét các file mã nguồn/cấu hình chính (bỏ qua tests/ vì test có chuỗi giả lập)
    secret_patterns = [
        re.compile(r"ghp_[A-Za-z0-9]{20,}"),
        re.compile(r"sk-[A-Za-z0-9]{20,}"),
        re.compile(r"\d{8,10}:[A-Za-z0-9_-]{30,}"),  # Telegram bot token thật
    ]
    scan_dirs = [ROOT / "drowsy", ROOT / "scripts", ROOT / "configs", ROOT / "packaging", ROOT / "dashboard"]
    for d in scan_dirs:
        if not d.exists():
            continue
        for p in d.rglob("*"):
            if not p.is_file() or p.suffix not in (".py", ".yaml", ".yml", ".json", ".spec", ".service"):
                continue
            text = p.read_text(encoding="utf-8", errors="ignore")
            for pat in secret_patterns:
                assert not pat.search(text), f"Phát hiện chuỗi giống bí mật ghi cứng trong {p}"


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("PASS", fn.__name__)
    print(f"{len(fns)} test OK")
