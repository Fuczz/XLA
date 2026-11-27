"""Kiểm thử tĩnh các tệp Docker (Dockerfile, .dockerignore, docker-compose.yml).

Chạy:
    python tests/test_docker_files.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_dockerfile_security_and_healthcheck() -> None:
    df = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "FROM python:3.11-slim" in df
    assert "opencv-python-headless" in df
    assert "USER drowsy" in df
    assert "HEALTHCHECK" in df
    assert "COPY datasets" not in df and "COPY .env" not in df


def test_dockerignore_excludes_sensitive_and_heavy_dirs() -> None:
    di = (ROOT / ".dockerignore").read_text(encoding="utf-8")
    for pat in ("datasets/", ".env", ".venv", "__pycache__", "clips/", "profiles/"):
        assert pat in di, f".dockerignore thiếu {pat}"


def test_docker_compose_valid_and_no_hardcoded_secrets() -> None:
    dc_text = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    data = yaml.safe_load(dc_text)
    svc = data["services"]["drowsy"]
    assert "healthcheck" in svc
    assert "/dev/video0:/dev/video0" in svc["devices"]
    assert "127.0.0.1:8000:8000" in svc["ports"]
    # Biến môi trường chỉ tham chiếu ${...}, không ghi cứng giá trị bí mật
    for env_line in svc["environment"]:
        assert "${" in env_line, f"Biến môi trường ghi cứng: {env_line}"


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("PASS", fn.__name__)
    print(f"{len(fns)} test OK")
