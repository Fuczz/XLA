"""Đóng gói bản thực thi Windows bằng PyInstaller từ packaging/drowsy.spec.

Ví dụ:
    python scripts/build_exe.py --onnx-only   # bản nhẹ dùng onnxruntime (khuyến nghị)
    python scripts/build_exe.py               # bản đầy đủ (kích thước lớn nếu kèm torch/mediapipe)
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Đóng gói drowsy-detector bằng PyInstaller")
    ap.add_argument("--onnx-only", action="store_true", help="Loại trừ torch/mediapipe để gói nhẹ hơn")
    args = ap.parse_args(argv)

    root = Path(__file__).resolve().parents[1]
    spec = root / "packaging" / "drowsy.spec"
    env = os.environ.copy()
    env["DROWSY_ONNX_ONLY"] = "1" if args.onnx_only else "0"

    if args.onnx_only:
        print("[BUILD] Chế độ onnx-only (nhẹ, cần models/best.onnx khi chạy).")
    else:
        print("[BUILD] Chế độ đầy đủ (lưu ý: dung lượng có thể lớn 300MB-2GB nếu môi trường có torch/mediapipe).")

    cmd = [sys.executable, "-m", "PyInstaller", "--noconfirm", str(spec)]
    proc = subprocess.run(cmd, cwd=str(root), env=env, check=False)
    if proc.returncode != 0:
        print("Lỗi build PyInstaller (kiểm tra đã cài `pip install pyinstaller` chưa).", file=sys.stderr)
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
