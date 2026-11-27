"""Chạy toàn bộ các file kiểm thử tests/test_*.py.

Cách dùng:
    python tests/run_all.py
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def main() -> int:
    tests_dir = Path(__file__).resolve().parent
    test_files = sorted(tests_dir.glob("test_*.py"))
    if not test_files:
        print("Không tìm thấy file tests/test_*.py nào.")
        return 1

    passed = 0
    failed = 0
    skipped = 0
    for tf in test_files:
        print(f"=== Chạy {tf.name} ===", flush=True)
        proc = subprocess.run([sys.executable, str(tf)], capture_output=True, text=True, check=False)
        if proc.stdout:
            print(proc.stdout, end="", flush=True)
        if proc.stderr:
            print(proc.stderr, end="", file=sys.stderr, flush=True)
        has_skip = any(line.startswith("SKIP:") for line in proc.stdout.splitlines())
        if proc.returncode != 0:
            print(f"[FAIL] {tf.name} (exit code {proc.returncode})\n", flush=True)
            failed += 1
        elif has_skip:
            print(f"[SKIP] {tf.name}\n", flush=True)
            skipped += 1
        else:
            print(f"[PASS] {tf.name}\n", flush=True)
            passed += 1

    print(
        f"Tổng kết: {passed} file PASS, {failed} file FAIL, {skipped} file SKIP / tổng {len(test_files)} file."
    )
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
