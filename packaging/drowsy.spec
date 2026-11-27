# -*- mode: python ; coding: utf-8 -*-
"""Cấu hình PyInstaller (one-folder) cho drowsy-detector trên Windows.

Lưu ý kích thước:
  - Bản đầy đủ kèm torch/ultralytics hoặc mediapipe có dung lượng lớn (~300 MB - 2 GB).
  - Khuyến nghị đóng gói bản nhẹ "onnx-only" (loại trừ torch/ultralytics/mediapipe, chỉ dùng onnxruntime)
    bằng `python scripts/build_exe.py --onnx-only`.
"""
import os

ONNX_ONLY = os.environ.get("DROWSY_ONNX_ONLY", "0") == "1"

hiddenimports = [
    "yaml",
    "cv2",
    "numpy",
    "drowsy.detectors.onnx_backend",
]
excludes = ["pytest", "tkinter"]

if ONNX_ONLY:
    excludes += ["torch", "torchvision", "ultralytics", "mediapipe", "matplotlib", "scipy", "jax", "jaxlib"]
else:
    hiddenimports += ["mediapipe", "drowsy.detectors.mediapipe_backend", "drowsy.detectors.yolo_backend"]

datas = [
    ("../configs/default.yaml", "configs"),
]
if os.path.isfile("../models/best.onnx"):
    datas.append(("../models/best.onnx", "models"))
if os.path.isfile("../models/best.json"):
    datas.append(("../models/best.json", "models"))

a = Analysis(
    ["../drowsy/__main__.py"],
    pathex=[".."],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="drowsy-detector",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=True,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="drowsy-detector",
)
