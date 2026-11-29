@echo off
cd /d "%~dp0"
echo ====================================================================
echo   CHAY YOLOv8n ONNX 320 (SIEU NHANH ~32 FPS CPU + HYBRID TU THE DAU)
echo ====================================================================
".venv\Scripts\python.exe" -c "from drowsy.config import load_config; from drowsy.app import main; import sys; c=load_config('configs/default.yaml'); c.backend='onnx'; c.onnx.weights='models/best_320.onnx'; c.onnx.imgsz=320; c.onnx.head_pose=True; c.smoothing.enabled=True; from drowsy.config import save_config; save_config(c, 'configs/_onnx320_runtime.yaml')"
".venv\Scripts\python.exe" -m drowsy --config configs/_onnx320_runtime.yaml --backend onnx --lang vi
pause
