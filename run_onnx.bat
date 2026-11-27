@echo off
cd /d "%~dp0"
echo ====================================================================
echo   CHAY NHAN DIEN BUON NGU - YOLOv8n ONNX (TOI UU CPU, TIENG VIET)
echo ====================================================================
".venv\Scripts\python.exe" -m drowsy --backend onnx --lang vi
pause
