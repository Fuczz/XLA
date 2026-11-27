@echo off
title Drowsiness Detector (YOLOv8n)
cd /d "%~dp0"
echo ========================================================
echo   Drowsiness Detector - YOLOv8n (models/best.pt)
echo   Nhan 'q' de thoat | 's' luu cau hinh | 'x' tat/bat am
echo   'j/k' giam/tang conf eye_closed | 'u/i' conf yawn
echo ========================================================
".venv\Scripts\python.exe" -m drowsy --backend yolo --lang vi
if errorlevel 1 (
    echo.
    echo Co loi xay ra khi chay chuong trinh.
    pause
)
