@echo off
title Drowsiness Detector
cd /d "%~dp0"
echo ========================================================
echo   Drowsiness Detector (MediaPipe Baseline Backend)
echo ========================================================
echo   Cac phim tat khi cua so hien thi:
echo     q : Thoat ung dung
echo     c : Bat dau hieu chinh EAR/MAR ca nhan (6 giay)
echo     s : Luu cau hinh nguong hien tai vao configs/default.yaml
echo     x : Tat / Bat am thanh canh bao (Mute/Unmute)
echo     j / k : Giam / Tang nguong mat
echo     u / i : Giam / Tang nguong mieng
echo ========================================================
echo Dang mo camera...

".venv\Scripts\python.exe" -m drowsy --backend mediapipe

if errorlevel 1 (
    echo.
    echo Co loi xay ra hoac chuong trinh da dung lai.
    pause
)
