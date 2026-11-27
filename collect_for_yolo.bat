@echo off
title Thu thap du lieu YOLOv8n
cd /d "%~dp0"
echo ====================================================================
echo   THU THAP DU LIEU WEBCAM DE TRAIN YOLOv8n - 5 lop tu dong gan nhan
echo   Chay 5 phien ngan: s01, s02, s03, s04, s05. O MOI phien, lam lan luot:
echo     - Nhin thang mo mat 5s
echo     - Nham mat 5s
echo     - Ngap ha mieng to 5s
echo   Khi thay goc trai hien saved 30-50 anh, nhan phim q de sang phien ke!
echo ====================================================================

for %%S in (s01 s02 s03 s04 s05) do (
    echo.
    echo === Dang mo camera cho phien %%S - nhan q tren cua so camera khi du 30-50 anh ===
    ".venv\Scripts\python.exe" scripts/collect_data.py --mode capture --i-consent --session %%S --every 3
)

echo.
echo ====================================================================
echo   DA THU XONG 5 PHIEN! Hay quay lai khung chat bao da thu xong!
echo ====================================================================
pause
