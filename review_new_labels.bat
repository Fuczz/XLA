@echo off
cd /d "%~dp0"
set "SESSION=%~1"
if "%SESSION%"=="" goto :all

echo ====================================================================
echo   Dang mo duyet nhan cho phien: %SESSION%
echo   Phim tat: n/p chuyen anh, Click chon box, 1..5 doi lop, s luu, d 2 lan xoa, q thoat
echo ====================================================================
".venv\Scripts\python.exe" scripts/review_labels.py --images "datasets/raw/images/%SESSION%" --labels "datasets/raw/labels/%SESSION%"
goto :eof

:all
echo ====================================================================
echo   DUYET VA SUA NHANH NHAN NHAP YOLO - scripts/review_labels.py
echo   Phim tat: n/p chuyen anh, Click chon box, 1..5 doi lop, s luu, d 2 lan xoa, q thoat
echo   Meo: Chay ".\review_new_labels.bat subj02_low_yawn_closed" de duyet rieng 1 phien
echo ====================================================================
".venv\Scripts\python.exe" scripts/review_labels.py --images datasets/raw/images --labels datasets/raw/labels
