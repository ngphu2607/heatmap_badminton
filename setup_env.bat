@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo ============================================================
echo   CAI DAT MOI TRUONG CHAY APP - BADMINTON SINGLES HEATMAP
echo ============================================================
echo.

where python >nul 2>&1
if errorlevel 1 (
    echo [LOI] Khong tim thay Python! Hay cai Python 3.10+ va tick "Add Python to PATH".
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo [1/2] Dang tao moi truong ao (.venv)...
    python -m venv .venv
    if errorlevel 1 (
        echo [LOI] Khong tao duoc .venv!
        pause
        exit /b 1
    )
)

call .venv\Scripts\activate.bat

echo [2/2] Dang cai thu vien chay App (OpenCV, ONNX Runtime CPU, PySide6)...
pip install -r requirements.txt

echo.
echo ============================================================
echo   CAI DAT HOAN TAT!
echo   Nhan dup run_app.bat de mo ung dung ngay.
echo ============================================================
pause
