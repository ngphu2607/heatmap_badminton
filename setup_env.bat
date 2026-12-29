@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo ============================================================
echo   CAI DAT MOI TRUONG - BADMINTON SINGLES HEATMAP
echo ============================================================
echo.

where python >nul 2>&1
if errorlevel 1 (
    echo [LOI] Khong tim thay Python! Hay cai Python 3.10 - 3.12 va tick "Add Python to PATH".
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Dang tao moi truong ao (.venv)...
    python -m venv .venv
    if errorlevel 1 (
        echo [LOI] Khong tao duoc .venv!
        pause
        exit /b 1
    )
)

call .venv\Scripts\activate.bat

echo.
echo Chon loai PyTorch muon cai:
echo   [1] Co card do hoa NVIDIA (RTX/GTX - CUDA 12.6, train sieu nhanh)
echo   [2] Laptop thuong chi dung CPU (nhe hon)
echo.
set /p GPU_CHOICE="Nhap lua chon (1 hoac 2, mac dinh 1): "
if "%GPU_CHOICE%"=="" set GPU_CHOICE=1

echo.
echo [2/3] Dang cai PyTorch...
if "%GPU_CHOICE%"=="1" (
    pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cu126
) else (
    pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cpu
)

echo.
echo [3/3] Dang cai cac thu vien con lai (OpenCV, Ultralytics, ONNX, PySide6)...
pip install opencv-python numpy ultralytics onnx onnxruntime PySide6 pyinstaller

echo.
echo ============================================================
echo   CAI DAT HOAN TAT!
echo   - Tao data / Train  : nhan dup train_model.bat
echo   - Chay giao dien app: nhan dup run_app.bat
echo ============================================================
pause
