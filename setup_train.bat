@echo off
chcp 65001 >nul
echo === Thiet lap moi truong Train & Tao Data ===

python --version >nul 2>&1
if errorlevel 1 (
    echo [LOI] May chua cai Python 3.10+. Hay cai Python va tick "Add Python to PATH".
    pause
    exit /b 1
)

if not exist ".venv" (
    echo [1/4] Dang tao moi truong ao .venv...
    python -m venv .venv
)

call .venv\Scripts\activate.bat
echo [2/4] Dang nang cap pip...
python -m pip install --upgrade pip

echo [3/4] Dang cai PyTorch...
nvidia-smi >nul 2>&1
if %errorlevel%==0 (
    echo     -> Phat hien GPU NVIDIA! Dang cai PyTorch CUDA...
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
    if errorlevel 1 (
        echo     -> Thu lai voi CUDA 12.6...
        pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
    )
) else (
    echo     -> Khong thay GPU NVIDIA. Dang cai PyTorch CPU...
    pip install torch torchvision
)

echo [4/4] Dang cai thu vien tao data, ONNX va UI...
pip install -r requirements-train.txt

if not exist "data\raw_videos" mkdir data\raw_videos

echo.
echo === HOAN TAT! ===
echo Hay bo video cau long (.mp4) vao thu muc data\raw_videos\
echo Moi lan chay lenh, kich hoat moi truong bang: .venv\Scripts\activate
pause