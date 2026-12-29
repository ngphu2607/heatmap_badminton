@echo off
chcp 65001 >nul
cd /d "%~dp0"

set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"

:MENU
cls
echo ============================================================
echo   BADMINTON SINGLES HEATMAP - MENU TAO DATA ^& TRAIN AI
echo ============================================================
echo   [1] Trich xuat frame ^& tu dong gan nhan tu video (Module 1)
echo   [2] Duyet nhanh ^& sua nhan dataset (Module 1)
echo   [3] Train model moi (50 epochs) ^& Export ONNX (Module 2)
echo   [4] Fine-tune nhanh tu best_model.pt (20 epochs) ^& Export ONNX
echo   [5] Dong goi ra file BadmintonHeatmap.exe (Module 4)
echo   [0] Thoat
echo ============================================================
echo.
set /p CHOICE="Chon chuc nang (0-5): "

if "%CHOICE%"=="1" goto EXTRACT
if "%CHOICE%"=="2" goto REVIEW
if "%CHOICE%"=="3" goto TRAIN_NEW
if "%CHOICE%"=="4" goto FINETUNE
if "%CHOICE%"=="5" goto BUILD_EXE
if "%CHOICE%"=="0" exit /b 0
goto MENU

:EXTRACT
echo.
set /p VIDEO_PATH="Keo tha file video (.mp4) vao day roi bam Enter: "
set VIDEO_PATH=%VIDEO_PATH:"=%
set /p NUM_FRAMES="So frame muon trich (mac dinh 80): "
if "%NUM_FRAMES%"=="" set NUM_FRAMES=80
"%PY%" module1_dataset\auto_extract.py --video "%VIDEO_PATH%" --out data/dataset --num-frames %NUM_FRAMES% --detector yolo
pause
goto MENU

:REVIEW
"%PY%" module1_dataset\review_tool.py --dataset data/dataset --unreviewed-only
pause
goto MENU

:TRAIN_NEW
echo.
echo Dang train model moi (50 epochs)...
"%PY%" module2_model\train.py --dataset data/dataset --epochs 50 --batch-size 32
if errorlevel 1 (
    pause
    goto MENU
)
echo.
echo Dang export sang ONNX (+ INT8)...
"%PY%" module2_model\export_onnx.py --checkpoint checkpoints/best_model.pt --out weights/badminton_net.onnx --int8
pause
goto MENU

:FINETUNE
echo.
echo Dang fine-tune nhanh tu checkpoints/best_model.pt (20 epochs)...
"%PY%" module2_model\train.py --dataset data/dataset --resume checkpoints/best_model.pt --epochs 20 --lr 3e-4 --batch-size 32
if errorlevel 1 (
    pause
    goto MENU
)
echo.
echo Dang export sang ONNX (+ INT8)...
"%PY%" module2_model\export_onnx.py --checkpoint checkpoints/best_model.pt --out weights/badminton_net.onnx --int8
pause
goto MENU

:BUILD_EXE
echo.
echo Dang dong goi BadmintonHeatmap.exe...
"%PY%" build_exe.py
pause
goto MENU
