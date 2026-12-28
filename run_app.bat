@echo off
chcp 65001 >nul
cd /d "%~dp0"

set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"

echo Dang mo ung dung Badminton Singles Heatmap...
"%PY%" module4_app\app.py
if errorlevel 1 (
    echo.
    echo [LOI] Khong mo duoc ung dung. Hay chay setup_env.bat truoc!
    pause
)
