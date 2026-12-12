@echo off
cd /d "%~dp0"
title ToxiGuard AI - Launcher

if not exist ".venv\Scripts\python.exe" (
    echo Please run setup.bat first.
    pause
    exit /b 1
)

if not exist "models\bert\model.safetensors" (
    echo BERT model weights are missing.
    pause
    exit /b 1
)

if not exist "models\albert\model.safetensors" (
    echo ALBERT model weights are missing.
    pause
    exit /b 1
)

echo Starting FastAPI backend...

start "ToxiGuard Backend" cmd /k .venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000

timeout /t 8 /nobreak >nul

echo Starting Streamlit frontend...

start "ToxiGuard Frontend" cmd /k .venv\Scripts\python.exe -m streamlit run frontend/app.py --server.port 8501

timeout /t 5 /nobreak >nul
start "" "http://127.0.0.1:8501"
echo ToxiGuard AI launched.
echo GUI: http://localhost:8501
echo API: http://127.0.0.1:8000/docs
pause

