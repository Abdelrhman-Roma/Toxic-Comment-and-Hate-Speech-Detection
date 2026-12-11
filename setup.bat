@echo off
cd /d "%~dp0"
title ToxiGuard AI - Setup

echo =====================================
echo       ToxiGuard AI Installation
echo =====================================

python --version
if errorlevel 1 goto failed

if not exist ".venv\Scripts\python.exe" (
    python -m venv .venv
    if errorlevel 1 goto failed
)

echo Installing dependencies...

".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto failed

".venv\Scripts\python.exe" -m pip install -r requirements-app.txt
if errorlevel 1 goto failed

".venv\Scripts\python.exe" -m pip check
if errorlevel 1 goto failed

echo.
echo Installation completed successfully!
echo Double-click start.bat to launch ToxiGuard AI.
pause
exit /b 0

:failed
echo Installation failed. Check the errors above.
pause
exit /b 1
