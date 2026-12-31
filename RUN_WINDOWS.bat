@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo [BioVision] Creating Python virtual environment...
  python -m venv .venv
  if errorlevel 1 ( echo Python installation was not found. & pause & exit /b 1 )
)
echo [BioVision] Installing / checking dependencies...
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 ( echo Dependency installation failed. Check internet access. & pause & exit /b 1 )
echo.
echo *****************************************************
echo *  BioVision at http://127.0.0.1:5000              *
echo *  Press Ctrl+C in this window to stop the server. *
echo *****************************************************
echo.
.venv\Scripts\python.exe app.py
pause
