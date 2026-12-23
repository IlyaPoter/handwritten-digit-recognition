@echo off
cd /d "%~dp0application"
if not exist ".venv\Scripts\python.exe" (
  py -3.12 -m venv .venv
  if errorlevel 1 (
    echo Python 3.12 is required. Install it from python.org and run again.
    pause
    exit /b 1
  )
)
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
  echo Dependency installation failed. See README.md.
  pause
  exit /b 1
)
echo Open http://127.0.0.1:8501 in your browser.
".venv\Scripts\python.exe" app.py
pause
