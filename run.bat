@echo off
rem stl2nc launcher. First run creates .venv and installs packages.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo [setup] creating .venv ...
    python -m venv .venv || goto :err
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto :err
)
start "" ".venv\Scripts\pythonw.exe" app.py %*
exit /b 0
:err
echo [error] setup failed. Install Python 3.10+ from python.org and check "Add to PATH".
pause
exit /b 1
