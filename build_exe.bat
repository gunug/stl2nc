@echo off
rem Build dist\stl2nc\stl2nc.exe (folder build, no console).
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" call run.bat
".venv\Scripts\python.exe" -m pip install pyinstaller || goto :err
".venv\Scripts\python.exe" -m PyInstaller --noconfirm --windowed --name stl2nc ^
    --collect-submodules vtkmodules --collect-data pyvista ^
    --exclude-module PySide6.QtWebEngineCore --exclude-module PySide6.QtWebEngineWidgets ^
    --exclude-module PySide6.QtPdf --exclude-module PySide6.Qt3DCore --exclude-module PySide6.QtQuick ^
    --exclude-module PySide6.QtQml --exclude-module PySide6.QtMultimedia ^
    --exclude-module tkinter --exclude-module matplotlib app.py || goto :err
echo [ok] dist\stl2nc\stl2nc.exe
exit /b 0
:err
echo [error] build failed
pause
exit /b 1
