@echo off
setlocal
cd /d "%~dp0"

py -m PyInstaller --noconfirm --clean --onefile --windowed --name CellScope --hidden-import logistic_regression research_gui.py
if errorlevel 1 exit /b %errorlevel%

echo.
echo Build complete: dist\CellScope.exe
