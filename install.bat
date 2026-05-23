@echo off
setlocal
cd /d "%~dp0"

echo ==========================================
echo Parts Recognition Tool - One Click Install
echo ==========================================
echo.

where python >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Python was not found.
    echo Please install Python 3.11 or newer, then run this file again.
    echo Download: https://www.python.org/downloads/
    pause
    exit /b 1
)

echo [1/4] Creating virtual environment...
if not exist ".venv\Scripts\python.exe" (
    python -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment.
        pause
        exit /b 1
    )
) else (
    echo Virtual environment already exists.
)

echo.
echo [2/4] Upgrading pip...
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 (
    echo [ERROR] Failed to upgrade pip.
    pause
    exit /b 1
)

echo.
echo [3/4] Installing required libraries...
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo [ERROR] Failed to install required libraries.
    pause
    exit /b 1
)

echo.
echo [4/4] Creating double-click start file...
(
    echo @echo off
    echo cd /d "%%~dp0"
    echo ".venv\Scripts\python.exe" -m streamlit run app.py --server.address 0.0.0.0 --server.port 8502 --server.headless true --browser.gatherUsageStats false
    echo pause
) > start_app.bat

echo.
echo Installation finished.
echo You can now double-click start_app.bat to run the tool.
echo.
pause
