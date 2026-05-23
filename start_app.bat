@echo off
setlocal
cd /d "%~dp0"

echo ==========================================
echo Parts Recognition Tool - Start
echo ==========================================
echo.

if exist ".venv\Scripts\python.exe" (
    set "PYTHON_EXE=.venv\Scripts\python.exe"
) else (
    where python >nul 2>nul
    if errorlevel 1 (
        echo [ERROR] Python was not found.
        echo Please run install.bat first, or install Python 3.11 or newer.
        pause
        exit /b 1
    )
    set "PYTHON_EXE=python"
)

set "PORT=8502"

echo Local URL:
echo   http://localhost:%PORT%
echo.
echo LAN URLs:
powershell -NoProfile -ExecutionPolicy Bypass -Command "Get-NetIPAddress -AddressFamily IPv4 | Where-Object { $_.IPAddress -notlike '127.*' -and $_.IPAddress -notlike '169.254.*' -and $_.PrefixOrigin -ne 'WellKnown' } | Sort-Object InterfaceAlias, IPAddress | Select-Object -ExpandProperty IPAddress -Unique | ForEach-Object { '  http://' + $_ + ':%PORT%' }"
echo.

"%PYTHON_EXE%" -m streamlit run app.py --server.address 0.0.0.0 --server.port %PORT% --server.headless true --browser.gatherUsageStats false

pause
