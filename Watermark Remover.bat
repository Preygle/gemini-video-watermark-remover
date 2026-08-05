@echo off
rem Launches the watermark remover GUI.
rem Prefers a windowed interpreter so no console window sits behind the app.
setlocal
cd /d "%~dp0"

where pythonw.exe >nul 2>&1
if %errorlevel%==0 (
    start "" pythonw.exe "%~dp0gui.py" %*
    exit /b 0
)

where pyw.exe >nul 2>&1
if %errorlevel%==0 (
    start "" pyw.exe "%~dp0gui.py" %*
    exit /b 0
)

rem No windowed interpreter: fall back to a console one so errors stay visible.
where py.exe >nul 2>&1
if %errorlevel%==0 (
    py.exe "%~dp0gui.py" %*
    if errorlevel 1 pause
    exit /b 0
)

where python.exe >nul 2>&1
if %errorlevel%==0 (
    python.exe "%~dp0gui.py" %*
    if errorlevel 1 pause
    exit /b 0
)

echo.
echo   Python 3 was not found on PATH.
echo.
echo   Install it from https://www.python.org/downloads/ and tick
echo   "Add python.exe to PATH" during setup, then run this again.
echo.
pause
exit /b 1
