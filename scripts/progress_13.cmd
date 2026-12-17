@echo off
setlocal
title M(13)
if defined VIRTUAL_ENV if exist "%VIRTUAL_ENV%\Scripts\python.exe" (
    "%VIRTUAL_ENV%\Scripts\python.exe" -B "%~dp0progress_13.py" --watch %*
    goto finish
)
py -3 --version >nul 2>&1
if not errorlevel 1 (
    py -3 -B "%~dp0progress_13.py" --watch %*
    goto finish
)
python --version >nul 2>&1
if not errorlevel 1 (
    python -B "%~dp0progress_13.py" --watch %*
    goto finish
)
for /d %%D in ("%LOCALAPPDATA%\Python\pythoncore-3.*") do if exist "%%D\python.exe" (
    "%%D\python.exe" -B "%~dp0progress_13.py" --watch %*
    goto finish
)
echo Python 3.10+ required. Install Python and add it to PATH.
:finish
set "result=%errorlevel%"
pause
exit /b %result%
