@echo off
setlocal DisableDelayedExpansion
chcp 65001 >nul
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
python -B "%~dp0scripts\start.py" --appearance %*
set "Result=%ERRORLEVEL%"
pause
exit /b %Result%

