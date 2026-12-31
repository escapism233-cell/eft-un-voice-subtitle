@echo off
chcp 65001 >nul
set PYTHONUTF8=1
set "ROOT=%~dp0"
set "TMP=%ROOT%cache\tmp"
set "TEMP=%ROOT%cache\tmp"
if not exist "%TMP%" mkdir "%TMP%"
"%ROOT%.venv\Scripts\python.exe" "%ROOT%src\runtime\overlay_app.py" --mode live --setup
pause
