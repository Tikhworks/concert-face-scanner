@echo off
setlocal
cd /d "%~dp0"

if not defined HOST set HOST=127.0.0.1
if not defined PORT set PORT=8765

if exist ".venv\Scripts\python.exe" (
    set "PY=.venv\Scripts\python.exe"
) else (
    set "PY=python"
)

echo Starting Concert Face Scanner on http://%HOST%:%PORT%
"%PY%" -m uvicorn app:app --host "%HOST%" --port "%PORT%"
pause
