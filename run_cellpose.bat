@echo off
setlocal
set "SCRIPT_DIR=%~dp0"
set "SHARED_PY=%SCRIPT_DIR%..\shared-tools\cellpose\.venv\Scripts\python.exe"
if not exist "%SHARED_PY%" (
  echo [ERROR] Shared Cellpose Python not found: "%SHARED_PY%"
  exit /b 1
)
"%SHARED_PY%" "%SCRIPT_DIR%run_cellpose.py"
pause
