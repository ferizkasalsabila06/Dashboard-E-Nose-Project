@echo off
cd /d "%~dp0"
set "PY_EXE=%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
if exist "%PY_EXE%" (
    "%PY_EXE%" run_dashboard.py
) else (
    python run_dashboard.py
)
