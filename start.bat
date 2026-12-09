@echo off
cd /d "%~dp0"
set "PY_BIN=backend\.venv\Scripts\python.exe"
if not exist "%PY_BIN%" set "PY_BIN=python"
"%PY_BIN%" launch.py %*
