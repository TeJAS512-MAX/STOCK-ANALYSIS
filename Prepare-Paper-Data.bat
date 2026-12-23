@echo off
setlocal
cd /d "%~dp0"
set "PY=python"
for %%P in ("backend\venv\Scripts\python.exe" "backend\.venv\Scripts\python.exe" "venv\Scripts\python.exe" ".venv\Scripts\python.exe") do if exist "%%~P" set "PY=%%~P"
"%PY%" backend\prepare_paper.py
if errorlevel 1 goto failed
explorer /select,"%CD%\backend\data\paper-candles.zip"
exit /b 0
:failed
echo Could not prepare the file. Check the message above.
pause
exit /b 1
