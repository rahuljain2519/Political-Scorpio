@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (echo Run install_windows.bat first.& pause & exit /b 1)
set /p VIDEO=Paste full path to your own MP4/MOV video: 
.venv\Scripts\python.exe prepare_identity.py --video "%VIDEO%"
pause
