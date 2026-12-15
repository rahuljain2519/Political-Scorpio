@echo off
cd /d "%~dp0"
echo === Political Scorpio AI Agent setup ===
where py >nul 2>nul || (echo Install Python 3.11 64-bit from https://www.python.org/downloads/windows/ and tick Add Python to PATH.& pause & exit /b 1)
where ffmpeg >nul 2>nul || (echo FFmpeg is required. Install it from https://ffmpeg.org/download.html and add its bin folder to PATH.& pause & exit /b 1)
py -3.11 -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
if not exist .env copy .env.example .env
echo.
echo Installing Ollama model. First install Ollama from https://ollama.com/download/windows
where ollama >nul 2>nul && ollama pull llama3.2:3b
echo.
echo Setup finished. Next run prepare_identity.bat and then run_agent.bat
pause
