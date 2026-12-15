@echo off
cd /d "%~dp0"
call .venv\Scripts\activate.bat
pip install torch torchaudio
pip install chatterbox-tts
 echo Optional voice-cloning stack installed. Requires a capable PC; first run downloads model weights.
pause
