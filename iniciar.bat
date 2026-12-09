@echo off
cd /d "%~dp0"
call .venv\Scripts\activate.bat
start "" http://localhost:8000
python -m uvicorn app.api:app --host 127.0.0.1 --port 8000
pause
