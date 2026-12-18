@echo off
cd /d "%~dp0"
echo ============================================================
echo   BISINDO Vision AI Studio — FastAPI + HTML/CSS/JS
echo   Buka di browser: http://localhost:8000
echo   Dokumentasi API: http://localhost:8000/docs
echo ============================================================
".venv\Scripts\python.exe" -m uvicorn server:app --host 127.0.0.1 --port 8000
pause
