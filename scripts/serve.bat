@echo off
REM Start the API + upload page on http://localhost:8000 (use your PC's LAN IP from a phone on the same Wi-Fi)
cd /d %~dp0..
set PYTHONIOENCODING=utf-8
.venv\Scripts\python -m uvicorn ganitguru.server.app:app --host 0.0.0.0 --port 8000
