@echo off
REM Run the test suite (Windows). Assumes .venv exists: py -3.11 -m venv .venv
cd /d %~dp0..
.venv\Scripts\python -m pytest -q %*
