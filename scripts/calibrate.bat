@echo off
REM Fit handwriting weights to your own scores. Usage: scripts\calibrate.bat data\handwriting_scores.csv
cd /d %~dp0..
set PYTHONIOENCODING=utf-8
.venv\Scripts\python -m ganitguru.vision.calibrate --csv %1
