@echo off
REM Build the synthetic corpus. Usage: scripts\gen-data.bat [N]
cd /d %~dp0..
set N=%1
if "%N%"=="" set N=2000000
set PYTHONIOENCODING=utf-8
.venv\Scripts\python -m ganitguru.data_gen.build_corpus --n %N% --out data\corpus
