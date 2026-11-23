@echo off
REM Accuracy tables per class / chapter, real-NCERT set, mistake detection
cd /d %~dp0..
set PYTHONIOENCODING=utf-8
set CKPT=%1
if "%CKPT%"=="" set CKPT=checkpoints\base_sft\best.pt
.venv\Scripts\python -m ganitguru.scratch_llm.eval --ckpt %CKPT% --per-chapter 40 --attempts 400 --out results
