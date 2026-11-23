@echo off
REM Base GPT (~48M params) on an RTX 3050 6 GB: pretokenise, pretrain, then SFT. Resumable with --resume.
cd /d %~dp0..
set PYTHONIOENCODING=utf-8
set PY=.venv\Scripts\python
if not exist data\tokens\pretrain_train.tokens.bin %PY% -m ganitguru.scratch_llm.data --stage pretrain --out data\tokens || exit /b 1
if not exist data\tokens\sft_train.tokens.bin %PY% -m ganitguru.scratch_llm.data --stage sft --out data\tokens || exit /b 1
%PY% -m ganitguru.scratch_llm.train --config base --stage pretrain --out checkpoints\base_pre --steps 10000 --batch 16 --accum 2 --lr 6e-4 --min-lr 6e-5 --warmup 500 --eval-every 1000 --save-every 1000 --resume || exit /b 1
%PY% -m ganitguru.scratch_llm.train --config base --stage sft --init checkpoints\base_pre\best.pt --out checkpoints\base_sft --steps 8000 --batch 16 --accum 2 --lr 3e-4 --min-lr 3e-5 --warmup 300 --eval-every 1000 --save-every 1000 --resume
