@echo off
REM CPU smoke test: tiny GPT (~9M params) on a 60k-row subset, pretrain then SFT
cd /d %~dp0..
set PYTHONIOENCODING=utf-8
set PY=.venv\Scripts\python
%PY% -m ganitguru.scratch_llm.data --stage pretrain --out data\tokens_smoke --splits train --limit 60000 || exit /b 1
%PY% -m ganitguru.scratch_llm.data --stage pretrain --out data\tokens_smoke --splits val test --limit 5000 || exit /b 1
%PY% -m ganitguru.scratch_llm.data --stage sft --out data\tokens_smoke --splits train --limit 60000 || exit /b 1
%PY% -m ganitguru.scratch_llm.data --stage sft --out data\tokens_smoke --splits val test --limit 5000 || exit /b 1
%PY% -m ganitguru.scratch_llm.train --config tiny --stage pretrain --tokens data\tokens_smoke --out checkpoints\tiny_pre --device cpu --steps 600 --batch 16 --lr 2e-3 --min-lr 2e-4 --warmup 50 --eval-every 100 --eval-batches 10 || exit /b 1
%PY% -m ganitguru.scratch_llm.train --config tiny --stage sft --tokens data\tokens_smoke --init checkpoints\tiny_pre\best.pt --out checkpoints\tiny_sft --device cpu --steps 300 --batch 16 --lr 1e-3 --min-lr 1e-4 --warmup 30 --eval-every 100 --eval-batches 10
