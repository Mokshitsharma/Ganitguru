@echo off
REM Train the BPE tokenizer on the generated corpus
cd /d %~dp0..
set PYTHONIOENCODING=utf-8
.venv\Scripts\python -m ganitguru.scratch_llm.tokenizer --corpus data\corpus --out checkpoints\tokenizer.json
