@echo off
REM Extract the held-out NCERT eval set from PDFs you placed in data\ncert_pdfs
cd /d %~dp0..
set PYTHONIOENCODING=utf-8
.venv\Scripts\python -m ganitguru.data_gen.ncert_ingest --pdfs data\ncert_pdfs --out data\ncert_eval.jsonl
