@echo off
REM From-scratch CRNN OCR on synthetic handwritten-maths lines (downloads EMNIST/MNIST on first run)
cd /d %~dp0..
set PYTHONIOENCODING=utf-8
.venv\Scripts\python -c "import torchvision as t; t.datasets.EMNIST('data/emnist', split='digits', download=True); t.datasets.MNIST('data/emnist', download=True)" || exit /b 1
.venv\Scripts\python -m ganitguru.scratch_ocr.train --steps 15000 --out checkpoints\ocr
