#!/usr/bin/env bash
# Resume after the 2026-11-23 00:26 stop: finish SFT from step 1000 with the SAME schedule (steps fixed at 7056,
# no time budget), then the text eval, the curated NCERT set and the step-checking eval.
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
PY=.venv/Scripts/python
log() { echo "[$(date '+%F %T')] $*"; }
log "resume SFT"
$PY -m ganitguru.scratch_llm.train --config base --stage sft --init checkpoints/base_pre/best.pt --out checkpoints/base_sft \
  --steps 7056 --batch 16 --accum 2 --lr 3e-4 --min-lr 3e-5 --warmup 300 --eval-every 1000 --eval-batches 20 \
  --save-every 1000 --resume || { log "SFT failed"; exit 1; }
log "eval (text + NCERT + mistakes)"
$PY -m ganitguru.scratch_llm.eval --ckpt checkpoints/base_sft/best.pt --per-chapter 40 --attempts 400 --out results
log "eval (step checking: model vs model + verifier)"
$PY scripts/eval_steps.py --ckpt checkpoints/base_sft/best.pt --n-wrong 300 --n-correct 150 --device cuda \
  > results/eval_steps_base_sft.txt 2>&1
log "all done"
