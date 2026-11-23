#!/usr/bin/env bash
# Overnight chain (Git Bash): OCR v1 finish -> OCR v2 fine-tune -> base pretrain -> SFT -> evals.
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
PY=.venv/Scripts/python
log() { echo "[$(date '+%F %T')] $*"; }

log "waiting for OCR v1 training to finish"
until [ -f checkpoints/ocr/result.json ]; do $PY -c "import time; time.sleep(30)"; done
log "OCR v1 done: $(tr -d '\n' < checkpoints/ocr/result.json)"

if [ ! -f checkpoints/ocr_v2/result.json ]; then
  log "OCR v2 fine-tune (adds step lines like '=35+3', 'x=8')"
  $PY -m ganitguru.scratch_ocr.train --init checkpoints/ocr/best.pt --steps 3000 --lr 3e-4 --eval-every 500 \
      --out checkpoints/ocr_v2 || log "OCR v2 failed"
fi
if [ -f checkpoints/ocr_v2/best.pt ]; then
  [ -d checkpoints/ocr_v1 ] || cp -r checkpoints/ocr checkpoints/ocr_v1
  cmp=$($PY scripts/ocr_compare.py checkpoints/ocr_v1/best.pt checkpoints/ocr_v2/best.pt | tail -1)
  log "OCR compare (same new test set): $cmp"
  echo "$cmp" > results/ocr_compare.json
  better=$($PY -c "import json,sys; d=json.loads(sys.argv[1]); v=list(d.values()); print(int(v[1]['cer'] < v[0]['cer']))" "$cmp")
  if [ "$better" = "1" ]; then
    cp checkpoints/ocr_v2/best.pt checkpoints/ocr/best.pt
    log "OCR v2 is better: installed as checkpoints/ocr/best.pt (v1 kept in checkpoints/ocr_v1)"
  else
    log "OCR v2 not better: keeping v1"
  fi
fi

pretrain() {
  $PY -m ganitguru.scratch_llm.train --config base --stage pretrain --out checkpoints/base_pre \
    --steps 30000 --batch "$1" --accum "$2" --lr 6e-4 --min-lr 6e-5 --warmup 500 \
    --eval-every 1000 --eval-batches 20 --save-every 1000 --time-budget-h 3.2 --resume
}
log "base pretrain"
pretrain 16 2 || { log "pretrain failed (OOM?) - retrying with batch 8 x accum 4"; pretrain 8 4; } || { log "pretrain failed"; exit 1; }

sft() {
  $PY -m ganitguru.scratch_llm.train --config base --stage sft --init checkpoints/base_pre/best.pt --out checkpoints/base_sft \
    --steps 30000 --batch "$1" --accum "$2" --lr 3e-4 --min-lr 3e-5 --warmup 300 \
    --eval-every 1000 --eval-batches 20 --save-every 1000 --time-budget-h 2.4 --resume
}
log "base SFT"
sft 16 2 || { log "SFT failed - retrying with batch 8 x accum 4"; sft 8 4; } || { log "SFT failed"; exit 1; }

log "eval (text)"
$PY -m ganitguru.scratch_llm.eval --ckpt checkpoints/base_sft/best.pt --per-chapter 40 --attempts 400 --out results
log "eval (photo pipeline, synthetic pages)"
$PY scripts/eval_pages.py --n 200 --device cuda
log "all done"
