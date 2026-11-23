# GanitGuru: use `make <target>` (Linux/Colab/Git Bash) or scripts\<target>.bat on Windows.
PY ?= python
N ?= 2000000

.PHONY: test gen-data gen-data-small ncert tokens train-tok train-llm-base train-ocr eval serve train-llm-tiny train-llm-base train-ocr eval serve

test:
	$(PY) -m pytest -q

gen-data:
	$(PY) -m ganitguru.data_gen.build_corpus --n $(N) --out data/corpus

gen-data-small:
	$(PY) -m ganitguru.data_gen.build_corpus --n 20000 --out data/corpus_small

ncert:
	$(PY) -m ganitguru.data_gen.ncert_ingest --pdfs data/ncert_pdfs --out data/ncert_eval.jsonl

train-tok:
	$(PY) -m ganitguru.scratch_llm.tokenizer --corpus data/corpus --out checkpoints/tokenizer.json

tokens:
	$(PY) -m ganitguru.scratch_llm.data --stage pretrain --out data/tokens
	$(PY) -m ganitguru.scratch_llm.data --stage sft --out data/tokens

# CPU smoke test on a 60k-row subset (about 25 min pretrain + 12 min SFT on a 16-core CPU)
train-llm-tiny:
	$(PY) -m ganitguru.scratch_llm.data --stage pretrain --out data/tokens_smoke --splits train --limit 60000
	$(PY) -m ganitguru.scratch_llm.data --stage pretrain --out data/tokens_smoke --splits val test --limit 5000
	$(PY) -m ganitguru.scratch_llm.data --stage sft --out data/tokens_smoke --splits train --limit 60000
	$(PY) -m ganitguru.scratch_llm.data --stage sft --out data/tokens_smoke --splits val test --limit 5000
	$(PY) -m ganitguru.scratch_llm.train --config tiny --stage pretrain --tokens data/tokens_smoke --out checkpoints/tiny_pre --device cpu --steps 600 --batch 16 --lr 2e-3 --min-lr 2e-4 --warmup 50 --eval-every 100 --eval-batches 10
	$(PY) -m ganitguru.scratch_llm.train --config tiny --stage sft --tokens data/tokens_smoke --init checkpoints/tiny_pre/best.pt --out checkpoints/tiny_sft --device cpu --steps 300 --batch 16 --lr 1e-3 --min-lr 1e-4 --warmup 30 --eval-every 100 --eval-batches 10

# RTX 3050 6 GB: bf16 + gradient checkpointing, 16k tokens/step
train-llm-base: tokens
	$(PY) -m ganitguru.scratch_llm.train --config base --stage pretrain --out checkpoints/base_pre --steps 10000 --batch 16 --accum 2 --lr 6e-4 --min-lr 6e-5 --warmup 500 --eval-every 1000 --save-every 1000
	$(PY) -m ganitguru.scratch_llm.train --config base --stage sft --init checkpoints/base_pre/best.pt --out checkpoints/base_sft --steps 8000 --batch 16 --accum 2 --lr 3e-4 --min-lr 3e-5 --warmup 300 --eval-every 1000 --save-every 1000

train-ocr:
	$(PY) -m ganitguru.scratch_ocr.train --steps 15000 --out checkpoints/ocr

eval:
	$(PY) -m ganitguru.scratch_llm.eval --ckpt checkpoints/base_sft/best.pt --per-chapter 40 --attempts 400 --out results

serve:
	$(PY) -m uvicorn ganitguru.server.app:app --host 0.0.0.0 --port 8000
