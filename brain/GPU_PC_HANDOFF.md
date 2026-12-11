# GPU PC handoff: training and measurement

For a fresh Claude session on the GPU PC (Windows, RTX 3050 6 GB). All code already exists and is tested on
CPU. This session installs the GPU stack, runs the steps below in order, records the numbers, and commits
locally after each step.

## Rules for this session

- Never push, deploy or create repos. The user runs `git push`. Commit locally after each finished step;
  never add Claude attribution or co-author lines.
- Report only what was measured. No placeholder or estimated numbers in README, results or commit messages.
- Long runs: start them in the background with a time budget (configs already have `time_budget_hours`).
  Check the logs, and if a run fails, fix the cause and restart. Do not wait in sleep loops.
- Never delete anything under `data/` except files this session created. Never delete `checkpoints/` of
  earlier runs.
- If a step fails twice for the same reason, write the error and what was tried into
  `brain/GPU_PROGRESS.md` and move on to the next independent step.
- Keep `brain/GPU_PROGRESS.md` updated after every step: status, time taken, key numbers, files written.

## G0. Setup (about 30 min)

1. Get the code: `git clone <private repo> ganitguru-exam` and `git checkout exam-evaluator`, or use the
   folder the user copied. Work in that folder.
2. Python 3.11 venv:
   ```
   py -3.11 -m venv .venv
   .venv\Scripts\python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
   .venv\Scripts\python -m pip install -r requirements.txt -r requirements-gpu.txt
   ```
3. `.venv\Scripts\python -c "import torch;print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"`
   must print True and the GPU name.
4. `.venv\Scripts\python -m pytest -q`: all tests, now including the torch ones. Record the count.
5. Write the exact installed versions of transformers, peft, trl, accelerate, datasets and bitsandbytes into
   `requirements-gpu.txt` as `==` pins. Commit.
6. `.env`: copy from the dev PC (GROQ_API_KEY, plus GEMINI/OPENROUTER if the user added them).

## G1. Scratch-model baseline

The old checkpoints (`checkpoints/base_sft/best.pt`, about 2.8 GB with OCR) may still be on this PC in the
original GanitGuru folder. Search only folders the user names. If found, copy `checkpoints/` here.
Otherwise retrain: `scripts\gen-data.bat`, `scripts\train-tok.bat`, `scripts\train-llm-base.bat` (README:
about 3 h pretraining plus 1.9 h SFT).

```
.venv\Scripts\python -m ganitguru.eval.model_eval --solver scratch --model checkpoints/base_sft/best.pt --name scratch
```
Expect the README's old numbers to roughly hold: about 60% synthetic, and NCERT 1/41. The frozen set (225)
was never reported for the model on its own, so this is its first number.

## G2. API baseline (uses free quota)

```
.venv\Scripts\python -m ganitguru.eval.model_eval --solver api --name api --sets frozen,ncert --price-in 0.15 --price-out 0.75
```
If rate limits stop it, rerun with `--limit 120` and say so in the results.

## G3. SFT data (about 5 min, CPU)

```
.venv\Scripts\python -m ganitguru.finetune.prepare --generate 60000 --out data/sft
```

## G4. LoRA fine-tune (overnight)

1. Smoke test first: `.venv\Scripts\python -m ganitguru.finetune.train_lora --smoke` must finish and write
   `checkpoints/lora_qwen_math_1p5b_smoke/final/run_info.json`.
2. If it runs out of memory, change these in `configs/finetune.yaml`, one at a time, and retry:
   - `per_device_batch_size` to 2 and `grad_accum` to 16;
   - then `max_seq_length` to 512;
   - then `base_model` to `Qwen/Qwen2.5-0.5B-Instruct`.
   Record which one worked.
3. Full run in the background: `.venv\Scripts\python -m ganitguru.finetune.train_lora`. The time budget is
   6 h, after which the run saves and stops. Log to `results/train_lora.log`.
4. Commit `run_info.json` (copy it to `results/lora_run_info.json`; checkpoints are git-ignored).

## G5. Evaluate the fine-tuned model

```
.venv\Scripts\python -m ganitguru.eval.model_eval --solver hf --model Qwen/Qwen2.5-Math-1.5B-Instruct --name qwen_base
.venv\Scripts\python -m ganitguru.eval.model_eval --solver hf --model Qwen/Qwen2.5-Math-1.5B-Instruct --adapter checkpoints/lora_qwen_math_1p5b/final --name qwen_ft
.venv\Scripts\python -m ganitguru.eval.model_eval --compare results/model_eval/scratch.json results/model_eval/api.json results/model_eval/qwen_base.json results/model_eval/qwen_ft.json > results/model_compare.md
```
The key question is real-question accuracy (frozen, ncert): did the fine-tune fix the scratch model's 2.4%?

## G6. GGUF and CPU serving

1. `.venv\Scripts\python -m ganitguru.finetune.merge --base Qwen/Qwen2.5-Math-1.5B-Instruct --adapter checkpoints/lora_qwen_math_1p5b/final --out checkpoints/merged_qwen_math_1p5b`
2. llama.cpp: download a Windows release from github.com/ggml-org/llama.cpp/releases (CUDA and CPU zips)
   and clone the repo for `convert_hf_to_gguf.py` (`pip install -r requirements/requirements-convert_hf_to_gguf.txt`).
   Then follow `scripts/export_gguf.sh` (run it in Git Bash with `LLAMA_CPP=<path>`, or run the same three
   commands by hand).
3. Serve the Q4_K_M model on the CPU (`-ngl 0`), then:
   - `scripts/bench_serving.py --concurrency 1 4`
   - `model_eval --solver openai --name qwen_ft_q4_cpu`
   Repeat on the GPU (`-ngl 99`) as `qwen_ft_q4_gpu`.
4. Add the rows to `results/model_compare.md`, and the serving numbers to `results/serving/`.

## G7. GRPO with verifier rewards (overnight)

```
.venv\Scripts\python -m ganitguru.rl.data --n 8000 --weights results/model_eval/qwen_ft.json
.venv\Scripts\python -m ganitguru.rl.train_grpo --smoke
.venv\Scripts\python -m ganitguru.rl.train_grpo
.venv\Scripts\python -m ganitguru.eval.model_eval --solver hf --model checkpoints/grpo_qwen_math_1p5b/sft_merged --adapter checkpoints/grpo_qwen_math_1p5b/final --name qwen_grpo
```
- If GRPO runs out of memory: set `num_generations` to 2 and `per_device_batch_size` to 2, then try
  `max_completion_length: 256`.
- Report the reward curve (first and last values from `run_info.json`).
- Report before and after per set, and for the weakest chapters of the G5 report.

## G8. Write-up

- `results/README_RESULTS.md`: one table per question (real accuracy, cost, latency, effect of RL), each with
  the command that produced it and the date.
- Update `brain/GPU_PROGRESS.md`, then commit. Tell the user what to push.

## Known risks

- TRL changes its API often. If an argument name is rejected (for example `max_length` in SFTConfig, or
  `max_prompt_length` in GRPOConfig), check the installed version's docs and fix the script. Note the fix in
  the commit message.
- bitsandbytes on Windows needs a version of at least 0.43. If 4-bit loading fails, try `load_in_4bit: false`
  with the 0.5B model.
- `ScratchSolver` and the old checkpoints use the original tokenizer path stored in the checkpoint. If it is
  not found, look at `scratch_llm/generate.py:_find_tokenizer`.
