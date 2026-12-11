# GanitGuru Exam: plan

GanitGuru started as a tool for one student and one question. This version adds exam-copy evaluation. A
teacher uploads a class's maths answer copies and the marking scheme. GanitGuru awards CBSE-style step
marks, sends the answers it is unsure of to the teacher, and exports a marks sheet. A tutor agent then
builds verified practice for each student. On top of that come model upgrades: a LoRA fine-tune, a real
evaluation, and RL with the verifier as the reward.

Decisions (2026-12-11):
- Maths only.
- The main user is a teacher grading a class.
- Separate folder: `E:\Projects\04-ML-and-XAI\ganitguru-exam`, branch `exam-evaluator`, no remote yet.
- ML order: LoRA fine-tune plus real evaluation first, GRPO second.
- All code is written on the dev PC (no NVIDIA GPU).
- Training runs later on the GPU PC, in a separate Claude session left on overnight.

Work is split by machine. Each part can be picked up by a fresh Claude session.

| Part | Where | File |
|---|---|---|
| A. Code (done) | dev PC | this file, "Done" below |
| B. Training and measurement | GPU PC, new Claude session | `brain/GPU_PC_HANDOFF.md` (paste `brain/GPU_SESSION_PROMPT.md` to start) |
| C. Data only a person can make | the user | "Human tasks" below |
| D. Later dev-PC work | dev PC | "Dev PC: next" below |

## A. Done on the dev PC (2026-12-11)

Tests: 801 pass, 6 skipped, on CPU without torch. Torch tests are skipped when torch is missing, and they
run on the GPU PC.

- **Phase 0.**
  - A Groq 429 (rate limit) now falls straight through to the next provider. Only the last provider waits,
    and it honours Retry-After (capped by `retry.max_wait_s`).
  - `/health` warns when only one provider is usable.
  - Engine 2 no longer imports torch.
- **Phase 1, teacher mode** (`ganitguru/exam/`, `server/exam_routes.py`, `/exam` page):
  - The marking scheme uses CBSE M, A and B marks. It loads from JSON, YAML or CSV, and the verifier checks
    it: it fills in empty answers and flags conflicts.
  - The step marker covers: value points in any order, alternative methods, follow-through for M marks
    only, formula lines, and a numeric chain fallback when the step checker cannot read a line. It also
    gives a confidence score and a review queue.
  - Copy segmentation handles Q1 / 2. / 3(b) / Ans and reads the name and roll number.
  - Transcription: vision-LLM transcriber and scratch-OCR transcriber, PDF to pages with pypdfium2, and a
    page-quality check.
  - Optional LLM second opinion on review items (never applied automatically).
  - SQLite store; teacher overrides are kept when a copy is re-marked.
  - Exports: CSV, Excel (marks, question analysis, feedback), and teacher corrections as JSONL.
  - Demo exam in `data/exam_demo`.
- **Phase 2, evaluation tools** (`ganitguru/eval/`):
  - Synthetic exam-copy sets built from the generators and mistake models.
  - Agreement metrics: exact, within 0.5 and 1 mark, MAE, review rate, first-wrong-step accuracy.
  - CI gate at 95%.
  - Human-set format in `data/exam_eval/README.md`.
  - The synthetic agreement is 100% on 3 seeds. That only shows the gate works, not real accuracy.
- **Phase 3 code** (not run):
  - `finetune/prepare.py` builds SFT chat data from train-split templates only.
  - `finetune/train_lora.py` runs QLoRA with TRL SFT on completions only, with a time budget and `run_info.json`.
  - `finetune/merge.py` merges the adapter; `scripts/export_gguf.sh` converts to GGUF.
  - `eval/model_eval.py` compares solvers (scratch, hf, openai-compatible, api) on the frozen set (225),
    NCERT (41), synthetic held-out questions, and a real Class 7-8 set once it exists.
  - `scripts/bench_serving.py` load-tests a model server.
- **Phase 4 code** (not run):
  - `rl/reward.py` gives verifier rewards for correctness, format, step validity and marking.
  - `rl/data.py` builds prompts weighted toward weak chapters.
  - `rl/train_grpo.py` runs TRL GRPO.
- **Phase 5:**
  - `tutor/agent.py` is a tool-calling tutor agent with guardrails: tools only, known topics only, and
    practice only from the generators. It falls back to a rules planner.
  - Practice answers are marked by the verifier.
  - Tracing: JSONL spans for every LLM call and agent step, with tokens and estimated cost, and
    `/api/traces/summary`.
  - GitHub Actions CI.
- **Phase 6:** a Dockerfile for the text-only demo and a free Hugging Face Space kit in `deploy/hf-space/`.

## B. GPU PC: training and measurement

See `brain/GPU_PC_HANDOFF.md`. Order:
- G0: setup
- G1: scratch baseline
- G2: API baseline
- G3: SFT data
- G4: LoRA training (overnight)
- G5: evaluate the fine-tuned model
- G6: GGUF serving and benchmark
- G7: GRPO training (overnight)
- G8: write up the results

Each step writes its numbers to `results/` and commits locally. The user pushes.

## C. Human tasks (the user)

1. **Real copies for the evaluation (most important).** Collect 20+ real Class 6-8 answer copies (with
   permission, names removed) and mark them yourself on paper. Then put them in `data/exam_eval/<exam>/`
   in the format in `data/exam_eval/README.md`. Without this there is no real accuracy number.
2. **Real Class 7-8 questions.** Add 150+ NCERT Class 7-8 exercise questions with hand-checked answers to
   `data/eval_sets/real_c78.jsonl`. One row each:
   `{"id": "C7-001", "question": "...", "answer": "...", "kind": "num|set|seq|bool|symbol|solution", "class": 7, "chapter": "..."}`.
   The frozen set (225) covers only Class 6.
3. **API keys.** Add `GEMINI_API_KEY` and/or `OPENROUTER_API_KEY` to `.env` on both PCs, so a Groq rate
   limit has a fallback (free tiers).
4. **Moving the code to the GPU PC.** Either create a private GitHub repo and push `exam-evaluator`, or copy
   the folder (without `.venv`). See handoff step G0.

## D. Dev PC: next (after the GPU results exist)

1. README: a "Teacher mode" section plus the results tables from G5 and G7. Update the portfolio and the
   interview PDF with the real numbers only.
2. Scanned copies, tested for real: set `ENABLE_VISION=true` with a Groq vision model, photograph 3 real
   copies, check transcription quality, and tune `TRANSCRIBE_PROMPT` and the segmenter.
3. Hugging Face Space: build it with `deploy/hf-space/build.ps1`; the user pushes.
4. Short demo video (`/brag`) of teacher mode: load demo, mark, review, report, practice.
5. When the GPU PC trains a better OCR (`scripts/train-ocr.bat` on notebook photos), use `ScratchTranscriber`
   as the offline path.
