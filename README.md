# GanitGuru

An AI maths teacher for CBSE students (Class 6 focus, solves up to Class 8, NCERT *Ganita Prakash*).
A student photographs their notebook, or types a question. GanitGuru checks the photo, rates the handwriting,
reads the work, solves the sum step by step and finds the first wrong step. It then writes warm,
specific feedback in English or Hindi.

> **Photos are switched on in this install** (`ENABLE_VISION=true` in `.env`). The code default is `false`, text-only.
> The student types the question, and optionally their working (one step per line) and answer. GanitGuru
> solves it, marks the working and points to the first wrong step. In this mode:
> - photos sent to `/evaluate` get HTTP 400;
> - `image_check` and `handwriting` are `null`;
> - engine 2 needs only a text model;
> - vision tests are skipped.
>
> The photo code (quality checks, OCR, handwriting rater) and its tests are kept unchanged. To turn photos
> back on, set `ENABLE_VISION=true` in `.env` and restart the server. Run `pytest -m vision` to check the parked
> part. A photo-trained OCR checkpoint is needed in `checkpoints/ocr/` (`scripts\train-ocr.bat`).

There are two engines behind one JSON schema:

* **Engine 1 (offline, built from scratch).** OpenCV checks, a from-scratch CRNN OCR and a from-scratch
  48M-parameter GPT with a calculator tool. No pretrained weights are used anywhere.
* **Engine 2 (online).** A vision LLM via Groq, with Gemini and OpenRouter as fallbacks, plus the same
  local image checks.

Both engines pass their final answer through an **exact verifier** (SymPy + `fractions.Fraction`). The
verifier is the source of truth. If the model and the verifier disagree on a question the verifier
understands, the student sees the verified answer.

## Teacher mode: exam-copy evaluation (branch `exam-evaluator`)

A teacher uploads the marking scheme and a class's answer copies, typed or scanned. Open
`http://localhost:8000/exam` and press "Load demo exam" to try it with no API key.

* **Marking scheme in CBSE style.** M (method), A (accuracy) and B (formula) marks per value point, plus
  answer marks. Load it from JSON, YAML or CSV. The verifier checks every answer and fills in missing ones.
* **Step marks.**
  * Value points are matched in any order.
  * A correct alternative method gets full marks.
  * Follow-through gives M marks only after an error.
  * A numeric fallback checks working the parser cannot read.
* **Review queue.** Unreadable handwriting, answers without working, follow-through and unparseable lines
  lower the confidence. Low-confidence answers go to the teacher, and an optional LLM second opinion is
  shown, never applied. The teacher's marks survive re-marking and are exported as labelled data.
* **Outputs.** Marks sheet (CSV/Excel), question-wise class report (average, full marks, commonest first
  mistake) and per-answer feedback.
* **Tutor agent.** It reads a student's marked copies, finds weak topics, and builds practice from the
  verified generators, so the LLM never writes an answer. The verifier marks the practice. It is a
  tool-calling loop with guardrails and a rules fallback, and every LLM call is traced.
* **Model work** (code ready, runs on a GPU PC):
  * QLoRA fine-tune of Qwen2.5-Math-1.5B on the verified corpus;
  * comparison of the scratch GPT, the fine-tuned model, an API model and a GGUF model on real NCERT sets;
  * GRPO with the verifier as the reward.
  See `brain/PLAN.md` and `brain/GPU_PC_HANDOFF.md`. Results will be added here once measured.

## Problem statement

A CBSE Class 6–8 student doing maths homework rarely gets quick feedback. Parents may not know the new NCERT
*Ganita Prakash* methods, and a final answer alone does not show where the working went wrong.

## Solution

GanitGuru reads a typed question (or a notebook photo), solves it step by step, checks the student's working
and points to the first wrong step, then gives short feedback in English or Hindi. Every final answer is
checked by an exact verifier (SymPy and fractions), so the student never sees an unverified answer.

## Architecture

```mermaid
flowchart LR
    IMG[Photo / typed question] --> Q[vision/quality.py<br/>blur, light, skew, page, ink]
    Q -->|bad photo| RETAKE[ask to retake]
    Q --> HW[vision/handwriting.py<br/>explainable 0-10 rating]
    Q --> E1OCR[scratch_ocr<br/>line segmentation + CRNN-CTC]
    Q --> E2LLM[engine2: vision LLM<br/>Groq → Gemini → OpenRouter]
    E1OCR --> E1LLM[scratch_llm GPT<br/>solve + judge, &lt;calc&gt; tool]
    E1LLM --> V[verifier<br/>SymPy + Fraction]
    E2LLM --> V
    E2LLM -. verifier can't parse .-> CHK[text-only LLM checker]
    CHK --> V
    HW --> OUT
    V --> OUT[shared JSON schema]
    OUT --> API[FastAPI /evaluate] --> UI[mobile upload page]
    API --> DB[(SQLite history)]
```

| Module | What it does |
|---|---|
| `curriculum/syllabus.py` | Class 6–8 chapters → topic tags. Unconfirmed titles are flagged (`confirmed=False`). |
| `verifier/` | Safe AST evaluator (no `eval`), equivalent-form answer comparison (3/6 = 0.5, 2x+3 = 3+2x, 1 m = 100 cm, ₹/Rs, ratios, factorisations), 50+ solvers, free-text question parser |
| `data_gen/` | 68 question families × 3 phrasings, 17 realistic mistake models with teacher critique, Hindi variants, global dedupe, split by template (`build_corpus.py`), NCERT PDF ingest |
| `scratch_llm/` | BPE tokenizer (every digit its own token), hand-written GPT (RoPE, RMSNorm, SwiGLU, SDPA, tied weights), `<calc>` tool loop, trainer, eval |
| `scratch_ocr/` | EMNIST digits/x plus stroke-drawn operators rendered as notebook lines; CRNN + BiLSTM + CTC |
| `vision/` | Quality checks, line/word/char segmentation, handwriting features → sub-scores → feedback, calibration |
| `engine1/`, `engine2/` | The two teacher pipelines |
| `finalize.py` | Shared verifier step: override wrong answers, re-mark the student, LLM checker fallback |
| `server/` | FastAPI app, SQLite store, upload page |

## Quick start (Windows)

```bat
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
.venv\Scripts\python -m pip install -r requirements.txt
scripts\test.bat
scripts\serve.bat            REM then open http://localhost:8000
```

To try it from a phone, connect the phone to the same Wi-Fi and open `http://<PC's IP>:8000`. Find the IP with `ipconfig`.
For engine 2, copy `.env.example` to `.env` and add `GROQ_API_KEY` (and optionally the Gemini or OpenRouter keys).
`python -m ganitguru.engine2.providers --list` shows which models were picked from the live `/models` lists.

Every `scripts\*.bat` file has a matching `make` target for Linux, Colab or Git Bash: `gen-data`, `train-tok`,
`train-llm-tiny`, `train-llm-base`, `train-ocr`, `eval`, `serve`, `test`.

## Training each part

| Step | Command | Measured time on this PC (RTX 3050 6 GB, 16-thread CPU) |
|---|---|---|
| Corpus (2M verified samples) | `scripts\gen-data.bat` | 150 s |
| Tokenizer | `scripts\train-tok.bat` | 23 s |
| Pretokenise (both stages) | part of `train-llm-base.bat` | not timed separately |
| Tiny GPT smoke test (CPU) | `scripts\train-llm-tiny.bat` | 27 min pretrain (600 steps) + 18 min SFT (300 steps) |
| OCR (CRNN) | `scripts\train-ocr.bat` | 56 min (15,000 steps), then a 9 min fine-tune on step lines (v2) |
| Base GPT pretrain + SFT | `scripts\train-llm-base.bat` | 3.0 h pretrain (9,418 steps, stopped by the 3.2 h time budget) + 1.9 h SFT (7,056 steps) |
| Evaluation | `scripts\eval.bat` | 23 min, plus 11 min for `scripts/eval_steps.py` and 14 min for `scripts/eval_pages.py` |

Colab: `notebooks/train_colab.ipynb` runs the same pipeline on a T4 and stores checkpoints on Drive.

Handwriting calibration: score about 100 sheets yourself and write a CSV with `image,score` (score 0–10).
Then run `scripts\calibrate.bat data\handwriting_scores.csv`. It fits the sub-score weights, reports
cross-validated MAE, and only overwrites `configs/handwriting_weights.yaml` if the fitted weights do better.

## Results

Measured on 2026-11-23 with `checkpoints/base_sft/best.pt` (46.29M parameters). Full reports are in `results/`.

**What a student sees (engine 1, through the server).** `scripts/test_class6.py --mode http` sends 66 hand-written
Class 6 questions (every Ganita Prakash chapter) and 8 student workings with a known mistake to `/evaluate`.
The expected answers were worked out by hand, not by the verifier.

| Check | Result |
|---|---|
| Final answer correct | 66/66 (65 checked by the verifier; 1 drawing question gets an honest "cannot check" reply) |
| First wrong step found (8 workings) | 8/8 |
| Answers shown with worked steps | 66/66 |
| Average time per question (RTX 3050) | 4.2 s |

When the model's own working is wrong, the verifier's worked steps (`verifier/explain.py`) replace it.
On 20,000 held-out corpus questions the verifier parses 9,547 and agrees with the stored answer on all of them.

**The model on its own** (`results/eval_base_sft.txt`, held-out templates, before any verifier correction):

| Set | n | Correct |
|---|---|---|
| Class 6 | 320 | 54.7% |
| Class 7 | 480 | 68.8% |
| Class 8 | 360 | 53.9% |
| All | 1,160 | 60.3% |
| Real NCERT questions (`data/ncert_eval.jsonl`) | 41 | 2.4% (1/41) |

Weakest chapters: Patterns in Mathematics (7.5%), Quadrilaterals (10%), Finding Common Ground (15%).

**Marking student work** (held-out synthetic attempts): right/wrong verdict 400/400; first wrong step 54/54.
`scripts/eval_steps.py` on 300 wrong + 150 correct attempts: model alone 100%, with the verifier's step checker 95.8%.
The step checker is weak on `decimal_places` mistakes (18.2%).

**Photos** (`scripts/eval_pages.py`, synthetic notebook pages written with EMNIST test-set handwriting): 200 pages, 14 min.

| Measure | Result |
|---|---|
| Photo wrongly rejected as bad | 8/200 (4%) |
| Written lines read exactly | 60.2% |
| Question read well enough to solve | 43.5% |
| Right/wrong verdict correct | 70.5% (integers 83%, fractions 73%, equations 70%, column addition 57%) |
| First wrong step correct (wrong pages) | 93.7% |

Single lines are read well (97.5% exact, below); whole pages are much weaker because splitting a page into lines
and characters loses accuracy. Typed questions are the reliable input for now.

**OCR** (`results/ocr_compare.json`): CRNN v2 reads 97.5% of synthetic test lines exactly (character error rate 0.34%).

## Honest limitations

* **The model alone is weak on real textbook wording.** It solves 1 of 41 real NCERT questions on its own. Students
  get correct answers because the verifier recognises the question type. If a question is worded in a way the
  verifier does not recognise, the student gets the model's answer and the page shows an orange "not checked" warning.
* **Photos are weak.** On synthetic pages the right/wrong verdict is correct 70.5% of the time and only 60% of lines are
  read exactly. No real notebook photos have been measured; expect them to do worse (lighting, paper, layout).
* **Handwriting weights are hand-set**, not fitted to a teacher's scores (`configs/handwriting_weights.yaml`,
  `fitted_on: null`). Run `scripts\calibrate.bat` with about 100 teacher-scored sheets.
* **Drawing and proof questions** (constructions, "explain why") are not answered. The app says so instead of guessing.
* **The verifier's step checker misses many decimal-place slips** (18.2% caught).
* **Engine 2 needs an API key** (`GROQ_API_KEY` in `.env`); without one it returns an error and engine 1 still works.
* **Chapter titles for Class 8 Part 2** are partly unconfirmed (`confirmed=False` in `curriculum/syllabus.py`).
* **No login.** Anyone on the same Wi-Fi can use the server and read a student's history by ID.

## Features

- Step-by-step solving and first-wrong-step detection.
- Exact verifier with equivalent-form matching (3/6 = 0.5, 2x+3 = 3+2x, units, ratios).
- Two engines: an offline one built from scratch (CRNN OCR, 48M-parameter GPT with a calculator tool)
  and an online one using vision LLMs (Groq, with Gemini and OpenRouter fallbacks).
- Photo quality checks and an explainable 0–10 handwriting score.
- Feedback in English or Hindi; history stored in SQLite.

## Tech stack

Python, PyTorch, SymPy, OpenCV, FastAPI, SQLite, Groq, Gemini, OpenRouter, pytest.

<!-- 8-layer -->
