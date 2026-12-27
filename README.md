# GanitGuru

An AI maths teacher for CBSE students (Class 6 focus, solves up to Class 8, NCERT *Ganita Prakash*).
A student photographs their notebook, or types a question. GanitGuru checks the photo, rates the handwriting,
reads the work, solves the sum step by step and finds the first wrong step. It then writes warm,
specific feedback in English or Hindi.

<!-- headline -->
- **66 of 66** Class 6 test questions answered correctly, each with worked steps
- First wrong step found in **8 of 8** student workings
- A 48M-parameter GPT and an OCR model trained **from scratch**, plus an exact SymPy verifier

[**Research notes**](docs/RESEARCH_NOTES.md)
<!-- /headline -->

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

## Problem statement

A CBSE Class 6–8 student doing maths homework rarely gets quick feedback. Parents may not know the new NCERT
*Ganita Prakash* methods, and a final answer alone does not show where the working went wrong.

## Solution

GanitGuru reads a typed question (or a notebook photo), solves it step by step, checks the student's working
and points to the first wrong step, then gives short feedback in English or Hindi. Every final answer is
checked by an exact verifier (SymPy and fractions), and an answer the verifier cannot check is marked "not checked".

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

**OCR** (`results/ocr_compare.json`): CRNN v2 reads 97.5% of synthetic test lines exactly (character error rate 0.34%).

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
