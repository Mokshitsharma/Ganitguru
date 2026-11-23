# GanitGuru: Prototype Report

*Status on 23 November 2026. Every number in this report was measured on that day on this PC
(RTX 3050 6 GB GPU, 16-thread CPU). Source files for each number are named in brackets.*

Demo video: `docs/demo/GanitGuru_prototype_demo.mp4` (2 min 30 s, recorded from the live app).

---

## 1. Summary

GanitGuru is an AI maths teacher for CBSE Class 6 students (NCERT *Ganita Prakash*). It can also solve
Class 7 and 8 questions. A student types a question, and can add their own working and answer. A photo of the
notebook also works, as a beta. GanitGuru then:

1. solves the question step by step;
2. checks the answer with an exact maths checker;
3. marks the student's working and points to the first wrong step;
4. writes kind, specific feedback in English or Hindi;
5. for photos, checks photo quality and gives a handwriting score out of 10.

**Verdict:**
- **Prototype: ready.** It works end to end and is safe to demo.
- **MVP: not yet.** Launch typed Class 6 questions first and keep photos as beta. Section 6 lists what is needed.

| Headline number | Result |
|---|---|
| Hand-written Class 6 test questions answered correctly in the app (all 10 chapters) | **66 / 66** |
| Student mistakes located (first wrong step) | **8 / 8** |
| Wrong answers shown as "checked" (on 9,547 questions with known answers) | **0** |
| Offline model's own accuracy, Class 6 (no checker) | **54.7%** |
| Offline model's own accuracy, real NCERT textbook questions | **1 / 41** |
| Online model's own accuracy, Class 6 (answered questions) | **54 / 59** |
| Photo pages: right/wrong verdict correct (synthetic pages) | **70.5%** |

---

## 2. What the product does

### For the student

- **Typed question** (main path). For example: `Evaluate: 3/4 + 5/6`. The student can add their working,
  one step per line, and their answer.
- **Photo** (beta). The phone opens the camera from the web page.
- **Language**: English or हिन्दी.
- **Teacher**:
  - offline: the model built from scratch, runs on this PC;
  - online: Groq `openai/gpt-oss-120b`;
  - compare both: shows both results side by side and says whether they agree.
- **Student ID** (optional): saves each check in a history, and for photos, a handwriting-score trend.

### What the student sees

- **Solution:** worked steps and the final answer.
- **A trust label on every answer:**
  - "✓ checked by GanitGuru's calculator", or
  - an orange box: "⚠ This answer is not checked. It may be wrong…".
- **Their own steps,** with the first mistake highlighted in red.
- **Teacher feedback** and a "next time" hint.
- **For photos:** a photo check (blurry, dark, tilted, cropped or blank) and a handwriting score from 0–10 with
  five sub-scores: legibility, size consistency, alignment, spacing and neatness.
- **Drawing and proof questions:** an honest reply that it cannot check them, instead of a guess.

### How it works

```
typed question / photo
   ├─ photo: quality checks → handwriting score → line reader (CRNN OCR)
   ├─ Engine 1 (offline): 46M-parameter GPT trained from scratch, with a calculator tool
   │  or Engine 2 (online): Groq gpt-oss-120b
   └─ Exact checker (SymPy + exact fractions)  ← the source of truth
        • recognises the question type and computes the true answer
        • replaces a wrong model answer, and writes correct worked steps (EN/HI)
        • checks each student step and finds the first wrong one
   → one JSON result → web page / API → SQLite history
```

The design principle: **the model is not trusted on its own.** Whenever the checker recognises a question, the
student sees the checker's answer. If the model's working was wrong, the student also sees the checker's worked
steps.

---

## 3. Metrics

### 3.1 What the student actually sees (model + checker)

`scripts/test_class6.py --mode http` sends hand-written questions to the running app. The expected answers were
worked out by hand, not by the checker. (`results/class6_http.json`)

| Chapter (Class 6) | Offline teacher | Online teacher* |
|---|---|---|
| 1 Patterns in Mathematics | 7/7 | 7/7 |
| 2 Lines and Angles | 7/7 | 6/7 |
| 3 Number Play | 7/7 | 6/7 |
| 4 Data Handling and Presentation | 5/5 | 4/5 |
| 5 Prime Time | 8/8 | 7/8 |
| 6 Perimeter and Area | 7/7 | 6/7 |
| 7 Fractions | 7/7 | 6/7 |
| 8 Playing with Constructions | 5/5 | 5/5 |
| 9 Symmetry | 6/6 | 5/6 |
| 10 The Other Side of Zero | 7/7 | 7/7 |
| **All** | **66/66** | **59/66** |
| Student working marked (first wrong step) | 8/8 | 8/8 |
| Average time per question | 4.2 s | 5.5 s |

\* All 7 online misses were Groq free-tier **rate-limit errors (HTTP 429)**, not wrong answers.
Every answer the online teacher returned was correct.

Other checks:

| Check | Result |
|---|---|
| The checker on the same question types in new wording (46 questions, verifier level) | 46/46, after fixing 6 patterns (was 40/46). All 6 earlier misses were "not recognised", none wrong. |
| Wrong answers marked "checked", on 20,000 held-out training questions (9,547 recognised) | **0** |
| Answers shown with worked steps (66 test questions) | 66/66 |

**What "66/66" does not mean:** it does not mean every Class 6 question will be right. It means every question
in this test set was right. When a student's wording is not recognised by the checker, the student gets the
model's answer with the orange "not checked" warning. How often that happens with real student questions is
**not yet measured**. That is the most important next measurement.

### 3.2 The models on their own (no checker)

**Offline model.** (`results/eval_base_sft.txt`; held-out question templates the model never saw)

| Set | n | Correct |
|---|---|---|
| Class 6 | 320 | 54.7% |
| Class 7 | 480 | 68.8% |
| Class 8 | 360 | 53.9% |
| All | 1,160 | 60.3% |
| English / Hindi | 879 / 281 | 61.1% / 57.7% |
| Real NCERT questions (`data/ncert_eval.jsonl`) | 41 | **2.4% (1/41)** |
| The 66 hand-written Class 6 questions | 66 | about 36% (24/66) |

Class 6 by chapter:

| Chapter | Accuracy |
|---|---|
| The Other Side of Zero | 75.0% |
| Lines and Angles | 67.5% |
| Number Play | 62.5% |
| Prime Time | 62.5% |
| Data Handling | 57.5% |
| Perimeter and Area | 55.0% |
| Fractions | 50.0% |
| Patterns in Mathematics | 7.5% |

Constructions and Symmetry have no training data, so the model was not tested on them.

**Online model (Groq gpt-oss-120b).** It was right on its own on 54 of the 59 Class 6 questions it answered
(91.5%). (`results/class6_http_api.json`)

### 3.3 Marking student work

| Test | Result | Source |
|---|---|---|
| Right/wrong verdict, 400 held-out synthetic attempts | 100% | `results/eval_base_sft.txt` |
| First wrong step, 54 wrong attempts | 100% | same |
| Model alone, 300 wrong + 150 correct attempts | 100% | `results/eval_steps_base_sft.txt` |
| With the checker's step checker | 95.8% | same |
| Step checker on "decimal places" slips | **18.2%** (weak spot) | same |

### 3.4 Photos (beta)

`scripts/eval_pages.py` used 200 synthetic notebook pages, written with EMNIST test-set handwriting.
(`results/eval_pages.json`)

| Measure | Result |
|---|---|
| Right/wrong verdict correct | 70.5% |
| By question kind | integers 83%, fractions 73%, equations 70%, column addition 57% |
| First wrong step correct (wrong pages) | 93.7% |
| Written lines read exactly | 60.2% |
| Question read well enough to solve | 43.5% |
| Good photos wrongly rejected | 4% |
| Single handwritten line read exactly (OCR alone, `results/ocr_compare.json`) | 97.5% (character error 0.34%) |

Single lines are read well. Whole pages lose accuracy when they are split into lines and characters.
**Real phone photos have not been measured**, and they will likely do worse.

The handwriting score uses hand-set weights. It has not been fitted to a teacher's marks yet.

### 3.5 Quality and speed

| Item | Value |
|---|---|
| Automated tests | 809 pass (including 25 photo tests) |
| Offline model size | 46.29M parameters, trained from scratch (no pretrained weights) |
| Training data | about 2.6M verified samples generated by code: 68 question families, 17 mistake models, Hindi variants |
| Time per typed question | about 4 s (offline), about 5.5 s (online) |
| Time per photo | about 4.5 s (offline, one sample page) |

---

## 4. What was built: full record

### 4.1 Before this session (22 November 2026)

- **Curriculum map:** Class 6–8 chapters linked to topic tags (`ganitguru/curriculum/syllabus.py`).
- **Exact checker** (`ganitguru/verifier/`):
  - a safe expression evaluator (no `eval`);
  - answer comparison that accepts equivalent forms (3/6 = 0.5, 1 m = 100 cm, ₹/Rs, ratios);
  - 50+ solvers and a question parser.
- **Training data generator** (`ganitguru/data_gen/`): 68 question families × 3 phrasings, 17 realistic student
  mistakes with teacher critiques, Hindi variants, deduplication, and a split by template.
  It produced 2M+ samples in 150 s.
- **Model built from scratch** (`ganitguru/scratch_llm/`):
  - a tokenizer (every digit is its own token);
  - a GPT (RoPE, RMSNorm, SwiGLU);
  - a `<calc>` calculator tool;
  - a trainer and an evaluator.
- **Handwriting reader** (`ganitguru/scratch_ocr/`): a CRNN + BiLSTM + CTC model.
  - v1: 56 min of training.
  - v2: fine-tuned on step lines such as `=35+3`, which cut the character error from 2.3% to 0.34%.
- **Photo checks and handwriting score** (`ganitguru/vision/`): blur, light, tilt, page, crop, blank and
  "is it maths" checks, then 11 handwriting features → 5 sub-scores → feedback.
- **Two engines and a shared final step** (`engine1/`, `engine2/`, `finalize.py`).
- **Web app** (`ganitguru/server/`): a FastAPI server, a phone-friendly page and SQLite history.
- **Tiny model** smoke test: about 45 min on CPU.
- **Base model pretraining:** 3.0 h, 9,418 steps.

### 4.2 This session (23 November 2026)

**Training and evaluation**
- Resumed the base model's fine-tuning (SFT) from step 1,000 and finished at step 7,056 (about 1.9 h).
  Validation loss fell from 0.0544 to 0.0464.
- Ran all evaluations: text, NCERT, mistake detection, step checking, and photo pages (200).

**Making Class 6 work for students**
- Wrote the Class 6 test (`scripts/test_class6.py`): 66 questions covering all 10 chapters, plus 8 marking cases.
  The answers were worked out by hand.
- Found that the checker recognised only **18/66**. I added Class 6 question types in
  `ganitguru/verifier/class6.py`, and it now recognises **65/66**:
  - sequences and sums, angle facts, clock hands;
  - digits, place value, rounding, comparing numbers;
  - totals, tally, pictograph and bar-graph scales;
  - primes between two numbers, "ring together again" (LCM) problems;
  - perimeter, area, missing sides, fencing cost, tiles;
  - fraction of a number, mixed and improper fractions, lowest terms;
  - symmetry, radius and diameter;
  - integers in real-life settings (lifts, temperature, divers);
  - one-step word problems (had/gave/left, more, each…in all, shared equally).
- **Worked steps from the checker** (`ganitguru/verifier/explain.py`), in English and Hindi, for every question
  type it recognises. They replace the model's wrong working. Before this, 42 of 66 answers had no steps.
- **Hindi:** "…का मान ज्ञात कीजिए" (instruction after the sum), plus Hindi rectangle words
  (लंबाई, चौड़ाई, परिमाप, क्षेत्रफल).
- **Drawing and proof questions** now get an honest "cannot check" reply. Before, the app showed a nonsense answer
  ("0 cm").

**Bugs fixed** (each one showed students something wrong)
- Hindi LCM questions were solved as HCF ("54 और 60 का लघुत्तम समापवर्त्य" gave 6 instead of 540).
- "Split ₹585 in the ratio 7:6. What is A's part?" answered "7:6" instead of ₹315.
- A simple subtraction word problem got an LCM answer ("90 minutes"). It is now solved and checked.
- An unreadable photo showed a raw error. It now asks for a JPG or PNG.
- The online model's occasional invalid JSON made the request fail. It now retries without JSON mode.
- An online photo request without a vision model showed "groq: None". It now gives a clear message.
- Drawing questions showed the feedback "The answer is ." with an empty answer.

**App and setup**
- Photos switched on (`.env`: `ENABLE_VISION=true`). The Groq key was added by you.
- An orange "not checked" warning for unchecked answers, in English and Hindi.
- The server runs on `http://localhost:8000` and on the Wi-Fi address `http://192.168.202.156:8000`.
- README results and limitations filled in.
- 809 automated tests (up from 702), including tests for every fix above.
- Demo video recorded from the live app.

---

## 5. Known limitations

1. **Unrecognised wording is not checked.** The offline model alone solves only 1 of 41 real NCERT questions.
   Students get the orange warning in this case, but the answer may be wrong.
2. **Photos are beta.** The verdict is correct 70.5% of the time, on synthetic pages only.
3. **No login.** Anyone on the Wi-Fi can read a history by student ID.
4. **Runs on this PC only.** The server stops when this PC or session stops.
5. **Groq free tier rate limit.** About 1 in 10 online requests failed during a fast test run.
6. **Handwriting score weights are not calibrated** against a teacher.
7. **The step checker misses most decimal-place slips** (18.2%). This mostly affects Class 7.
8. **Constructions and Symmetry** have no training data. They are handled only by fixed answers in the checker.

---

## 6. Improvements for the next version

In order of impact:

| # | Improvement | Why | Effort |
|---|---|---|---|
| 1 | **Real-question test set:** 200+ Class 6 exercise questions (from `data/ncert_pdfs/` or teachers) | Measures how often real questions reach the checker. This decides MVP readiness. | 1 day to build, then iterate |
| 2 | **Widen the checker** with the patterns missed in #1 | Each new pattern turns unchecked answers into checked ones | 2–4 days |
| 3 | **Student login and private history** | Needed before real children use it | about 2 days |
| 4 | **Host online** (small GPU cloud server, or CPU with the online engine) | Works without this PC; shareable link | 1–2 days |
| 5 | **Real notebook photos:** collect 300+, measure, fine-tune the page splitter and reader | Photo verdict is only 70.5% on synthetic pages | 1–2 weeks |
| 6 | **Better offline model:** NCERT-style wording in training data, word problems, Patterns chapter (7.5%) | Fewer unchecked answers; less reliance on templates | 1 week + about 5 h training |
| 7 | **Online engine robustness:** wait for Groq's `retry-after` on 429, add a Gemini key as fallback | Removes the about 10% rate-limit failures | half a day |
| 8 | **Calibrate the handwriting score** with about 100 teacher-scored sheets (`scripts\calibrate.bat`) | Makes the 0–10 score match a teacher | 1 day + teacher time |
| 9 | **Fix decimal-place step checking** | 18% → about 100% on that mistake type | half a day |
| 10 | **Version control (git) and backups** | No history of changes today | 1 hour |
| 11 | **Teacher dashboard:** class-wide common mistakes per chapter | Useful product feature for schools | 1 week |

**Recommended MVP scope:** typed Class 6 questions, the offline and online engines, the checker, login, hosted
online, and photos labelled "beta". Do items 1–4 and 7 first, about 1–2 weeks.

---

## 7. How to run it

```bat
scripts\serve.bat            REM then open http://localhost:8000
scripts\test.bat             REM run all tests
.venv\Scripts\python scripts\test_class6.py --mode http                 REM Class 6 test, offline teacher
.venv\Scripts\python scripts\test_class6.py --mode http --engine api    REM Class 6 test, online teacher
```

On a phone on the same Wi-Fi: `http://192.168.202.156:8000`.
