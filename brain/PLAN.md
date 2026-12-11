# GanitGuru Exam: plan

Turn GanitGuru (one student, one question) into an exam-copy evaluator: a teacher uploads a class's scanned
maths answer copies and the marking scheme, the system awards step marks per question, flags what it is
unsure of for teacher review, and exports a marks sheet. Then upgrade the model with fine-tuning, real
evaluation and RL.

Decisions (2026-12-11): maths only; main user is a teacher grading a class; new folder
(`E:\Projects\04-ML-and-XAI\ganitguru-exam`, branch `exam-evaluator`, no remote yet); ML order is LoRA
fine-tune + real eval first, GRPO second.

## Facts to keep in mind

- Started from GanitGuru commit 1278c1e. Checkpoints (2.8 GB) are not in git and not on this PC; engine 1
  needs retraining before it can run.
- This PC has no NVIDIA GPU (Intel HD 620). All training runs on free Colab/Kaggle GPUs. Free hosting only.
- Baseline numbers to beat: synthetic held-out 60.3%, real NCERT 1/41 (2.4%), engine 2 lost 7/66 to Groq 429
  because the fallback chain did not take over.

## Phase 0: groundwork

- Fix the engine 2 fallback: a 429 from Groq must move on to Gemini, then OpenRouter. Add a test.
- Make the test suite pass on CPU without checkpoints (skip markers for model tests).

## Phase 1: exam-copy product (teacher mode)

- Data model: `Exam` (paper, questions, max marks), `MarkingScheme` (per question: final answer, required
  steps with marks, accepted alternative methods), `Copy` (student, pages), `Award` (question, marks,
  evidence, confidence, status).
- Marking scheme input: typed form or JSON/CSV upload; the verifier fills in answers and checks the scheme.
- Copy ingest: multi-page PDF or photos; page quality check (existing `vision/quality.py`); page order.
- Answer localisation: split each page into question blocks by question numbers ("Q3", "3.", "(b)").
- Step marking: match the student's steps to the scheme's steps; full marks for a correct alternative method
  the verifier accepts; follow-through marks (an error carried forward is penalised once, CBSE style).
- Confidence and review queue: low OCR confidence, verifier cannot parse, or model and verifier disagree goes
  to the teacher; the teacher's correction is saved as a labelled example.
- Output: per-student marked copy (marks per question, first wrong step, short feedback) and a class marks
  sheet (CSV/XLSX) with question-wise analysis (which question the class lost most marks on).
- Teacher UI: create exam, upload copies in a batch, review queue, export.

## Phase 2: real evaluation set

- Grow real NCERT questions from 41 to 200+ (Classes 6-8) with hand-checked answers.
- Build an exam-copy test set: 20+ real or realistic handwritten copies marked by a human with step marks.
- Metrics: question-level mark agreement with the human (exact, within 1 mark), total-mark MAE per copy,
  first-wrong-step accuracy, share sent to review, and time per copy.

## Phase 3: LoRA fine-tune and comparison

- LoRA/QLoRA on Qwen2.5-Math-1.5B (Colab/Kaggle T4) with the existing verified corpus plus real-style data.
- Compare scratch GPT vs fine-tuned vs API model on the Phase 2 sets: accuracy, latency, cost per copy.
- Export the winner to GGUF and serve with llama.cpp on CPU; measure tokens/s and p95 latency.

## Phase 4: RL with verifier reward (GRPO)

- Reward = verifier says the final answer is correct, plus a small format reward for clean steps.
- Run on the fine-tuned model; report before/after on the real sets and per weak chapter (Patterns,
  Quadrilaterals, Finding Common Ground).

## Phase 5: agents and reliability

- Tutor agent: from a student's marked copies, find weak topics, generate verified practice questions, and
  track progress over tests.
- Tracing (Langfuse), evals in CI (fail the build if mark agreement drops), cost per copy.

## Phase 6: ship

- Hugging Face Space demo (free), README with the results tables, short demo video.
