# Ganitguru: research notes

Detailed results, scope and next steps. The overview is in the [README](../README.md).

## Detailed results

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
