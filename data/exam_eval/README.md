# Human-marked exam-copy sets

This folder holds real answer copies marked by a teacher. It gives the accuracy number to report;
the synthetic sets (`python -m ganitguru.eval.exam_set --build-synthetic DIR`) are only a regression gate.

One folder per exam:

```
data/exam_eval/<exam_id>/
    scheme.json            the marking scheme (same format as data/exam_demo/scheme.json)
    copies/<student>.txt   the copy as text: typed by hand from the scan, or the transcriber's output
    scans/<student>.pdf    optional: the original scan (git-ignored if large)
    labels.csv             student_id,qno,marks,first_wrong_step   (the teacher's marks; blank first_wrong_step if none)
```

Run: `python -m ganitguru.eval.exam_set --set data/exam_eval --out results/exam_eval_human`

Target for the first report: 20+ copies, 100+ answers, marked by a teacher without seeing GanitGuru's marks.
Teacher corrections from the app (`GET /api/exams/{id}/labelled.jsonl`) can be turned into more rows.
