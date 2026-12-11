"""LLM second opinion for answers the rule-based marker sends to review.

The suggestion is stored next to the automatic marks and shown to the teacher. It is never applied by
itself: the teacher accepts it, edits it, or ignores it. Marks are clamped to [0, max_marks] and rounded
to the nearest half mark.
"""
from __future__ import annotations

import json

from ..engine2.teacher import extract_json
from .models import QuestionAward, SchemeQuestion, StudentAnswer

JUDGE_PROMPT = """You are a CBSE maths examiner checking another examiner's marking. Use the marking scheme.
Rules: M marks are for the right method and may be given after an earlier mistake (follow-through);
A marks need the correct value; B marks are for a correct formula or fact; a correct alternative method
gets full marks. Marks can be given in halves.

Question {qno} ({max_marks} marks): {question}
Marking scheme (value points): {scheme}
Final answer in the scheme: {answer} (worth {answer_marks} marks)

Student's working, one line per step:
{work}
Student's final answer: {student_answer}

Automatic marks: {auto} / {max_marks}. Why it was sent for review: {reasons}

Reply with JSON only:
{{"marks": <number>, "first_wrong_step": <line number or null>, "reason": "<one or two sentences for the teacher>"}}"""


class LLMJudge:
    def __init__(self, pool=None):
        if pool is None:
            from ..engine2.providers import ProviderPool
            pool = ProviderPool()
        self.pool = pool

    def __call__(self, q: SchemeQuestion, a: StudentAnswer, award: QuestionAward) -> dict:
        scheme = json.dumps([{"look_for": s.expect or s.formula or s.desc, "marks": s.marks, "kind": s.kind}
                             for s in q.steps], ensure_ascii=False)
        prompt = JUDGE_PROMPT.format(
            qno=q.qno, max_marks=q.max_marks, question=q.question, scheme=scheme, answer=q.answer or "(none)",
            answer_marks=q.answer_marks, work="\n".join(f"{i}. {s}" for i, s in enumerate(a.steps, 1)) or "(none)",
            student_answer=a.answer or "(not written separately)", auto=award.awarded,
            reasons="; ".join(award.review_reasons) or "low confidence")
        text, prov, model = self.pool.chat([{"role": "user", "content": prompt}], vision=False, json_mode=True,
                                           temperature=0, max_tokens=400)
        d = extract_json(text)
        marks = max(0.0, min(q.max_marks, round(float(d.get("marks", 0)) * 2) / 2))
        fws = d.get("first_wrong_step")
        return {"marks": marks, "first_wrong_step": int(fws) if isinstance(fws, (int, float)) else None,
                "reason": str(d.get("reason", ""))[:400], "model": f"{prov.name}/{model}"}
