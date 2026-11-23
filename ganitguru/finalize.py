"""Last step for BOTH engines: run the answer through the verifier (source of truth).

* If the verifier can parse the question, its answer replaces the model's when they disagree
  (meta.model_confident = False), and the student's answer is re-marked against it.
* If it cannot, an optional `checker(question) -> answer` (engine 2: a text-only LLM) gives a
  second opinion; agreement -> verified_by 'llm_checker', disagreement -> model_confident False.
* The student's working is checked deterministically (verifier.check_steps). The first step marked
  'wrong' is THE first wrong step; the model only explains it: `explain(k)` returns (feedback, hint)
  for that step. If an unreadable step comes before any provably wrong one, the model's judgement is
  used instead and evaluation.model_judged = True.
"""
from __future__ import annotations

import re
from typing import Callable, Optional

from .curriculum.syllabus import chapters_for_tag
from .schema import TeacherResult
from .verifier import compare, parse_question, solve
from .verifier.steps import check_steps
from .verifier.explain import worked_steps

Explain = Callable[[int], Optional[tuple[str, str]]]

QTYPE_TAG = {
    "hcf": "hcf", "lcm": "lcm", "is_prime": "primes", "prime_factorisation": "primes", "divisible": "divisibility",
    "fraction_op": "fractions", "simplify_fraction": "fractions", "compare_fractions": "fractions",
    "to_decimal": "decimals", "arith": "arithmetic_expressions", "power": "squares", "sqrt": "roots", "cbrt": "roots",
    "percent_of": "percentages", "simple_interest": "simple_interest", "solve_linear": "linear_equations",
    "expand": "distributive", "evaluate_expr": "algebraic_expressions", "mean": "data_handling",
    "median": "data_handling", "mode": "data_handling", "range": "data_handling", "hypotenuse": "pythagoras",
    "leg": "pythagoras", "is_right_triangle": "pythagoras", "complement": "angles", "supplement": "angles",
    "triangle_third_angle": "triangles", "perimeter_rect": "perimeter", "area_rect": "area",
    "perimeter_square": "perimeter", "area_square": "area", "area_triangle": "area", "area_parallelogram": "area",
    "simplify_ratio": "ratio_proportion", "next_term": "sequences", "indian_commas": "large_numbers",
}


# Drawing / construction / proof questions have no single checkable answer, and the model is not trained on
# them: say so plainly instead of showing an unchecked guess.
_NO_ANSWER_Q = re.compile(r"\b(draw|construct|explain (?:how|why)|show how|prove|sketch|bisect)\w*\b|"
                          r"रचना|खींचिए|खींचो|बनाइए|सिद्ध कीजिए", re.IGNORECASE)
NO_ANSWER_STEPS = {
    "en": "This is a drawing or explaining question. I can only check questions with a number or exact answer, "
          "so I won't guess here. Follow the steps in your Ganita Prakash book and show your drawing to your teacher.",
    "hi": "यह रचना या समझाने वाला सवाल है। मैं केवल संख्या या सटीक उत्तर वाले सवाल जाँच सकता हूँ, इसलिए यहाँ अनुमान "
          "नहीं लगाऊँगा। गणित प्रकाश पुस्तक के चरणों का पालन करो और अपनी रचना शिक्षक को दिखाओ।",
}

HIDDEN_STEPS = {
    "en": "My working for this one had a slip, so I am showing only the checked answer. Try the steps "
          "yourself and compare with the answer below.",
    "hi": "इस सवाल में मेरी विधि में गलती थी, इसलिए केवल जाँचा हुआ उत्तर दिखा रहा हूँ। चरण खुद हल करके नीचे दिए उत्तर से मिलाओ।",
}


def finalize(res: TeacherResult, checker: Optional[Callable[[str], Optional[str]]] = None,
             explain: Optional[Explain] = None) -> TeacherResult:
    q = res.extracted.question.strip()
    p = parse_question(q) if q else None
    truth = None
    if p is not None:
        try:
            truth = solve(p.qtype, p.params)
        except Exception:  # noqa: BLE001 - unsolvable parse: treat as unparsed
            truth = None
    model_ans = res.solution.final_answer
    res.meta.model_answer = model_ans
    if truth is not None:
        res.meta.answer_verified_by = "sympy"
        res.meta.verifier_answer = truth.text
        tag = QTYPE_TAG.get(p.qtype)
        if tag and not res.solution.chapter:
            chs = chapters_for_tag(tag)
            if chs:
                res.solution.chapter, res.solution.class_ = chs[0].title, chs[0].cls
        if not model_ans or not compare(model_ans, truth.text, truth.kind).equal:
            res.meta.model_confident = False
            res.solution.final_answer = truth.text
            res.meta.notes.append(f"model answer {model_ans!r} replaced by verified answer {truth.text!r}")
            if res.solution.steps:  # the working led to a wrong answer: don't show it as a model solution
                res.meta.notes.append("hidden steps: " + " | ".join(res.solution.steps)[:400])
            worked = worked_steps(p.qtype, p.params, truth.text, res.meta.lang)
            if worked:  # exact steps written by the verifier (verifier/explain.py)
                res.solution.steps = worked
                res.meta.notes.append("steps written by the verifier")
            elif res.solution.steps:
                res.solution.steps = [HIDDEN_STEPS.get(res.meta.lang, HIDDEN_STEPS["en"])]
        mark_student(res, truth.text, truth.kind, explain)
        return res
    if checker is not None and q:
        try:
            chk = checker(q)
        except Exception as e:  # noqa: BLE001 - checker is best effort
            chk = None
            res.meta.notes.append(f"checker failed: {type(e).__name__}")
        if chk:
            if model_ans and compare(model_ans, chk, "auto").equal:
                res.meta.answer_verified_by = "llm_checker"
            else:
                res.meta.model_confident = False
                res.meta.notes.append(f"second model disagrees: {chk!r} vs {model_ans!r}; answer not verified")
    else:
        res.meta.notes.append("question type not recognised by the verifier; answer not independently verified")
    if q and _NO_ANSWER_Q.search(q) and res.meta.answer_verified_by == "none":
        res.meta.notes.append("drawing/explaining question: model guess withheld: " + repr(model_ans)[:120])
        res.solution.steps = [NO_ANSWER_STEPS.get(res.meta.lang, NO_ANSWER_STEPS["en"])]
        res.solution.final_answer = ""
        res.meta.model_confident = False
        res.evaluation.teacher_feedback = ""  # the model's feedback quotes its (withheld) answer
        res.evaluation.hint_for_next_time = ""
        return res
    mark_student(res, None, None, explain)
    return res


def mark_student(res: TeacherResult, truth: Optional[str], kind: Optional[str], explain: Optional[Explain]) -> None:
    """Verdict from the verifier, first wrong step from check_steps, words from the model (or a template)."""
    ev = res.evaluation
    steps = res.extracted.student_steps
    sa = res.extracted.student_answer.strip()
    if not steps and not sa:
        return
    model_verdict, model_fws = ev.student_correct, ev.first_wrong_step
    model_feedback = ev.teacher_feedback
    n = len(steps)

    right = compare(sa, truth, kind).equal if (truth is not None and sa) else None
    sc = check_steps(res.extracted.question, steps) if steps else None
    fw = sc.first_wrong if sc else None
    fu = sc.first_unparseable if sc else None
    if sc:
        ev.step_status = sc.statuses
    reason = ""
    if fw is not None and (fu is None or fw < fu):
        fws, judged = fw, False  # proven: every earlier step was checked and found correct
        reason = sc.steps[fw - 1].reason
    elif fu is not None:  # an unreadable step comes before any proven mistake: the model decides
        judged = True
        fws = None if (right is True and fw is None) else (model_fws or fw or fu)
    else:
        fws, judged = None, False
        if right is False:
            res.meta.notes.append("every step checks out, but the final answer written differs from the working")
    if steps:
        ev.model_judged = judged
    if right is None:  # no verified answer: a proven wrong step still decides the verdict
        right = False if (fws is not None and not judged) else model_verdict
    ev.student_correct = right
    ev.first_wrong_step = fws

    if model_verdict is not None and model_verdict != right:
        res.meta.notes.append(f"student marked {'correct' if right else 'wrong'} by the verifier "
                              f"(model said {'correct' if model_verdict else 'wrong'})")
        res.meta.model_confident = False
    if fws != model_fws and not judged and model_verdict is not None:
        res.meta.notes.append(f"first wrong step {fws} from the step checker (model said {model_fws})")
        res.meta.model_confident = False

    total = _total(ev.marks) or max(2, min(5, n or 2))
    if right and fws is None:
        ev.marks = f"{total}/{total}"
    elif right is False or fws is not None:
        k = fws or n or 1
        ev.marks = f"{round(total * (k - 1) / max(1, n))}/{total}" if n else f"0/{total}"

    lang = res.meta.lang if res.meta.lang in REMARK else "en"
    t = REMARK[lang]
    answer = truth or res.solution.final_answer or ""
    # words: keep the model's only if it was talking about the same verdict and the same step,
    # and only after checking it does not contradict the verified facts
    if model_verdict == right and (fws == model_fws or judged) and model_feedback:
        safe = safe_explanation(model_feedback, fws, answer if truth else None, lang)
        if safe:
            ev.teacher_feedback = safe
            return
    if right and fws is None:
        ev.teacher_feedback, ev.hint_for_next_time = t["right"].format(ans=sa), t["right_hint"]
        return
    if fws is not None and explain is not None:
        try:
            got = explain(fws)
        except Exception as e:  # noqa: BLE001 - explanation is best effort; fall back to the template
            got = None
            res.meta.notes.append(f"explain failed: {type(e).__name__}")
        safe = safe_explanation(got[0], fws, answer if truth else None, lang) if got and got[0] else None
        if safe:
            ev.teacher_feedback, ev.hint_for_next_time = safe, (got[1] or t["wrong_hint"])
            return
        if got and got[0]:
            res.meta.notes.append("model explanation rejected: it contradicted the verified step or answer")
    if fws is not None:
        step_txt = steps[fws - 1] if 0 < fws <= n else ""
        why = REASONS[lang].get(reason, "")
        ev.teacher_feedback = t["wrong_step"].format(k=fws, step=step_txt, why=why, truth=answer)
    else:
        ev.teacher_feedback = t["wrong"].format(ans=sa, truth=answer, k=n or 1)
    ev.hint_for_next_time = t["wrong_hint"]


_STEP_REF = re.compile(r"(?:step|चरण)\s*(\d+)", re.IGNORECASE)
_ANSWER_SENT = re.compile(r"[^.!?।]*(?:correct answer|right answer|answer is|सही उत्तर)[^.!?।]*[.!?।]?", re.IGNORECASE)


def safe_explanation(text: str, k: Optional[int], truth: Optional[str], lang: str) -> Optional[str]:
    """Model-written feedback is only used if it cannot mislead: it may not point at a different step,
    and any 'the correct answer is ...' sentence is replaced by the verified answer."""
    refs = {int(x) for x in _STEP_REF.findall(text)}
    if k is not None and refs and refs != {k}:
        return None
    if k is None and refs:
        return None
    body = text
    if truth is not None:
        body = _ANSWER_SENT.sub("", text).strip()
        if not body:
            return None
        end = "" if body.endswith((".", "!", "?", "।")) else "."
        body += end + " " + (f"सही उत्तर {truth} है।" if lang == "hi" else f"The correct answer is {truth}.")
    return body.strip()


REMARK = {
    "en": {"right": "Well done! Your answer {ans} is correct.",
           "right_hint": "Keep writing every step clearly like this.",
           "wrong": "Good effort! But your answer {ans} is not correct; the correct answer is {truth}. "
                    "Look carefully at step {k} and check that working again.",
           "wrong_step": "Good effort! Your working goes wrong in step {k} ({step}){why}. The correct answer is {truth}.",
           "wrong_hint": "After finishing, put your answer back into the question to check it."},
    "hi": {"right": "शाबाश! तुम्हारा उत्तर {ans} सही है।",
           "right_hint": "हर चरण इसी तरह साफ़-साफ़ लिखते रहो।",
           "wrong": "अच्छी कोशिश! लेकिन तुम्हारा उत्तर {ans} सही नहीं है; सही उत्तर {truth} है। "
                    "चरण {k} को ध्यान से फिर से जाँचो।",
           "wrong_step": "अच्छी कोशिश! चरण {k} ({step}) में गलती है{why}। सही उत्तर {truth} है।",
           "wrong_hint": "हल करने के बाद अपना उत्तर सवाल में रखकर जाँच करो।"},
}
REASONS = {
    "en": {"the two sides are not equal": ": the two sides of '=' are not equal",
           "this is not equal to the line above": ": it is not equal to the line above",
           "this is not equal to the previous step": ": it is not equal to the previous step",
           "the two sides of the working do not match": ": the two sides do not match"},
    "hi": {"the two sides are not equal": ": '=' के दोनों पक्ष बराबर नहीं हैं",
           "this is not equal to the line above": ": यह ऊपर वाली पंक्ति के बराबर नहीं है",
           "this is not equal to the previous step": ": यह पिछले चरण के बराबर नहीं है",
           "the two sides of the working do not match": ": दोनों पक्ष मेल नहीं खाते"},
}


def _total(marks: str) -> int | None:
    m = re.fullmatch(r"\s*\d+\s*/\s*(\d+)\s*", marks or "")
    return int(m.group(1)) if m else None
