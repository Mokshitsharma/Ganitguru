"""Tutor agent: from a student's marked copies, find weak topics and build a verified practice plan.

Tools (plain Python, each traced):
  topic_stats()                   marks per topic across all of the student's copies, with the trend
  mistakes(topic)                 the student's actual wrong steps on that topic, with the checker's reason
  make_practice(topic, n, level)  n new questions from the verified generators for that topic (answers and
                                  worked steps included; every answer is checked by construction)
  finish(plan)                    the final plan: focus topics, why, practice set ids, a note to the student

With an LLM (engine 2's provider pool) the agent runs a tool-calling loop: the model chooses tools by
replying with JSON {"tool": ..., "args": {...}}; at most MAX_STEPS calls. Guardrails: practice questions
can only come from make_practice (the model never writes questions or answers itself), unknown topics are
rejected, and if the loop fails or runs out of steps the deterministic planner is used instead.
Without an LLM the deterministic planner runs directly. Both produce the same TutorPlan.
"""
from __future__ import annotations

import json
import random
import re
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional

from pydantic import BaseModel, Field

from ..exam.models import CopyResult, MarkingScheme
from ..obs.trace import span

MAX_STEPS = 8
WEAK_BELOW = 0.7  # a topic under 70% of its marks is weak


class PracticeItem(BaseModel):
    question: str
    answer: str
    steps: list[str] = Field(default_factory=list)
    topic: str
    chapter: str
    template_id: str


class PracticeSet(BaseModel):
    set_id: str
    student_id: str
    topic: str
    level: str
    items: list[PracticeItem]


class TutorPlan(BaseModel):
    student_id: str
    focus: list[dict]                 # [{"topic", "score_pct", "why"}]
    practice_set_ids: list[str]
    note: str
    strengths: list[str] = Field(default_factory=list)
    planner: str = "rules"            # rules | llm
    tool_calls: list[dict] = Field(default_factory=list)


# ------------------------------------------------------------------ topic -> generator templates
_SYN = {"simple equations": "linear_equations", "equations": "linear_equations", "unitary method": "unitary_method",
        "prime time": "primes hcf lcm", "the other side of zero": "integers", "number play": "number_play place_value",
        "patterns in mathematics": "sequences", "perimeter and area": "perimeter area",
        "data handling and presentation": "data_handling", "lines and angles": "angles",
        "finding common ground": "hcf lcm", "a square and a cube": "squares cubes roots", "power play": "exponents",
        "proportional reasoning": "ratio_proportion unitary_method", "working with fractions": "fractions",
        "fractions in disguise": "percentages", "we distribute yet things multiply": "distributive"}


def _words(s: str) -> set[str]:
    return {w.rstrip("s") for w in re.findall(r"[a-z]+", s.lower().replace("_", " ")) if len(w) > 2}


def templates_for(topic: str, cls: int | None = None) -> list:
    import ganitguru.data_gen.topics  # noqa: F401
    from ganitguru.curriculum.syllabus import BY_KEY
    from ganitguru.data_gen.base import TEMPLATES
    t_low = topic.lower().strip()
    want = _words(t_low + " " + " ".join(v for k, v in _SYN.items() if k in t_low))
    scored = []
    for t in TEMPLATES.values():
        ch = BY_KEY[t.chapter]
        s = len(want & _words(t.tag)) * 2 + len(want & _words(ch.title))
        if t.tag.replace("_", " ") == t_low or ch.title.lower() == t_low:
            s += 5
        if cls and ch.cls == cls:
            s += 0.5
        if s >= 2:
            scored.append((s, t))
    if not scored:
        return []
    best = max(s for s, _ in scored)
    return [t for s, t in scored if s >= best - 1]


# ------------------------------------------------------------------ the tools
@dataclass
class Toolbox:
    student_id: str
    history: list[tuple[MarkingScheme, CopyResult, object]]  # (scheme, result, StudentCopy or None)
    seed: int = 0
    sets: dict[str, PracticeSet] = field(default_factory=dict)

    def topic_stats(self) -> list[dict]:
        agg: dict[str, dict] = defaultdict(lambda: {"got": 0.0, "max": 0.0, "answers": 0, "by_exam": []})
        for scheme, res, _ in self.history:
            per: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
            for a in res.awards:
                q = scheme.get(a.qno)
                topic = (q.topic or q.chapter or "general") if q else "general"
                per[topic][0] += a.final
                per[topic][1] += a.max_marks
            for topic, (g, m) in per.items():
                d = agg[topic]
                d["got"] += g
                d["max"] += m
                d["answers"] += 1
                d["by_exam"].append({"exam_id": scheme.exam_id, "pct": round(100 * g / m, 1) if m else None})
        out = []
        for topic, d in agg.items():
            ex = [e["pct"] for e in d["by_exam"] if e["pct"] is not None]
            out.append({"topic": topic, "score_pct": round(100 * d["got"] / d["max"], 1) if d["max"] else 0,
                        "marks": f"{d['got']:g}/{d['max']:g}", "exams": len(d["by_exam"]),
                        "trend": round(ex[-1] - ex[0], 1) if len(ex) > 1 else None,
                        "practice_available": bool(templates_for(topic))})
        return sorted(out, key=lambda x: x["score_pct"])

    def mistakes(self, topic: str) -> list[dict]:
        out = []
        for scheme, res, copy in self.history:
            for a in res.awards:
                q = scheme.get(a.qno)
                if not q or (q.topic or q.chapter or "general") != topic or a.final >= a.max_marks:
                    continue
                sa = copy.get(a.qno) if copy is not None else None
                k = a.first_wrong_step
                out.append({"exam_id": scheme.exam_id, "qno": a.qno, "question": q.question,
                            "marks": f"{a.final:g}/{a.max_marks:g}", "attempted": a.attempted,
                            "wrong_line": sa.steps[k - 1] if sa and k and k <= len(sa.steps) else None,
                            "feedback": a.feedback})
        return out[:10]

    def make_practice(self, topic: str, n: int = 5, level: str = "same") -> dict:
        n = max(1, min(int(n), 10))
        cls = next((s.class_ for s, _, _ in self.history), None)
        if level == "easier" and cls:
            cls -= 1
        elif level == "harder" and cls:
            cls += 1
        temps = templates_for(topic, cls)
        if not temps:
            return {"error": f"no practice generator for topic {topic!r}"}
        rng = random.Random(f"{self.student_id}:{topic}:{self.seed}:{len(self.sets)}")
        from ganitguru.curriculum.syllabus import BY_KEY
        from ganitguru.verifier import strip_calc
        items, seen, tries = [], set(), 0
        while len(items) < n and tries < n * 10:
            tries += 1
            t = rng.choice(temps)
            try:
                s = t.generate(rng, "en")
            except Exception:  # noqa: BLE001
                continue
            if s["question"] in seen:
                continue
            seen.add(s["question"])
            items.append(PracticeItem(question=s["question"], answer=s["final_answer"],
                                      steps=[strip_calc(x) for x in s["steps"]], topic=topic,
                                      chapter=BY_KEY[t.chapter].title, template_id=t.id))
        ps = PracticeSet(set_id=uuid.uuid4().hex[:10], student_id=self.student_id, topic=topic, level=level, items=items)
        self.sets[ps.set_id] = ps
        return {"set_id": ps.set_id, "topic": topic, "count": len(items),
                "sample_question": items[0].question if items else None}


# ------------------------------------------------------------------ planners
def rules_plan(tb: Toolbox, max_topics: int = 3) -> TutorPlan:
    stats = tb.topic_stats()
    weak = [s for s in stats if s["score_pct"] < 100 * WEAK_BELOW and s["practice_available"]][:max_topics]
    if not weak:  # nothing below the bar: stretch the lowest topic with harder questions
        weak = [s for s in stats if s["practice_available"]][:1]
        level = "harder"
    else:
        level = "same"
    focus, ids = [], []
    for s in weak:
        ms = tb.mistakes(s["topic"])
        why = f"{s['score_pct']}% of marks ({s['marks']})"
        if ms and ms[0].get("wrong_line"):
            why += f"; e.g. Q{ms[0]['qno']}: '{ms[0]['wrong_line']}'"
        if s["trend"] is not None:
            why += f"; trend {s['trend']:+} points"
        focus.append({"topic": s["topic"], "score_pct": s["score_pct"], "why": why})
        r = tb.make_practice(s["topic"], 5, level)
        if "set_id" in r:
            ids.append(r["set_id"])
    strong = [s["topic"] for s in stats if s["score_pct"] >= 90]
    note = ("Well done on " + ", ".join(strong[:3]) + ". " if strong else "") + \
           ("Let's practise " + ", ".join(f["topic"] for f in focus) + ": 5 questions each, then check your answers."
            if focus else "Keep going: no weak topic found.")
    return TutorPlan(student_id=tb.student_id, focus=focus, practice_set_ids=ids, note=note, strengths=strong)


AGENT_PROMPT = """You are a maths tutor agent for a CBSE Class 6-8 student. Plan the student's next practice.
You can call tools. Reply with ONE JSON object per turn, nothing else:
  {{"tool": "topic_stats", "args": {{}}}}
  {{"tool": "mistakes", "args": {{"topic": "<topic from topic_stats>"}}}}
  {{"tool": "make_practice", "args": {{"topic": "<topic>", "n": 5, "level": "easier|same|harder"}}}}
  {{"tool": "finish", "args": {{"focus": [{{"topic": "...", "why": "..."}}], "note": "<2-3 warm sentences to the student>"}}}}
Rules: start with topic_stats. Focus on at most 3 topics, weakest first, only topics with practice_available true.
Use 'easier' for a topic under 40%. Never write questions or answers yourself: only make_practice creates them.
Call finish when practice exists for every focus topic. Student id: {student_id}."""


def llm_plan(tb: Toolbox, pool) -> TutorPlan:
    from ..engine2.teacher import extract_json
    msgs = [{"role": "system", "content": AGENT_PROMPT.format(student_id=tb.student_id)},
            {"role": "user", "content": "Plan the next practice for this student."}]
    calls: list[dict] = []
    known = None
    for _ in range(MAX_STEPS):
        text, prov, model = pool.chat(msgs, vision=False, json_mode=True, temperature=0, max_tokens=700)
        d = extract_json(text)
        tool, args = d.get("tool"), d.get("args") or {}
        with span("tutor.tool", tool=tool) as sp:
            if tool == "topic_stats":
                res = tb.topic_stats()
                known = {s["topic"] for s in res}
            elif tool == "mistakes":
                res = tb.mistakes(str(args.get("topic", ""))) if known and args.get("topic") in known \
                    else {"error": "unknown topic: call topic_stats and use a topic from it"}
            elif tool == "make_practice":
                topic = str(args.get("topic", ""))
                res = tb.make_practice(topic, args.get("n", 5), str(args.get("level", "same"))) \
                    if known and topic in known else {"error": "unknown topic: call topic_stats and use a topic from it"}
            elif tool == "finish":
                focus = [f for f in args.get("focus", []) if isinstance(f, dict) and f.get("topic") in (known or set())][:3]
                covered = {s.topic for s in tb.sets.values()}
                missing = [f["topic"] for f in focus if f["topic"] not in covered]
                if not focus or missing:
                    res = {"error": f"make practice first for: {missing or 'at least one weak topic'}"}
                else:
                    stats = {s["topic"]: s for s in tb.topic_stats()}
                    for f in focus:
                        f["score_pct"] = stats[f["topic"]]["score_pct"]
                    sp["result"] = "finished"
                    calls.append({"tool": tool, "args": args})
                    return TutorPlan(student_id=tb.student_id, focus=focus,
                                     practice_set_ids=[k for k, s in tb.sets.items() if s.topic in {f['topic'] for f in focus}],
                                     note=str(args.get("note", ""))[:600],
                                     strengths=[t for t, s in stats.items() if s["score_pct"] >= 90],
                                     planner="llm", tool_calls=calls)
            else:
                res = {"error": f"unknown tool {tool!r}"}
            sp["error"] = res.get("error") if isinstance(res, dict) else None
        calls.append({"tool": tool, "args": args})
        msgs += [{"role": "assistant", "content": text},
                 {"role": "user", "content": "Tool result: " + json.dumps(res, ensure_ascii=False)[:3000]}]
    raise RuntimeError(f"agent did not finish in {MAX_STEPS} steps")


class TutorAgent:
    def __init__(self, store, pool=None, use_llm: bool = True):
        self.store, self.pool, self.use_llm = store, pool, use_llm

    def toolbox(self, student_id: str, seed: int = 0) -> Toolbox:
        hist = []
        for res in self.store.history(student_id):
            scheme = self.store.get_exam(res.exam_id)
            c = self.store.get_copy(res.exam_id, res.copy_id)
            if scheme:
                hist.append((scheme, res, c["copy"] if c else None))
        return Toolbox(student_id, hist, seed)

    def plan(self, student_id: str, seed: int = 0) -> tuple[TutorPlan, dict[str, PracticeSet]]:
        tb = self.toolbox(student_id, seed)
        if not tb.history:
            raise LookupError(f"no marked copies for student {student_id!r}")
        with span("tutor.plan", student_id=student_id, copies=len(tb.history)) as sp:
            plan: Optional[TutorPlan] = None
            if self.use_llm and self.pool is not None:
                try:
                    plan = llm_plan(tb, self.pool)
                except Exception as e:  # noqa: BLE001 - fall back to the rules planner, and say so
                    sp["llm_error"] = f"{type(e).__name__}: {str(e)[:200]}"
                    tb.sets.clear()
            if plan is None:
                plan = rules_plan(tb)
                if self.use_llm and self.pool is not None:
                    plan.planner = "rules (LLM fallback)"
            sp.update(planner=plan.planner, focus=[f["topic"] for f in plan.focus])
        return plan, {k: v for k, v in tb.sets.items() if k in plan.practice_set_ids}


def check_practice(ps: PracticeSet, answers: dict[str, str]) -> dict:
    """Mark a student's practice answers (keys are 1-based item numbers) with the verifier."""
    from ..eval.sets import score
    rows = []
    for i, it in enumerate(ps.items, 1):
        got = str(answers.get(str(i), "")).strip()
        ok = bool(got) and score(got, it.answer, "auto")
        rows.append({"item": i, "question": it.question, "your_answer": got, "correct": ok,
                     "answer": None if ok else it.answer, "steps": None if ok else it.steps})
    right = sum(r["correct"] for r in rows)
    return {"set_id": ps.set_id, "topic": ps.topic, "score": f"{right}/{len(rows)}", "items": rows,
            "next": "harder" if right == len(rows) else ("same" if right >= len(rows) / 2 else "easier")}
