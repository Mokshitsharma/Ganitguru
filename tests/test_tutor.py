"""Tutor agent: topic stats, verified practice, rules planner, LLM tool loop with guardrails, API, tracing."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from ganitguru.exam.grade import copy_from_text, grade_copy
from ganitguru.exam.scheme import check_scheme, load_scheme
from ganitguru.exam.store import ExamStore
from ganitguru.tutor.agent import TutorAgent, check_practice, rules_plan

DEMO = Path(__file__).resolve().parents[1] / "data" / "exam_demo"


@pytest.fixture
def store(tmp_path):
    st = ExamStore(tmp_path / "exams.db")
    s = load_scheme(DEMO / "scheme.json")
    check_scheme(s)
    st.save_exam(s)
    for f in sorted((DEMO / "copies").glob("*.txt")):
        c = copy_from_text(f.read_text(encoding="utf-8"), f.stem, f.stem, s)
        st.save_copy(s.exam_id, c)
        st.save_result(grade_copy(s, c))
    return st


def test_topic_stats_and_mistakes(store):
    tb = TutorAgent(store, use_llm=False).toolbox("S02")
    stats = {s["topic"]: s for s in tb.topic_stats()}
    assert stats["Fractions"]["score_pct"] == 0 and stats["Fractions"]["practice_available"]
    ms = tb.mistakes("Fractions")
    assert ms and ms[0]["wrong_line"] == "3/4 + 5/6 = 8/10"


def test_practice_is_verified_and_checkable(store):
    tb = TutorAgent(store, use_llm=False).toolbox("S02")
    r = tb.make_practice("Fractions", 4)
    ps = tb.sets[r["set_id"]]
    assert len(ps.items) == 4 and all(it.answer and it.steps for it in ps.items)
    res = check_practice(ps, {"1": ps.items[0].answer, "2": "nonsense"})
    assert res["score"] == "1/4" and res["items"][1]["answer"] == ps.items[1].answer and res["next"] == "easier"
    assert tb.make_practice("cooking")["error"]


def test_rules_plan(store):
    tb = TutorAgent(store, use_llm=False).toolbox("S02")
    plan = rules_plan(tb)
    assert plan.planner == "rules" and 1 <= len(plan.focus) <= 3
    assert plan.focus[0]["score_pct"] <= plan.focus[-1]["score_pct"]
    assert len(plan.practice_set_ids) == len(plan.focus) and "8/10" in json.dumps(plan.focus)
    strong = rules_plan(TutorAgent(store, use_llm=False).toolbox("S01"))
    assert len(strong.focus) == 1 and set(strong.strengths) >= {"Fractions"}


class ScriptedPool:
    """Replies with the next scripted JSON; records what the agent sent."""

    def __init__(self, replies):
        self.replies, self.sent = list(replies), []

    def chat(self, messages, **kw):
        self.sent.append(messages[-1]["content"])
        return json.dumps(self.replies.pop(0)), SimpleNamespace(name="fake"), "fake-model"


def test_llm_agent_loop_with_guardrails(store):
    pool = ScriptedPool([
        {"tool": "make_practice", "args": {"topic": "Fractions"}},           # before topic_stats: rejected
        {"tool": "topic_stats", "args": {}},
        {"tool": "finish", "args": {"focus": [{"topic": "Fractions", "why": "x"}], "note": "n"}},  # no practice yet
        {"tool": "make_practice", "args": {"topic": "Fractions", "n": 3, "level": "easier"}},
        {"tool": "finish", "args": {"focus": [{"topic": "Fractions", "why": "0% on Q1"}, {"topic": "Made up", "why": "?"}],
                                    "note": "Let's fix fractions."}},
    ])
    plan, sets = TutorAgent(store, pool).plan("S02")
    assert plan.planner == "llm" and [f["topic"] for f in plan.focus] == ["Fractions"]
    assert len(sets) == 1 and len(next(iter(sets.values())).items) == 3
    assert "unknown topic" in pool.sent[1] and "make practice first" in pool.sent[3]
    assert [c["tool"] for c in plan.tool_calls][-1] == "finish"


def test_llm_failure_falls_back_to_rules(store):
    plan, sets = TutorAgent(store, ScriptedPool([{"tool": "dance"}] * 9)).plan("S02")
    assert plan.planner == "rules (LLM fallback)" and sets


def test_no_history(store):
    with pytest.raises(LookupError):
        TutorAgent(store, use_llm=False).plan("nobody")


def test_tutor_api_and_traces(tmp_path, monkeypatch):
    monkeypatch.setenv("GANITGURU_EXAM_DB", str(tmp_path / "e.db"))
    monkeypatch.setenv("GANITGURU_TRACE", "on")
    monkeypatch.setenv("GANITGURU_TRACE_DIR", str(tmp_path / "traces"))
    from ganitguru.server.app import app
    c = TestClient(app)
    c.post("/api/exams", json=json.loads((DEMO / "scheme.json").read_text(encoding="utf-8")))
    copies = [{"student_id": f.stem, "text": f.read_text(encoding="utf-8")} for f in sorted((DEMO / "copies").glob("*.txt"))]
    c.post("/api/exams/demo-class6-ut1/copies/text", json={"copies": copies})
    p = c.post("/api/students/S02/plan").json()
    sid = p["practice_set_ids"][0]
    qs = c.get(f"/api/practice/{sid}").json()
    assert qs["questions"] and "answer" not in json.dumps(qs["questions"])
    res = c.post(f"/api/practice/{sid}/answers", json={"answers": {"1": "0"}}).json()
    assert res["score"].endswith(f"/{len(qs['questions'])}")
    hist = c.get("/api/students/S02/plan").json()["practice_history"]
    assert any(h["set_id"] == sid and h["score"] == res["score"] for h in hist)
    assert c.post("/api/students/nobody/plan").status_code == 404
    summ = c.get("/api/traces/summary").json()
    assert summ["tutor.plan"]["calls"] >= 1
