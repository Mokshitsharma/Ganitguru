"""FastAPI endpoints with stub engines (no models, no network) + SQLite history.

Text mode (the current scope) is tested unconditionally; photo-input tests are marked `vision`.
"""
import sys
from pathlib import Path

import cv2
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).parent))
from _synth_pages import page  # noqa: E402

from ganitguru.schema import (Evaluation, Extracted, Handwriting, ImageCheck, Meta, Solution,  # noqa: E402
                              TeacherResult)
from ganitguru.server import app as appmod  # noqa: E402
from ganitguru.server.db import DB  # noqa: E402


class Stub:
    def __init__(self, name, answer="19/12", correct=False, hw=7.5, fail=False):
        self.name, self.answer, self.correct, self.hw, self.fail = name, answer, correct, hw, fail
        self.calls = []

    def status(self):
        return {"stub": self.name}

    def evaluate(self, image=None, text=None, lang="en", student_steps=None, student_answer=None):
        self.calls.append({"image": image is not None, "text": text, "lang": lang, "steps": student_steps,
                           "answer": student_answer})
        if self.fail:
            raise RuntimeError("provider down")
        photo = image is not None
        return TeacherResult(
            image_check=ImageCheck(valid=True, is_maths_work=True, issues=[]) if photo else None,
            handwriting=Handwriting(score_10=self.hw, legibility=7, size_consistency=7, alignment=8, spacing=7,
                                    neatness=8, feedback="Nice.") if photo else None,
            extracted=Extracted(question=text or "Evaluate: 3/4 + 5/6", student_steps=student_steps or [],
                                student_answer=student_answer or ""),
            solution=Solution(steps=["..."], final_answer=self.answer, **{"class": 6}),
            evaluation=Evaluation(student_correct=self.correct if student_steps else None,
                                  first_wrong_step=1 if student_steps else None, marks="0/3"),
            meta=Meta(engine=self.name, lang=lang))


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("ENABLE_VISION", "false")
    appmod._state.clear()
    appmod._state["db"] = DB(tmp_path / "t.db")
    appmod._state["scratch"] = Stub("scratch")
    appmod._state["api"] = Stub("api")
    yield TestClient(appmod.app)
    appmod._state.clear()


def _png():
    return cv2.imencode(".png", page())[1].tobytes()


# ------------------------------------------------------------------ text mode (current scope)
def test_index_is_text_form(client):
    html = client.get("/").text
    assert 'id="question"' in html and 'id="steps"' in html and 'id="answer"' in html
    assert '<div id="photoBlock" hidden>' in html  # photo picker hidden unless the server enables vision


def test_syllabus_and_health(client):
    s = client.get("/syllabus").json()
    assert len(s["classes"]["6"]) == 10 and len(s["classes"]["8"]) == 14
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["vision_enabled"] is False and h["scratch"] == {"stub": "scratch"}


def test_question_only(client):
    r = client.post("/evaluate", data={"question": "Find the HCF of 12 and 18", "engine": "api", "lang": "hi"})
    assert r.status_code == 200
    d = r.json()
    assert set(d) == {"image_check", "handwriting", "extracted", "solution", "evaluation", "meta"}
    assert d["image_check"] is None and d["handwriting"] is None
    assert appmod._state["api"].calls[-1] == {"image": False, "text": "Find the HCF of 12 and 18", "lang": "hi",
                                               "steps": None, "answer": None}
    TeacherResult.model_validate(d)


def test_question_with_working_form(client):
    r = client.post("/evaluate", data={"question": "Evaluate: 3/4 + 5/6", "student_steps": "3/4+5/6 = 8/10\r\n\n= 4/5\n",
                                       "student_answer": "4/5", "student_id": "6B-14"})
    assert r.status_code == 200
    call = appmod._state["scratch"].calls[-1]
    assert call["steps"] == ["3/4+5/6 = 8/10", "= 4/5"] and call["answer"] == "4/5"
    assert r.json()["evaluation"]["first_wrong_step"] == 1
    assert client.get("/students/6B-14/history").json()[0]["question"] == "Evaluate: 3/4 + 5/6"


def test_json_body_and_text_alias(client):
    r = client.post("/evaluate", json={"text": "2x + 3 = 11", "student_steps": ["2x = 8", "x = 4"], "engine": "scratch"})
    assert r.status_code == 200
    assert appmod._state["scratch"].calls[-1]["steps"] == ["2x = 8", "x = 4"]


def test_image_rejected_when_vision_off(client):
    r = client.post("/evaluate", files={"image": ("p.png", _png(), "image/png")},
                    data={"question": "3/4+5/6", "engine": "scratch"})
    assert r.status_code == 400 and "text-only" in r.json()["detail"]
    assert appmod._state["scratch"].calls == []


def test_both_engines_agreement(client):
    d = client.post("/evaluate", data={"question": "3/4+5/6", "engine": "both"}).json()
    assert d["agreement"] == {"agree": True, "same_final_answer": True, "same_verdict": True}
    appmod._state["api"] = Stub("api", answer="1 7/12", correct=True)
    d = client.post("/evaluate", data={"question": "3/4+5/6", "student_steps": "x", "engine": "both"}).json()
    assert d["agreement"]["same_final_answer"] is True and d["agreement"]["same_verdict"] is False


def test_both_with_one_engine_down(client):
    appmod._state["api"] = Stub("api", fail=True)
    d = client.post("/evaluate", data={"question": "3/4+5/6", "engine": "both"}).json()
    assert "error" in d["api"] and d["agreement"] is None and "solution" in d["scratch"]


def test_single_engine_down_is_503(client):
    appmod._state["api"] = Stub("api", fail=True)
    assert client.post("/evaluate", data={"question": "x", "engine": "api"}).status_code == 503


@pytest.mark.parametrize("data,code", [({"engine": "scratch"}, 400), ({"question": "1+1", "engine": "gpt"}, 400),
                                       ({"question": "1+1", "lang": "fr"}, 400), ({"student_steps": "1+1=2"}, 400)])
def test_bad_requests(client, data, code):
    assert client.post("/evaluate", data=data).status_code == code


def test_history_text_mode(client):
    for q in ("1+1", "2+2"):
        client.post("/evaluate", data={"question": q, "student_id": "kid1"})
    h = client.get("/students/kid1/history").json()
    assert [r["question"] for r in h] == ["2+2", "1+1"] and h[0]["handwriting_score"] is None
    assert client.get("/students/kid1/handwriting").json()["count"] == 0


# ------------------------------------------------------------------ photo input (parked)
@pytest.mark.vision
def test_evaluate_image_when_enabled(client, monkeypatch):
    monkeypatch.setenv("ENABLE_VISION", "true")
    r = client.post("/evaluate", files={"image": ("p.png", _png(), "image/png")},
                    data={"engine": "scratch", "lang": "hi", "student_id": "6B-14"})
    assert r.status_code == 200 and r.json()["handwriting"] is not None


@pytest.mark.vision
def test_handwriting_trend_when_enabled(client, monkeypatch):
    monkeypatch.setenv("ENABLE_VISION", "true")
    for s in (5.0, 6.0, 8.0):
        appmod._state["scratch"].hw = s
        client.post("/evaluate", files={"image": ("p.png", _png(), "image/png")},
                    data={"engine": "scratch", "student_id": "kid1"})
    t = client.get("/students/kid1/handwriting").json()
    assert t["count"] == 3 and t["latest"] == 8.0 and t["change_first_to_last_third"] == 3.0
