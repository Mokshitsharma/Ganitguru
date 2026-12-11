"""Teacher-mode API end to end with typed copies (no models, no network)."""
import io
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

DEMO = Path(__file__).resolve().parents[1] / "data" / "exam_demo"


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("GANITGURU_EXAM_DB", str(tmp_path / "exams.db"))
    monkeypatch.setenv("GANITGURU_DB", str(tmp_path / "g.db"))
    monkeypatch.setenv("ENABLE_VISION", "false")
    from ganitguru.server.app import app
    return TestClient(app)


def _setup(client):
    scheme = json.loads((DEMO / "scheme.json").read_text(encoding="utf-8"))
    r = client.post("/api/exams", json=scheme)
    assert r.status_code == 200, r.text
    copies = [{"student_id": f.stem, "text": f.read_text(encoding="utf-8")} for f in sorted((DEMO / "copies").glob("*.txt"))]
    r = client.post("/api/exams/demo-class6-ut1/copies/text", json={"copies": copies})
    assert r.status_code == 200, r.text
    return r.json()


def test_pages_served(client):
    assert client.get("/exam").status_code == 200
    assert client.get("/exam-demo/scheme.json").status_code == 200
    assert client.get("/exam-demo/../../ganitguru/config.py").status_code == 404


def test_create_exam_reports_check(client):
    scheme = json.loads((DEMO / "scheme.json").read_text(encoding="utf-8"))
    d = client.post("/api/exams", json=scheme).json()
    assert d["exam_id"] == "demo-class6-ut1" and d["max_total"] == 12 and d["check"]["ok"]
    assert client.get("/api/exams").json()[0]["exam_id"] == "demo-class6-ut1"
    bad = dict(scheme, questions=[dict(scheme["questions"][0], max_marks=1)])
    assert client.post("/api/exams", json=bad).status_code == 422


def test_csv_scheme_upload(client):
    csv_text = 'qno,question,max_marks,answer,steps\n1,"Evaluate: 3/4 + 5/6",3,19/12,"9/12 + 10/12 | 1 | M; 19/12 | 1 | A"\n'
    r = client.post("/api/exams", files={"file": ("s.csv", csv_text, "text/csv")}, data={"exam_id": "csv one", "title": "CSV"})
    assert r.status_code == 200 and r.json()["exam_id"] == "csv-one"


def test_typed_copies_marks_review_override_exports(client):
    d = _setup(client)
    assert {r["student_id"]: r["total"] for r in d["results"]} == {"S01": 12, "S02": 2, "S03": 7}
    assert client.get("/api/exams/demo-class6-ut1/copies/S01").json()["result"]["total"] == 12

    queue = client.get("/api/exams/demo-class6-ut1/review").json()
    assert queue and all(q["student_id"] == "S03" for q in queue)
    q1 = next(q for q in queue if q["qno"] == "1")
    assert client.post("/api/exams/demo-class6-ut1/copies/S03/override", json={"qno": "1", "marks": 5}).status_code == 422
    r = client.post("/api/exams/demo-class6-ut1/copies/S03/override", json={"qno": "1", "marks": 2.5, "note": "ok"})
    assert r.json()["total"] == 7 - q1["awarded"] + 2.5
    assert not any(q["qno"] == "1" for q in client.get("/api/exams/demo-class6-ut1/review").json())

    # re-marking keeps the teacher's marks
    rg = client.post("/api/exams/demo-class6-ut1/regrade").json()
    assert next(x for x in rg["results"] if x["student_id"] == "S03")["marks"]["1"] == 2.5

    csv_text = client.get("/api/exams/demo-class6-ut1/marks.csv").text
    assert "S03" in csv_text and csv_text.startswith("roll_no")
    x = client.get("/api/exams/demo-class6-ut1/marks.xlsx")
    assert x.status_code == 200 and x.content[:2] == b"PK"
    lab = [json.loads(l) for l in client.get("/api/exams/demo-class6-ut1/labelled.jsonl").text.splitlines()]
    assert len(lab) == 1 and lab[0]["teacher_marks"] == 2.5

    rep = client.get("/api/exams/demo-class6-ut1/report").json()
    assert rep["copies"] == 3 and len(rep["questions"]) == 5


def test_upload_needs_vision(client):
    _setup(client)
    r = client.post("/api/exams/demo-class6-ut1/copies/upload", files={"files": ("S09.pdf", b"%PDF-1.4", "application/pdf")})
    assert r.status_code == 400 and "ENABLE_VISION" in r.json()["detail"]


def test_upload_with_fake_transcriber(client, monkeypatch):
    _setup(client)
    monkeypatch.setenv("ENABLE_VISION", "true")
    from ganitguru.exam.transcribe import PageText
    from ganitguru.server import exam_routes

    class Fake:
        def transcribe(self, pages):
            return [PageText(1, "Name: Meera Roll 9\nQ1. 3/4 + 5/6 = 9/12 + 10/12\n= 19/12", student_name="Meera", roll_no="9"),
                    PageText(2, "", ok=False, issues=["blurry"])][: len(pages)]

    monkeypatch.setitem(exam_routes._state, "transcriber", Fake())
    files = [("files", ("S09_p1.jpg", b"x", "image/jpeg")), ("files", ("S09_p2.jpg", b"y", "image/jpeg"))]
    d = client.post("/api/exams/demo-class6-ut1/copies/upload", files=files).json()
    r = d["results"][0]
    assert d["graded"] == 1 and r["student_id"] == "S09" and r["pages"] == 2
    assert r["marks"]["1"] == 3 and r["page_problems"] == ["page 2: blurry"] and r["student_name"] == "Meera"


def test_judge_endpoint_uses_llm(client, monkeypatch):
    _setup(client)
    from ganitguru.server import exam_routes
    monkeypatch.setitem(exam_routes._state, "judge", lambda q, a, aw: {"marks": 2, "reason": "fine", "model": "fake"})
    r = client.post("/api/exams/demo-class6-ut1/copies/S03/judge", json={"qno": "1"})
    assert r.json()["marks"] == 2
    q = next(x for x in client.get("/api/exams/demo-class6-ut1/review").json() if x["qno"] == "1")
    assert q["judge_suggestion"]["reason"] == "fine"


def test_text_must_be_a_string(client):
    _setup(client)
    r = client.post("/api/exams/demo-class6-ut1/copies/text",
                    json={"copies": [{"student_id": "S09", "text": {"value": "Q1. 19/12"}}]})
    assert r.status_code == 400 and "string" in r.json()["detail"]


def test_unknown_exam_404(client):
    assert client.get("/api/exams/nope").status_code == 404
    assert client.post("/api/exams/nope/copies/text", json={"copies": []}).status_code == 404
