"""Engine 2 with mocked providers: discovery, fallback, retries, JSON re-ask, schema, verifier override.

Text mode (the current scope) is tested unconditionally; photo-specific tests are marked `vision`.
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from _synth_pages import page  # noqa: E402

from ganitguru.engine2.providers import AllProvidersFailed, ProviderPool, pick_model  # noqa: E402
from ganitguru.engine2.teacher import APITeacher, encode_image, extract_json  # noqa: E402
from ganitguru.schema import TeacherResult  # noqa: E402

Q = "Evaluate: 3/4 + 5/6"
WORK = ["3/4 + 5/6 = 8/10", "= 4/10"]
TEXT_MODEL = "llama-3.3-70b-versatile"
VISION_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct"


class RateLimit(Exception):
    status_code = 429


class Unauthorized(Exception):
    status_code = 401


def llm_json(final="19/12", student_answer="4/10", correct=False, fws=1, question=Q, image_check=True):
    return json.dumps({
        "image_check": {"valid": True, "is_maths_work": True, "issues": []} if image_check else None,
        "handwriting": {"score_10": 7, "legibility": 7, "size_consistency": 6, "alignment": 8, "spacing": 7,
                        "neatness": 7, "feedback": "Neat work. Keep digits the same size."},
        "extracted": {"question": question, "student_steps": WORK, "student_answer": student_answer},
        "solution": {"chapter": "Fractions", "class": 6, "steps": ["LCM of 4 and 6 is 12", "9/12 + 10/12 = 19/12"],
                     "final_answer": final},
        "evaluation": {"student_correct": correct, "first_wrong_step": fws, "marks": "0/3",
                       "teacher_feedback": "Good try! In step 1 you added the denominators.",
                       "hint_for_next_time": "Make denominators equal first."},
    })


class FakeClient:
    """Scripted OpenAI-compatible client."""

    def __init__(self, models, replies, log):
        self._models, self._replies, self.log = models, list(replies), log
        self.models = SimpleNamespace(list=lambda: SimpleNamespace(data=[SimpleNamespace(id=m) for m in self._models]))
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.log.append((kw["model"], kw.get("response_format"), kw["messages"]))
        r = self._replies.pop(0) if self._replies else "{}"
        if isinstance(r, Exception):
            raise r
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=r))])


def make_pool(monkeypatch, scripts: dict, models: dict | None = None, vision: bool = False):
    monkeypatch.setenv("ENABLE_VISION", "true" if vision else "false")
    for k in ("GROQ_API_KEY", "GEMINI_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    models = models or {
        "groq": [TEXT_MODEL, VISION_MODEL, "whisper-large-v3"],
        "gemini": ["models/gemini-2.5-flash"],
        "openrouter": ["meta-llama/llama-4-scout:free"],
    }
    env = {"groq": "GROQ_API_KEY", "gemini": "GEMINI_API_KEY", "openrouter": "OPENROUTER_API_KEY"}
    for name in scripts:
        monkeypatch.setenv(env[name], "test-key")
    log = []

    def factory(base_url, api_key):
        name = next(n for n in env if n in base_url or (n == "gemini" and "googleapis" in base_url))
        return FakeClient(models[name], scripts.get(name, []), log)

    monkeypatch.setattr("ganitguru.engine2.providers.load_env", lambda *a, **k: None)
    return ProviderPool(client_factory=factory, sleep=lambda s: None), log


# ------------------------------------------------------------------ text mode (current scope)
def test_pick_model_patterns():
    live = [TEXT_MODEL, VISION_MODEL, "whisper-large-v3"]
    assert pick_model(["not-there", "*llama-4*"], live) == VISION_MODEL
    assert pick_model(["*vision*"], live) is None
    assert pick_model(["*:free"], ["a:free", "b:free"], allowed={"b:free"}) == "b:free"


def test_text_mode_discovery_needs_no_vision_model(monkeypatch):
    pool, _ = make_pool(monkeypatch, {"groq": []}, models={"groq": [TEXT_MODEL]})
    st = {s["name"]: s for s in pool.status()}
    assert st["groq"]["text_model"] == TEXT_MODEL and st["groq"]["vision_model"] is None
    assert st["groq"]["error"] is None  # no vision model is fine in text-only mode
    assert st["gemini"]["error"] == "GEMINI_API_KEY not set"


def test_text_question_only(monkeypatch):
    pool, log = make_pool(monkeypatch, {"groq": [llm_json(image_check=False)]})
    r = APITeacher(pool).evaluate(text=Q, lang="hi")
    assert log[0][0] == TEXT_MODEL and log[0][1] == {"type": "json_object"}
    assert r.image_check is None and r.handwriting is None
    assert r.evaluation.student_correct is None and r.extracted.student_steps == []
    assert r.meta.lang == "hi" and r.solution.final_answer == "19/12"


def test_text_with_student_work_and_schema(monkeypatch):
    pool, log = make_pool(monkeypatch, {"groq": [llm_json()]})
    r = APITeacher(pool).evaluate(text=Q, student_steps=WORK)
    user_msg = log[0][2][-1]["content"]
    assert "Student's working:" in user_msg and "1. 3/4 + 5/6 = 8/10" in user_msg
    d = r.to_json()
    TeacherResult.model_validate(d)
    assert d["image_check"] is None and d["handwriting"] is None
    assert d["extracted"]["student_answer"] == "4/10"  # taken from the typed working, not the model's copy
    assert d["evaluation"]["student_correct"] is False and d["solution"]["class"] == 6


def test_rate_limit_retries_then_falls_back(monkeypatch):
    pool, log = make_pool(monkeypatch, {"groq": [RateLimit("slow down")] * 4, "gemini": [llm_json()]})
    r = APITeacher(pool).evaluate(text=Q, student_steps=WORK)
    assert r.meta.provider == "gemini"
    assert [m for m, *_ in log][:4] == [TEXT_MODEL] * 4  # attempts_per_provider: 4


def test_fatal_error_skips_retries(monkeypatch):
    pool, log = make_pool(monkeypatch, {"groq": [Unauthorized("bad key")], "gemini": [llm_json()]})
    APITeacher(pool).evaluate(text=Q)
    assert len([m for m, *_ in log if m == TEXT_MODEL]) == 1


def test_all_fail(monkeypatch):
    pool, _ = make_pool(monkeypatch, {"groq": [RateLimit("x")] * 4})
    with pytest.raises(AllProvidersFailed):
        APITeacher(pool).evaluate(text=Q)


def test_reask_on_bad_json(monkeypatch):
    pool, log = make_pool(monkeypatch, {"groq": ["Sure! here you go: {not json", llm_json()]})
    r = APITeacher(pool).evaluate(text=Q, student_steps=WORK)
    assert len(log) == 2 and "not valid JSON" in log[1][2][-1]["content"]
    TeacherResult.model_validate(r.to_json())


def test_verifier_overrides_wrong_model_answer(monkeypatch):
    pool, _ = make_pool(monkeypatch, {"groq": [llm_json(final="8/10")]})
    r = APITeacher(pool).evaluate(text=Q)
    assert r.solution.final_answer == "19/12"
    assert r.meta.model_confident is False and r.meta.answer_verified_by == "sympy"


def test_verifier_remarks_student(monkeypatch):
    # model wrongly says the student is wrong; the typed answer 1 7/12 equals 19/12
    pool, _ = make_pool(monkeypatch, {"groq": [llm_json(correct=False, fws=2)]})
    r = APITeacher(pool).evaluate(text=Q, student_steps=["9/12 + 10/12 = 19/12"], student_answer="1 7/12")
    assert r.evaluation.student_correct is True and r.evaluation.first_wrong_step is None
    assert r.evaluation.marks == "3/3"


def test_checker_used_when_verifier_cannot_parse(monkeypatch):
    q = "A train leaves at 9 and arrives at 11. How long is the journey?"
    pool, log = make_pool(monkeypatch, {"groq": [llm_json(final="2 hours", question=q),
                                                 json.dumps({"final_answer": "2 hours"})]})
    r = APITeacher(pool).evaluate(text=q)
    assert r.meta.answer_verified_by == "llm_checker"
    assert log[-1][0] == TEXT_MODEL


def test_image_rejected_when_vision_off(monkeypatch):
    pool, log = make_pool(monkeypatch, {"groq": [llm_json()]})
    with pytest.raises(ValueError, match="disabled"):
        APITeacher(pool).evaluate(image=page())
    assert log == []


def test_extract_json_tolerates_fences():
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}


# ------------------------------------------------------------------ photo input (parked)
@pytest.mark.vision
def test_vision_discovery_and_image_call(monkeypatch):
    pool, log = make_pool(monkeypatch, {"groq": [llm_json()]}, vision=True)
    st = {s["name"]: s for s in pool.status()}
    assert st["groq"]["vision_model"] == VISION_MODEL
    r = APITeacher(pool).evaluate(image=page())
    assert log[0][0] == VISION_MODEL and r.image_check is not None and r.handwriting is not None
    TeacherResult.model_validate(r.to_json())


@pytest.mark.vision
def test_blurry_image_rejected_without_api_call(monkeypatch):
    import cv2
    pool, log = make_pool(monkeypatch, {"groq": [llm_json()]}, vision=True)
    r = APITeacher(pool).evaluate(image=cv2.GaussianBlur(page(), (41, 41), 0))
    assert not r.image_check.valid and "blurry" in r.image_check.issues
    assert log == []


@pytest.mark.vision
def test_handwriting_blend_weight(monkeypatch):
    pool, _ = make_pool(monkeypatch, {"groq": [llm_json()]}, vision=True)
    r = APITeacher(pool, local_hw_weight=1.0).evaluate(image=page())
    from ganitguru.vision.handwriting import rate
    from ganitguru.vision.quality import check_quality
    assert r.handwriting.score_10 == rate(check_quality(page()).ink).score_10


@pytest.mark.vision
def test_image_encoding_under_limit():
    url = encode_image(page(w=4000, h=3000), max_side=1600, max_bytes=200_000)
    assert url.startswith("data:image/jpeg;base64,") and len(url) * 3 / 4 < 220_000


class JsonValidateFailed(Exception):
    status_code = 400

    def __str__(self):
        return "Error code: 400 - {'error': {'message': 'Failed to generate JSON.', 'code': 'json_validate_failed'}}"


def test_json_validate_failed_retries_without_json_mode(monkeypatch):
    pool, log = make_pool(monkeypatch, {"groq": [JsonValidateFailed(), llm_json(image_check=False)]})
    r = APITeacher(pool).evaluate(text=Q)
    assert r.meta.provider == "groq" and r.solution.final_answer == "19/12"
    assert log[0][1] == {"type": "json_object"} and log[1][1] is None  # second try: plain text, JSON extracted


def test_api_photo_without_vision_model_gives_clear_error(monkeypatch):
    pool, log = make_pool(monkeypatch, {"groq": []}, models={"groq": [TEXT_MODEL]}, vision=True)
    from ganitguru.server import app as _  # noqa: F401 - import check only
    import numpy as np
    page = np.full((900, 700, 3), 255, np.uint8)
    import cv2
    for i in range(6):
        cv2.putText(page, "3/4+5/6=19/12", (60, 120 + i * 110), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (20, 20, 20), 3)
    with pytest.raises(ValueError, match="cannot read photos"):
        APITeacher(pool).evaluate(image=cv2.imencode(".png", page)[1].tobytes())
    assert log == []


class RateLimitWithHeader(Exception):
    status_code = 429

    def __init__(self, wait):
        super().__init__("rate limited")
        self.response = SimpleNamespace(headers={"retry-after": str(wait)})


def test_retry_after_parsing():
    from ganitguru.engine2.providers import retry_after_s
    assert retry_after_s(RateLimitWithHeader(7)) == 7.0
    assert retry_after_s(Exception("Rate limit reached. Please try again in 1m2.5s. Visit ...")) == 62.5
    assert retry_after_s(Exception("Please try again in 820ms.")) == 0.82
    assert retry_after_s(Exception("no hint")) is None


def test_429_honours_retry_after_with_exponential_floor(monkeypatch):
    pool, log = make_pool(monkeypatch, {"groq": [RateLimitWithHeader(5), RateLimit("x"), llm_json(image_check=False)]})
    waits = []
    pool.sleep = waits.append
    r = APITeacher(pool).evaluate(text=Q)
    assert r.meta.provider == "groq"
    assert waits == [5.0, 2.0]  # header 5 s beats backoff 1 s; then backoff 2 s (no header)


def test_429_with_long_retry_after_falls_back_to_gemini(monkeypatch):
    pool, log = make_pool(monkeypatch, {"groq": [RateLimitWithHeader(600)], "gemini": [llm_json(image_check=False)]})
    waits = []
    pool.sleep = waits.append
    r = APITeacher(pool).evaluate(text=Q)
    assert r.meta.provider == "gemini" and waits == []


def test_backoff_is_capped(monkeypatch):
    pool, _ = make_pool(monkeypatch, {"groq": []})
    assert pool._wait_s(RateLimit("x"), "rate_limit", 10, [1]) == 20.0
