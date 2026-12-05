"""GanitGuru Lens: checker on known notebook cases, JSON validation, kappa, indicator formulas, scoring."""
from __future__ import annotations

import json
from fractions import Fraction

import pytest

from ganitguru.lens import load_config
from ganitguru.lens.checker import check_item
from ganitguru.lens.definitions import score_definition
from ganitguru.lens.numbers import grouping, parse_quantity, round_to
from ganitguru.lens.schema import PageExtraction


def chk(q=None, steps=(), fa=None, **kw):
    return check_item({"question_text": q, "student_steps": list(steps), "final_answer": fa, **kw})


# ------------------------------------------------------------------ known cases from the two notebooks
@pytest.mark.parametrize("item", [
    dict(q="102 × 102", fa="10404"),
    dict(fa="102 × 102 = 10404"),
    dict(q="97 × 25", steps=["97 × 25", "= 2425"], fa="2425"),
    dict(fa="640 crore < 60 billion"),
    dict(q="640 crore ____ 60 billion", fa="<"),
    dict(fa="1 lakh = 100 thousands"),
    dict(q="Round off 29,05,32,481 to the nearest thousand.", fa="29,05,32,000"),
    dict(q="5 × (3 + 2) + 7 × 8 + 3", steps=["= 5 × 5 + 7 × 8 + 3", "= 25 + 56 + 3", "= 84"], fa="84"),
    dict(q="6 × 3 − 4 × 8 × 5", steps=["= 18 − 160", "= −142"], fa="−142"),
])
def test_known_cases_are_correct(item):
    r = chk(**item)
    assert r.model_correct == "true", r


def test_known_cases_expected_values():
    assert chk(q="102 × 102", fa="1").expected.startswith("10,404")
    assert chk(q="97 × 25", fa="1").expected == "2425"
    assert chk(q="Round off 29,05,32,481 to the nearest thousand", fa="1").expected.startswith("29,05,32,000")
    assert chk(q="5 × (3 + 2) + 7 × 8 + 3", fa="1").expected == "84"
    assert chk(q="6 × 3 − 4 × 8 × 5", fa="1").expected == "-142"


@pytest.mark.parametrize("item,etype", [
    (dict(q="97 × 25", fa="2452"), "transcription"),                       # digits swapped
    (dict(q="6 × 3 − 4 × 8 × 5", steps=["= 18 − 160", "= 142"], fa="142"), "conceptual"),   # sign
    (dict(q="6 × 3 − 4 × 8 × 5", fa="560"), "procedural"),                  # left to right, no precedence
    (dict(q="5 × (3 + 2) + 7 × 8 + 3", steps=["= 25 + 56 + 3", "= 85"], fa="85"), "calculation"),
    (dict(fa="640 crore > 60 billion"), "conceptual"),
    (dict(fa="1 lakh = 10 thousands"), "place_value_notation"),
    (dict(q="Round off 29,05,32,481 to the nearest thousand", fa="29,05,00,000"), "conceptual"),  # wrong place
    (dict(q="Round off 29,05,32,481 to the nearest thousand", fa="29,05,32,481"), "calculation"),
    (dict(q="Write 29,05,32,481 in the international system", fa="29,05,32,481"), "place_value_notation"),
    (dict(q="Find the place value of 7 in 3,47,215", fa="7"), "conceptual"),  # face value
    (dict(q="Which is greater: 5,00,000 or 4,99,999?", fa="4,99,999"), "conceptual"),
    (dict(fa="5 × (3 + 2) = 5 × 3 + 2"), "procedural"),                     # distributive misapplied
    (dict(q="102 × 102", steps=["102 × 102 ="]), "incomplete"),
])
def test_wrong_answers_and_error_types(item, etype):
    r = chk(**item)
    assert r.model_correct == "false", r
    assert r.error_type == etype, r


def test_first_wrong_step():
    r = chk(q="5 × (3 + 2) + 7 × 8 + 3", steps=["= 5 × 5 + 7 × 8 + 3", "= 25 + 56 + 3", "= 85"], fa="85")
    assert r.first_wrong_step == 3


def test_distributive_identity_with_letters():
    assert chk(fa="a × (b + c) = a × b + a × c").model_correct == "true"
    assert chk(fa="a(b + c) = ab + c").model_correct == "false"


def test_button_presses_with_parent_context():
    ctx = "The Tedious Ten has only a +10 button. How many times must it be pressed to show these numbers?"
    assert check_item({"question_text": "3700 ?", "final_answer": "370 times", "context": ctx}).model_correct == "true"
    assert check_item({"question_text": "One Lakh ?", "final_answer": "10000 times", "context": ctx}).model_correct == "true"
    assert check_item({"question_text": "1000 ?", "final_answer": "10 times", "context": ctx}).model_correct == "false"


def test_vertical_working_and_later_steps():
    r = chk(q="How much more than one lakh is 1,06,000?", steps=["population more than", "1,06,000", "- 1,00,000"],
            fa="6,000")
    assert (r.model_correct, r.kind) == ("true", "expression")


def test_unknown_items_are_not_checkable():
    assert chk(q="Draw a place value chart", fa="(chart)").model_correct == "not_checkable"
    assert check_item({"item_type": "definition", "student_steps": ["Even number: divisible by 2"]}).kind == "definition"
    blank = check_item({"question_text": "97 × 25", "left_blank_or_question_mark": "yes", "student_steps": []})
    assert blank.model_correct == "not_checkable"


# ------------------------------------------------------------------ number reading
def test_numbers():
    assert parse_quantity("29,05,32,481") == 290532481
    assert parse_quantity("290,532,481") == 290532481
    assert parse_quantity("29,0,532481") is None
    assert parse_quantity("640 crore") == 6_400_000_000
    assert parse_quantity("60 billion") == 60_000_000_000
    assert parse_quantity("1 lakh") == parse_quantity("100 thousands") == 100_000
    assert parse_quantity("twenty-nine crore five lakh thirty-two thousand four hundred eighty-one") == 290532481
    assert parse_quantity("one thousand crore") == 10**10
    assert parse_quantity("6.4 billion") == Fraction(6_400_000_000)
    assert grouping("29,05,32,481") == "indian" and grouping("290,532,481") == "international"
    assert grouping("12,345") == "both" and grouping("1,2345") is None
    assert round_to(290532481, 1000) == 290532000 and round_to(1500, 1000) == 2000


# ------------------------------------------------------------------ definitions rubric
def test_definitions():
    assert score_definition("Prime number: The number which is divisible by one and it self is called prime")["score"] == 2
    assert score_definition("Composite number: The number which has two or more factors.")["score"] == 0
    assert score_definition("Integers: All whole number with positive or negative sign, -2, -1, 0, 1")["term"] == "integer"
    assert score_definition("Real number: All rational and irrational number")["term"] == "real"
    assert score_definition("Co - Prime number: The two numbers whose HCF only one")["score"] == 2
    r = score_definition("Rational number: a number of the form p/q where p and q are integers")
    assert r["score"] == 1 and r["missing"] == ["q_nonzero"]


# ------------------------------------------------------------------ JSON validation
def _item(**kw):
    base = {"item_id": "2(b)", "item_type": "computation", "question_text": "97 × 25", "student_steps": ["= 2425"],
            "final_answer": "2425", "num_steps_shown": 1, "strikethroughs": {"count": 0, "crossed_out": []},
            "alternative_method": {"present": "no", "text": None}, "left_blank_or_question_mark": "no",
            "teacher_mark": "tick", "teacher_correction_text": None, "language_notes": None, "hindi_gloss": "no",
            "spelling_errors": [], "legibility": 4, "confidence": "high"}
    base.update(kw)
    return base


def test_schema_accepts_valid_page():
    p = PageExtraction.model_validate({"page_no": "3", "date": "06-04-26", "heading": "Large Numbers",
                                       "items": [_item(), _item(item_id="unclear", legibility="unclear")]})
    assert len(p.items) == 2


@pytest.mark.parametrize("bad", [
    {"num_steps_shown": 3},                      # does not match student_steps
    {"legibility": 7},
    {"teacher_mark": "red tick"},
    {"item_type": "essay"},
    {"surprise": 1},                             # extra keys are rejected
    {"strikethroughs": {"count": 0, "crossed_out": ["2425"]}},
])
def test_schema_rejects_invalid(bad):
    with pytest.raises(Exception):
        PageExtraction.model_validate({"items": [_item(**bad)]})


class _Prov:
    name = "fake"


class FakePool:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), []

    def chat(self, messages, **kw):
        self.calls.append(messages)
        return self.replies.pop(0), _Prov(), "fake-vision"


@pytest.fixture
def page_png(tmp_path, monkeypatch):
    import cv2
    import numpy as np
    from ganitguru.lens import extract
    monkeypatch.setattr(extract, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(extract, "MANUAL", tmp_path / "manual")
    (tmp_path / "cache").mkdir()
    p = tmp_path / "page.png"
    cv2.imwrite(str(p), np.full((60, 40, 3), 255, np.uint8))
    return {"key": "T-s02L", "student": "T", "scan": 2, "side": "L", "path": str(p)}


def _ex(pool):
    from ganitguru.lens.extract import Extractor
    return Extractor({"extraction": {"prompt_version": "t", "provider_order": [], "pass2_provider_order": [],
                                     "min_interval_s": 0}}, "p1", pool=pool, sleep=lambda s: None)


def test_extract_retry_then_ok_and_cache(page_png):
    good = json.dumps({"page_no": "3", "date": None, "heading": None, "items": [_item()]})
    pool = FakePool(["<think>{x}</think> not json", "```json\n" + good + "\n```"])
    r = _ex(pool).extract_page(page_png)
    assert r["status"] == "ok" and r["attempts"] == 2 and len(pool.calls) == 2
    assert "failed validation" in pool.calls[1][-1]["content"]          # the error went back to the model
    pool2 = FakePool([])                                                # a re-run is served from the cache
    r2 = _ex(pool2).extract_page(page_png)
    assert r2["status"] == "ok" and r2["from_cache"] and not pool2.calls


def test_extract_two_failures_need_manual(page_png):
    bad = json.dumps({"items": [_item(num_steps_shown=5)]})
    r = _ex(FakePool([bad, bad])).extract_page(page_png)
    assert r["status"] == "needs_manual" and r["data"] is None and len(r["errors"]) == 2


# ------------------------------------------------------------------ kappa
def test_cohen_kappa_textbook_example():
    from ganitguru.lens.validation import cohen_kappa
    pairs = [("r", "r")] * 20 + [("r", "w")] * 5 + [("w", "r")] * 10 + [("w", "w")] * 15
    k = cohen_kappa(pairs)
    assert k["po"] == pytest.approx(0.7) and k["pe"] == pytest.approx(0.5) and k["kappa"] == pytest.approx(0.4)
    assert cohen_kappa([("r", "r")] * 4)["kappa"] is None          # chance agreement 1: undefined
    assert cohen_kappa([])["n"] == 0


def test_teacher_agreement_mapping():
    from ganitguru.lens.validation import teacher_agreement
    items = [{"student": "A", "teacher_mark": "tick", "model_correct": "true"},
             {"student": "A", "teacher_mark": "correction", "model_correct": "false"},
             {"student": "A", "teacher_mark": "cross", "model_correct": "true"},
             {"student": "A", "teacher_mark": "none", "model_correct": "true"},
             {"student": "A", "teacher_mark": "tick", "model_correct": "not_checkable"}]
    ag = teacher_agreement(items)
    assert ag["n"] == 3 and ag["confusion"][("right", "wrong")] == 1 and ag["n_teacher_marked_not_checkable"] == 1


# ------------------------------------------------------------------ indicator formulas on a fixture
def _fx(uid, itype="computation", mc="true", steps=2, strike=0, alt="no", blank="no", et=None, leg=4, hindi="no",
        spell=(), words=10, def_score=None, item_id=None, key="F-s01F", page="p.1"):
    return {"uid": uid, "student": "F", "key": key, "page_ref": page, "item_id": item_id or uid, "item_type": itype,
            "model_correct": mc, "num_steps_shown": steps, "strike_count": strike, "alternative_method": alt,
            "left_blank_or_question_mark": blank, "attempted": itype != "note" and blank != "yes",
            "error_type": et, "legibility": leg, "hindi_gloss": hindi, "spelling_errors": list(spell), "words": words,
            "def_score": def_score}


FIXTURE = [
    _fx("1", steps=3, strike=1),                       # correct, self-corrected
    _fx("2", mc="false", et="calculation", steps=1, strike=1),
    _fx("3", steps=2, alt="yes"),
    _fx("4", mc="not_checkable", steps=0, blank="yes"),  # left blank
    _fx("5", itype="word_problem", mc="false", et="conceptual", steps=4, hindi="yes", spell=["possitive"]),
    _fx("6", itype="definition", mc="not_checkable", steps=3, def_score=2, words=20),
    _fx("7", itype="definition", mc="not_checkable", steps=2, def_score=1, words=20),
    _fx("8", itype="note", mc="not_checkable", steps=5, item_id="note-1", hindi="yes", words=40),
]


def test_indicator_formulas():
    from ganitguru.lens.indicators import student_indicators
    pages = [{"key": "F-s01F", "page_ref": "p.1", "heading": "Large Numbers", "date": "06-04-26"}]
    ind = {r["key"]: r for r in student_indicators("F", FIXTURE, pages, load_config())}
    assert (ind["accuracy"]["numerator"], ind["accuracy"]["denominator"]) == (2, 4)          # 1,3 of 1,2,3,5
    assert ind["accuracy"]["evidence_items"] == ["p.1 #1", "p.1 #2", "p.1 #3", "p.1 #5"]
    assert (ind["completion"]["numerator"], ind["completion"]["denominator"]) == (6, 7)      # note excluded, 4 blank
    assert ind["process"]["value"] == pytest.approx((3 + 1 + 2) / 3)                         # computations 1,2,3
    assert ind["process"]["score_0_100"] == pytest.approx(100 * min(2 / 3, 1))
    assert (ind["self_correction"]["numerator"], ind["self_correction"]["denominator"]) == (1, 2)
    assert ind["flexibility"]["value"] == pytest.approx(1 / 6) and ind["flexibility"]["evidence_items"] == ["p.1 #3"]
    assert ind["conceptual"]["value"] == pytest.approx(1.5) and ind["conceptual"]["score_0_100"] == pytest.approx(75)
    assert ind["error_calculation"]["value"] == pytest.approx(0.5) and ind["error_conceptual"]["value"] == pytest.approx(0.5)
    assert ind["hindi_gloss"]["value"] == pytest.approx(2 / 8)
    assert ind["spelling"]["value"] == pytest.approx(100 * 1 / 130)        # 5x10 + 20 + 20 + 40 words
    assert ind["legibility"]["value"] == pytest.approx(4) and ind["dated_headings"]["value"] == 1
    assert ind["numbering"]["value"] == 1
    for r in ind.values():                         # no value without evidence and a formula
        assert r["formula"]
        if r["value"] and not r["key"].startswith("error_"):
            assert r["evidence_items"], r["key"]


def test_numbering_consistency():
    from ganitguru.lens.indicators import numbering_consistency
    mk = lambda ids: [{"item_id": i, "item_type": "computation"} for i in ids]  # noqa: E731
    assert numbering_consistency(mk(["1", "2(a)", "(b)", "3."]))[0] is True
    assert numbering_consistency(mk(["3", "2"]))[0] is False
    assert numbering_consistency(mk(["??x"]))[0] is False
    assert numbering_consistency(mk([]))[0] is None


# ------------------------------------------------------------------ scoring
def test_composite_and_sensitivity():
    from ganitguru.lens.scoring import COMPONENTS, composite, sensitivity
    w = load_config()["weights"]
    assert sum(w.values()) == 100
    assert composite({k: 50.0 for k in COMPONENTS}, w)[0] == pytest.approx(50)
    c, missing = composite({**{k: 100.0 for k in COMPONENTS}, "self_correction": None}, w)
    assert c == pytest.approx(100) and missing == ["self_correction"]
    ind = [{"student": s, "key": k, "score_0_100": v}
           for s, vals in {"A": {"accuracy": 90, "flexibility": 0}, "B": {"accuracy": 60, "flexibility": 100}}.items()
           for k, v in {**{k: 50 for k in COMPONENTS}, **vals}.items()]
    sens = sensitivity(ind, load_config())
    assert sens["scenarios"][0]["ranking"] == "B > A"            # 30*90+15*0 < 30*60+15*100
    assert len(sens["scenarios"]) == 2 + 2 * len(COMPONENTS)


def test_review_flags():
    from ganitguru.lens.review import flag_reasons
    assert flag_reasons({"confidence": "low", "teacher_mark": "none", "model_correct": "true"}) == ["low extraction confidence"]
    assert "checker says wrong, teacher ticked" in flag_reasons({"confidence": "high", "teacher_mark": "tick", "model_correct": "false"})
    assert flag_reasons({"confidence": "high", "teacher_mark": "unclear", "model_correct": "true"}) == ["unclear: teacher_mark"]
    assert flag_reasons({"confidence": "high", "teacher_mark": "tick", "model_correct": "true"}) == []
