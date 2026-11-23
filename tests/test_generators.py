"""Every generated sample must self-verify; splits and syllabus mapping must be consistent."""
import random
import zlib
from collections import Counter

import pytest

import ganitguru.data_gen.topics  # noqa: F401
from ganitguru.curriculum.syllabus import BY_KEY, CHAPTERS, NON_GENERATIVE_TAGS
from ganitguru.data_gen.base import TEMPLATES
from ganitguru.data_gen.mistakes import MISTAKES, make_attempt, source_templates
from ganitguru.verifier import check_sample

N_PER_TEMPLATE = 25
REQUIRED_KEYS = {"question", "steps", "final_answer", "qtype", "params", "class", "chapter", "lang", "template_id"}


@pytest.mark.parametrize("tid", sorted(TEMPLATES))
@pytest.mark.parametrize("lang", ["en", "hi"])
def test_template_self_verifies(tid, lang):
    t = TEMPLATES[tid]
    rng = random.Random(zlib.crc32(f"{tid}:{lang}".encode()))
    for _ in range(N_PER_TEMPLATE):
        s = t.generate(rng, lang)
        assert REQUIRED_KEYS <= s.keys()
        assert s["steps"], "a solution must have steps"
        rep = check_sample(s)
        assert rep.ok, (s["question"], s["final_answer"], rep.errors)


@pytest.mark.parametrize("name", sorted(MISTAKES))
def test_mistakes_are_really_wrong(name):
    m = MISTAKES[name]
    rng = random.Random(7)
    made = 0
    for t in source_templates(m):
        for lang in ("en", "hi"):
            for _ in range(15):
                a = make_attempt(t.generate(rng, lang), m, rng)
                if a is None:
                    continue
                made += 1
                assert a["student_correct"] is False
                rep = check_sample(a)
                assert rep.ok, (a["question"], a["student_answer"], rep.errors)
                assert str(a["first_wrong_step"]) in a["critique"]
    assert made > 0, f"mistake model {name} never fired"


def test_correct_attempts_verify():
    rng = random.Random(3)
    for t in list(TEMPLATES.values())[::7]:
        a = make_attempt(t.generate(rng, "en"), None, rng)
        assert a["student_correct"] and a["first_wrong_step"] is None
        assert check_sample(a).ok


def test_every_family_has_a_test_template_and_train_templates():
    fam = Counter()
    splits = {}
    for t in TEMPLATES.values():
        fam[t.family] += 1
        splits.setdefault(t.family, set()).add(t.split)
    for f, k in fam.items():
        assert k >= 2
        assert splits[f] == {"train", "test"}, f


def test_templates_map_to_syllabus():
    for t in TEMPLATES.values():
        ch = BY_KEY[t.chapter]
        assert t.tag in ch.tags, f"{t.id}: tag {t.tag} not in {ch.key} {ch.tags}"


def test_syllabus_coverage_report():
    covered = {t.tag for t in TEMPLATES.values()}
    missing = {tag for c in CHAPTERS for tag in c.tags} - covered - NON_GENERATIVE_TAGS
    # Tags allowed to have no generator yet (documented in README limitations).
    assert missing <= {"line_graphs"}, missing


def test_syllabus_shape():
    by_class = Counter(c.cls for c in CHAPTERS)
    assert by_class[6] == 10
    assert by_class[7] == 15
    assert by_class[8] == 14
    assert [c.title for c in CHAPTERS if c.cls == 8 and c.part == 2][:3] == [
        "Fractions in Disguise", "The Baudhayana-Pythagoras Theorem", "Proportional Reasoning-2"]


def test_hindi_text_present():
    rng = random.Random(0)
    s = TEMPLATES["hcf.v0"].generate(rng, "hi")
    assert "म.स." in s["question"]
