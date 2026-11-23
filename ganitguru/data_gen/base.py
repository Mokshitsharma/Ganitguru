"""Template registry and helpers for the synthetic data generators.

A *family* is one question type with one solution procedure (e.g. HCF by prime
factorisation). Each family is registered with N phrasing *variants*; every variant is a
separate template id. The LAST variant of each family is held out for the test split, so test
questions use phrasings and contexts the model never saw in training.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from fractions import Fraction
from typing import Callable

from ganitguru.curriculum.syllabus import BY_KEY
from ganitguru.verifier.fmt import fmt_decimal, fmt_frac
from ganitguru.verifier.safe_eval import calc

GenFn = Callable[[random.Random, str, int], dict]


@dataclass(frozen=True)
class Template:
    family: str
    variant: int
    n_variants: int
    tag: str
    chapter: str  # syllabus key, e.g. 'c6p1ch05'
    qtype: str
    fn: GenFn
    parseable: bool  # English question text is expected to be parsed by verifier.parse
    hindi: bool = True

    @property
    def id(self) -> str:
        return f"{self.family}.v{self.variant}"

    @property
    def split(self) -> str:
        return "test" if self.variant == self.n_variants - 1 else "train"

    def generate(self, rng: random.Random, lang: str = "en") -> dict:
        out = self.fn(rng, lang, self.variant)
        ch = BY_KEY[self.chapter]
        sample = {
            "template_id": self.id, "family": self.family, "tag": self.tag, "chapter_key": ch.key,
            "class": ch.cls, "chapter": ch.title, "lang": lang, "kind": "solve",
            "qtype": out.pop("qtype", self.qtype), "parseable": self.parseable and lang == "en",
        }
        sample.update(out)
        return sample


TEMPLATES: dict[str, Template] = {}


def template(family: str, tag: str, chapter: str, qtype: str, variants: int = 3,
             parseable: bool = False, hindi: bool = True):
    if chapter not in BY_KEY:
        raise KeyError(f"{family}: unknown chapter key {chapter}")
    if variants < 2:
        raise ValueError("need >= 2 variants so one can be held out for test")

    def deco(fn: GenFn) -> GenFn:
        for v in range(variants):
            t = Template(family, v, variants, tag, chapter, qtype, fn, parseable, hindi)
            if t.id in TEMPLATES:
                raise ValueError(f"duplicate template {t.id}")
            TEMPLATES[t.id] = t
        return fn
    return deco


# ---------------------------------------------------------------- text helpers
def tr(lang: str, en: str, hi: str) -> str:
    return hi if lang == "hi" else en


def pick(lang: str, v: int, pairs: list[tuple[str, str]], **kw) -> str:
    """Choose phrasing variant v (wraps around) in the requested language and format it."""
    en, hi = pairs[v % len(pairs)]
    return (hi if lang == "hi" else en).format(**kw)


def C(expr: str) -> str:
    """A <calc> span followed by its exact result, e.g. '<calc>12*7</calc>84'."""
    return f"<calc>{expr}</calc>{calc(expr)}"


def F(v) -> str:
    return fmt_frac(Fraction(v))


def D(v) -> str:
    return fmt_decimal(Fraction(v))


def money(v) -> str:
    return f"₹{fmt_decimal(Fraction(v))}"


def out(question: str, steps: list[str], answer: str, params: dict, **extra) -> dict:
    d = {"question": question, "steps": steps, "final_answer": answer, "params": params}
    d.update(extra)
    return d


# Indian-context vocabulary for word problems (en, hi)
NAMES = ["Aarav", "Diya", "Kabir", "Ananya", "Rohan", "Meera", "Ishaan", "Priya", "Arjun", "Zoya",
         "Vihaan", "Sara", "Aditya", "Fatima", "Kavya", "Raghav", "Nisha", "Tenzin", "Harpreet", "Lakshmi"]
ITEMS = [("pens", "पेन"), ("notebooks", "कॉपियाँ"), ("mangoes", "आम"), ("bananas", "केले"),
         ("pencils", "पेंसिलें"), ("erasers", "रबड़"), ("samosas", "समोसे"), ("ladoos", "लड्डू"),
         ("story books", "कहानी की किताबें"), ("kites", "पतंगें")]
CITIES = ["Delhi", "Jaipur", "Pune", "Lucknow", "Chennai", "Kochi", "Patna", "Bhopal", "Indore", "Guwahati"]
