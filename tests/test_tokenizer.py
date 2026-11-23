"""Tokenizer: digits are always single tokens, specials are atomic, segment encoding is consistent."""
import json
import random
import re
from pathlib import Path

import pytest

from ganitguru.scratch_llm.format import SPECIAL, parse_output, plain_text, segments
from ganitguru.scratch_llm.tokenizer import GGTokenizer, build_empty

TOK = Path("checkpoints/tokenizer.json")


@pytest.fixture(scope="module")
def tok():
    if TOK.exists():
        return GGTokenizer(TOK)
    # fall back to a small tokenizer trained on generated samples (keeps the test self-contained)
    import ganitguru.data_gen.topics  # noqa: F401
    from tokenizers import pre_tokenizers, trainers

    from ganitguru.data_gen.base import TEMPLATES
    rng = random.Random(0)
    texts = [plain_text(t.generate(rng, lang)) for t in TEMPLATES.values() for lang in ("en", "hi") for _ in range(3)]
    t = build_empty()
    t.train_from_iterator(texts, trainers.BpeTrainer(vocab_size=1500, special_tokens=SPECIAL,
                                                     initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    p = Path("checkpoints/_test_tokenizer.json")
    p.parent.mkdir(exist_ok=True)
    t.save(str(p))
    return GGTokenizer(p)


@pytest.mark.parametrize("text", ["12345", "3.14159", "LCM of 12 and 18 = 36", "₹1,23,456", "x = -1024",
                                  "2^10 = 1024", "क्षेत्रफल = 48 सेमी²", "<calc>987*654</calc>645498"])
def test_every_digit_is_its_own_token(tok, text):
    ids = tok.encode(text)
    pieces = [tok.decode([i]) for i in ids]
    for p in pieces:
        assert len(re.findall(r"\d", p)) <= 1, f"multi-digit token {p!r} in {pieces}"
        if re.search(r"\d", p):
            assert p.strip() .isdigit() and len(p.strip()) == 1, f"digit glued to other chars: {p!r}"
    assert tok.decode(ids) == text  # lossless round trip


def test_no_multidigit_tokens_in_vocab(tok):
    vocab = tok.tok.get_vocab()
    bad = [t for t in vocab if len(re.findall(r"[0-9]", tok.decode([vocab[t]]))) > 1]
    assert not bad, bad[:10]


def test_specials_are_atomic(tok):
    for s in SPECIAL:
        assert tok.encode(s) == [tok.special[s]], s
    ids = tok.encode("<q>Find<calc>2+2</calc>4<eos>")
    assert tok.special["<calc>"] in ids and tok.special["</calc>"] in ids


def test_segments_mask_calc_results():
    s = {"question": "Find 12 × 7.", "steps": ["12 × 7 = <calc>12*7</calc>84"], "final_answer": "84", "lang": "en",
         "kind": "solve"}
    segs = segments(s, sft=True)
    assert ("84", 0) in segs  # injected calc result is not a target
    assert ("<calc>12*7</calc>", 1) in segs
    assert segs[1] == ("Find 12 × 7.", 0)  # prompt masked in SFT
    assert all(f == 1 for t, f in segments(s, sft=False) if t != "84")


def test_segment_encoding_matches_inference(tok):
    s = {"question": "Find 25% of 480.", "steps": ["25/100 × 480 = <calc>25*480/100.0</calc>120"],
         "final_answer": "120", "lang": "en", "kind": "solve"}
    ids, mask = tok.encode_segments(segments(s, sft=False))
    assert len(ids) == len(mask)
    i = ids.index(tok.calc_close)
    assert [tok.decode([t]) for t in ids[i + 1:i + 4]] == ["1", "2", "0"]
    assert mask[i + 1:i + 4] == [0, 0, 0]


def test_parse_output_roundtrip():
    s = {"question": "q", "steps": ["a", "b = <calc>1+1</calc>2"], "final_answer": "2", "lang": "en", "kind": "attempt",
         "student_steps": ["x"], "student_answer": "3", "student_correct": False, "first_wrong_step": 1,
         "marks": "0/2", "critique": "Nice try! In step 1, oops.", "hint": "Check."}
    text = plain_text(s)
    cont = text.split("<steps>", 1)[1]
    p = parse_output(cont)
    assert p["steps"] == ["a", "b = 2"] and p["final_answer"] == "2"
    assert p["verdict"] == "wrong" and p["first_wrong_step"] == 1 and p["marks"] == "0/2"
    assert p["feedback"].startswith("Nice try") and p["hint"] == "Check."
