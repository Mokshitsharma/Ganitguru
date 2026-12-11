"""Verifier rewards and GRPO prompt building (pure Python)."""
from ganitguru.rl.data import build, chapter_weights
from ganitguru.rl.reward import grpo_reward, mark_reward, solve_reward

Q = "Evaluate: 3/4 + 5/6"


def test_solve_reward_ordering():
    good = solve_reward("Solution:\n1. 3/4 + 5/6 = 9/12 + 10/12\n2. = 19/12\nFinal answer: 19/12", Q, "19/12")
    lucky = solve_reward("Solution:\n1. 3/4 + 5/6 = 8/10\n2. = 19/12\nFinal answer: 19/12", Q, "19/12")
    wrong = solve_reward("Solution:\n1. 3/4 + 5/6 = 8/10\nFinal answer: 4/5", Q, "19/12")
    empty = solve_reward("I think it is about two", Q, "19/12")
    assert good["total"] > lucky["total"] > wrong["total"] > empty["total"]
    assert good["correct"] == 1 and lucky["steps"] < 0 and empty["format"] == -0.5
    assert solve_reward("Solution:\n1. 19/12 = 1 7/12\nFinal answer: 1 7/12", Q, "19/12")["correct"] == 1


def test_mark_reward():
    r = mark_reward("Verdict: wrong\nFirst wrong step: 1\nFeedback: x\n\nSolution:\n1. a\nFinal answer: 19/12", "wrong", 1)
    assert r["verdict"] == 0.6 and r["first_wrong_step"] == 0.4
    assert mark_reward("Verdict: correct\nFirst wrong step: none\nSolution:\n1. a\nFinal answer: 1", "correct", None)["total"] > 1
    assert mark_reward("Verdict: correct\nFirst wrong step: none", "wrong", 2)["total"] < 0


def test_grpo_reward_batch_columns():
    comps = [[{"role": "assistant", "content": "Solution:\n1. 9/12 + 10/12 = 19/12\nFinal answer: 19/12"}],
             [{"role": "assistant", "content": "Verdict: wrong\nFirst wrong step: 2\nSolution:\n1. a\nFinal answer: 3"}]]
    r = grpo_reward(["p1", "p2"], comps, task=["solve", "mark"], question=[Q, "q"], answer=["19/12", "3"],
                    kind=["auto", "auto"], verdict=["", "wrong"], first_wrong_step=[None, 2])
    assert r[0] > 1 and r[1] > 1


def test_build_prompts_and_weights(tmp_path):
    rows = build(60, {"Patterns in Mathematics": 5.0}, mark_frac=0.3, seed=1)
    assert len(rows) == 60 and {r["task"] for r in rows} == {"solve", "mark"}
    assert all(r["prompt"][-1]["role"] == "user" for r in rows)
    assert all(r["verdict"] in ("correct", "wrong") for r in rows if r["task"] == "mark")
    import json
    p = tmp_path / "rep.json"
    p.write_text(json.dumps({"per_chapter": [{"set": "synthetic", "chapter": "Fractions", "correct": 1, "n": 4}]}))
    assert chapter_weights(p) == {"Fractions": 0.85}
