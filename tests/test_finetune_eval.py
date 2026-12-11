"""Fine-tune data format, completion parser, eval sets and the model-comparison harness (no GPU needed)."""
import json

from ganitguru.eval.model_eval import Reply, compare_table, run
from ganitguru.eval.sets import load_all, load_frozen, load_ncert, load_synthetic, score
from ganitguru.finetune.format import parse_completion, to_messages
from ganitguru.finetune.prepare import generate_rows, write


def test_eval_sets_load():
    assert len(load_frozen()) == 225 and len(load_ncert()) == 41
    syn = load_synthetic(per_chapter=2, seed=1)
    assert syn and all(r["set"] == "synthetic" and r["answer"] for r in syn)
    assert load_synthetic(per_chapter=2, seed=1) == syn  # deterministic


def test_score_kinds():
    assert score("19/12", "19/12", "auto") and score("1 7/12", "19/12", "auto")
    assert score("x = 4", "x = 4", "solution") and score("4", "x = 4", "solution")
    assert score("320, 360 and 400", "320, 360, 400", "set") and not score("320, 360", "320, 360, 400", "set")
    assert score("The angle is 60°", "60", "num") and not score("", "60", "num")
    assert score("Yes", "yes", "bool")


def test_messages_and_parser_round_trip():
    rows = generate_rows(40, attempt_frac=0.5, hi_frac=0.0, seed=2)
    assert len(rows) == 40 and {r["kind"] for r in rows} == {"solve", "attempt"}
    for r in rows:
        m = to_messages(r)
        assert [x["role"] for x in m] == ["system", "user", "assistant"] and "<calc>" not in m[2]["content"]
        p = parse_completion(m[2]["content"])
        assert p["well_formed"] and score(p["final_answer"], r["final_answer"], "auto")
        if r["kind"] == "attempt":
            assert p["verdict"] == ("correct" if r["student_correct"] else "wrong")
            assert p["first_wrong_step"] == r["first_wrong_step"]


def test_parser_tolerates_other_styles():
    assert parse_completion("1. 2+2 = 4\nFinal Answer: $4$.")["final_answer"] == "4"
    assert parse_completion("Answer: \\boxed{19/12}")["final_answer"] == "19/12"
    assert not parse_completion("no idea")["well_formed"]


def test_prepare_writes_split(tmp_path):
    stats = write(generate_rows(50, seed=3), tmp_path, val_frac=0.2, seed=3)
    assert stats["train"] + stats["val"] == 50
    rec = json.loads((tmp_path / "train.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert set(rec) == {"messages", "meta"}


class Fake:
    name = "fake"

    def __init__(self, answers):
        self.answers = answers

    def solve(self, question, lang="en"):
        a = self.answers.get(question, "0")
        if a == "boom":
            raise RuntimeError("down")
        return Reply(f"Solution:\n1. work\nFinal answer: {a}", 0.1, 10, 20)


def test_run_and_compare(tmp_path):
    rows = load_all(1, 0, ("ncert",))[:6]
    right = {r["question"]: r["answer"] for r in rows[:3]}
    right[rows[3]["question"]] = "boom"
    rep = run(Fake(right), rows, price_in=1.0, price_out=2.0, log_every=0)
    assert rep["accuracy"]["ncert"] == {"correct": 3, "n": 5, "acc": 0.6} and rep["errors"] == 1
    assert rep["well_formed"] == 1.0 and rep["output_tokens_per_s"] == 200.0
    assert rep["cost_per_1k_questions_usd"] == round((10 * 1 + 20 * 2) / 1e6 * 1000, 4)
    p = tmp_path / "fake.json"
    p.write_text(json.dumps(rep), encoding="utf-8")
    t = compare_table([p])
    assert "| fake | 60.0% (5) |" in t
