"""GanitGuru Lens command line.

  python -m ganitguru.lens pages                     # 1  PDFs -> page PNGs
  python -m ganitguru.lens extract [--keys K ...]    # 2  vision LLM -> JSON (cached; re-runs are free)
  python -m ganitguru.lens verify                    # 3-5 verify, write review CSV, indicators, scores
  python -m ganitguru.lens review show|accept|fix|drop|import ...
  python -m ganitguru.lens rerun                     # = verify, after review decisions
  python -m ganitguru.lens reliability               # 7b second extraction pass on 10 random pages
  python -m ganitguru.lens export                    # 8  xlsx, charts, report draft
  python -m ganitguru.lens all                       # 1-5 in one go (stops before export)
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter

from . import OUTPUTS, load_config

WORK = OUTPUTS / "lens_work"


def _dump(name: str, obj) -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / name).write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=str), encoding="utf-8")


def _load(name: str):
    return json.loads((WORK / name).read_text(encoding="utf-8"))


def cmd_pages(a, cfg):
    from .pages import render_all
    m = render_all(cfg)
    print(f"{len(m)} notebook pages:", dict(Counter(e["student"] for e in m)))


def cmd_extract(a, cfg):
    from .extract import extract_all
    from .pages import load_manifest
    m = load_manifest()
    if a.keys:
        m = [e for e in m if e["key"] in a.keys]
    if a.only_missing:
        from .extract import load_extracted
        done = {r["key"] for r in load_extracted("p1") if r["status"] in ("ok", "manual")}
        m = [e for e in m if e["key"] not in done]
    r = extract_all(m, "p1", cfg, progress=lambda s: print(s, flush=True))
    print("status:", dict(Counter(x["status"] for x in r)))


def run_verify(cfg) -> dict:
    from .extract import load_extracted
    from .indicators import accuracy_by_type, all_indicators
    from .review import build_rows, pending, write_csv
    from .scoring import sensitivity
    from .validation import teacher_agreement
    from .verify import flatten, verify_items
    items, pages = flatten(load_extracted("p1"))
    items = verify_items(items)
    rows = build_rows(items, pages, cfg)
    path = write_csv(rows)
    ind = all_indicators(items, pages, cfg)
    sens = sensitivity(ind, cfg)
    ag = teacher_agreement(items)
    _dump("items.json", items)
    _dump("pages.json", pages)
    _dump("indicators.json", ind)
    _dump("scores.json", sens)
    _dump("accuracy_by_type.json", accuracy_by_type(items))
    _dump("teacher_agreement.json", {k: v for k, v in ag.items() if k not in ("items", "disagreements")} |
          {"disagreements": [i["uid"] for i in ag["disagreements"]], "confusion": {f"{m}|{t}": n for (m, t), n in ag["confusion"].items()}})
    print(f"pages: {dict(Counter(p['status'] for p in pages))}; items: {len(items)} "
          f"({dict(Counter(i['model_correct'] for i in items))})")
    print(f"review CSV: {path}  rows: {len(rows)}  pending: {len(pending(rows))}")
    k = ag["kappa"]
    print(f"checker vs teacher: n={ag['n']}  agreement={ag['po'] if ag['po'] is None else round(ag['po'], 3)}  "
          f"kappa={k if k is None else round(k, 3)}")
    for r in sens["per_student"]:
        print(f"  {r['student']}: composite {r['composite']}  (missing: {r['missing_indicators']})")
    print(f"ranking {sens['base_ranking']}; flips under sensitivity: {sens['any_flip']}")
    return {"items": items, "pages": pages, "rows": rows}


def cmd_verify(a, cfg):
    run_verify(cfg)


def cmd_review(a, cfg):
    from .review import CSV_PATH, import_csv, parse_assignments, record
    if a.action == "show":
        import csv
        with CSV_PATH.open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        for r in rows:
            if a.pending and r["review_status"]:
                continue
            print(f"{r['row_id']:<16} {r['page_ref']:<9} #{r['item_id']:<8} {r['item_type']:<12} "
                  f"teacher={r['teacher_mark']:<10} checker={r['model_correct']:<13} status={r['review_status'] or '-'}")
            print(f"    flags: {r['flag_reasons']}")
            print(f"    answer: {r['final_answer']!r}  expected: {r['expected']!r}  steps: {r['student_steps'][:150]!r}")
        print(f"{len(rows)} rows")
        return
    if a.action == "import":
        n = import_csv()
        print(f"imported {n} decisions from {CSV_PATH}")
    else:
        if not a.row_id:
            sys.exit("give a row_id (see `review show`)")
        fields = parse_assignments(a.assign) if a.action == "fix" else None
        if a.action == "fix" and not fields:
            sys.exit("fix needs field=value pairs, e.g. final_answer=84 teacher_mark=tick")
        for rid in a.row_id.split(","):
            print(rid, record(rid.strip(), a.action, fields, a.note or ""))
    if not a.no_rerun:
        run_verify(cfg)


def cmd_reliability(a, cfg):
    from .extract import extract_all, load_extracted
    from .pages import load_manifest
    from .validation import pick_pages, reliability
    p1 = {r["key"]: r for r in load_extracted("p1") if r["status"] == "ok"}
    keys = pick_pages(list(p1), cfg["extraction"]["reliability_pages"], cfg["extraction"]["reliability_seed"])
    m = [e for e in load_manifest() if e["key"] in keys]
    extract_all(m, "p2", cfg, progress=lambda s: print(s, flush=True))
    p2 = {r["key"]: r for r in load_extracted("p2") if r["key"] in keys}
    rel = reliability(p1, p2)
    _dump("reliability.json", rel)
    for f in rel["fields"]:
        print(f"  {f['field']:<45} {f['agree']}/{f['n']}  {'' if f['agreement'] is None else round(f['agreement'], 3)}")


def cmd_export(a, cfg):
    from .export import export_all
    rows = _load("items.json")
    from .review import CSV_PATH
    import csv
    with CSV_PATH.open(encoding="utf-8-sig") as f:
        pend = [r for r in csv.DictReader(f) if not r["review_status"]]
    if pend and not a.force:
        sys.exit(f"{len(pend)} review rows have no decision yet. Review them (python -m ganitguru.lens review show "
                 f"--pending) or pass --force to export anyway (the report will say the review was incomplete).")
    paths = export_all(cfg, review_pending=len(pend))
    for p in paths:
        print("wrote", p)
    del rows


def cmd_all(a, cfg):
    cmd_pages(a, cfg)
    a.keys, a.only_missing = None, True
    cmd_extract(a, cfg)
    run_verify(cfg)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m ganitguru.lens", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("pages")
    e = sub.add_parser("extract")
    e.add_argument("--keys", nargs="*")
    e.add_argument("--only-missing", action="store_true", help="skip pages already extracted ok")
    sub.add_parser("verify")
    sub.add_parser("rerun")
    r = sub.add_parser("review")
    r.add_argument("action", choices=["show", "accept", "fix", "drop", "import"])
    r.add_argument("row_id", nargs="?", help="row_id from the CSV; several separated by commas (accept/drop)")
    r.add_argument("assign", nargs="*", help="field=value pairs for fix")
    r.add_argument("--note", default="")
    r.add_argument("--pending", action="store_true")
    r.add_argument("--no-rerun", action="store_true", help="record only; do not re-run steps 3-5")
    sub.add_parser("reliability")
    x = sub.add_parser("export")
    x.add_argument("--force", action="store_true")
    sub.add_parser("all")
    a = ap.parse_args(argv)
    cfg = load_config()
    {"pages": cmd_pages, "extract": cmd_extract, "verify": cmd_verify, "rerun": cmd_verify, "review": cmd_review,
     "reliability": cmd_reliability, "export": cmd_export, "all": cmd_all}[a.cmd](a, cfg)


if __name__ == "__main__":
    main()
