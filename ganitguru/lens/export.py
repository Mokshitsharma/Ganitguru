"""Step 8: outputs/gradepulse_indicators.xlsx, outputs/charts/*.png, outputs/report_draft.md."""
from __future__ import annotations

import json
from pathlib import Path

from . import OUTPUTS

WORK = OUTPUTS / "lens_work"
CHARTS = OUTPUTS / "charts"
XLSX = OUTPUTS / "gradepulse_indicators.xlsx"
# validated categorical slots 1-2 (dataviz reference palette, light surface): colour follows the student
STUDENT_COLORS = ["#2a78d6", "#eb6834"]
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#5f5e5a", "#e4e3df", "#fcfcfb"


def _load(name):
    return json.loads((WORK / name).read_text(encoding="utf-8"))


def _j(v):
    if isinstance(v, list):
        return " | ".join(str(x) for x in v)
    if isinstance(v, dict):
        return json.dumps(v, ensure_ascii=False)
    return v


ITEM_COLS = ["uid", "student", "page_ref", "page_no", "scan", "side", "image", "date", "section", "item_id",
             "item_type", "context", "question_text", "student_steps", "final_answer", "num_steps_shown", "attempted",
             "strike_count", "crossed_out", "alternative_method", "alternative_text", "left_blank_or_question_mark",
             "teacher_mark", "teacher_correction_text", "model_correct", "expected", "check_kind", "check_detail",
             "first_wrong_step", "error_type", "error_reason", "notation_flag", "def_term", "def_score", "def_reason",
             "language_notes", "hindi_gloss", "spelling_errors", "words", "legibility", "confidence", "extracted_by",
             "review_status", "reviewer_note"]


# ------------------------------------------------------------------ charts
def _style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def charts(ind: list[dict], acc_type: list[dict], items: list[dict]) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    from .checker import ERROR_TYPES
    from .scoring import COMPONENTS
    CHARTS.mkdir(parents=True, exist_ok=True)
    students = sorted({r["student"] for r in ind})
    col = {s: STUDENT_COLORS[i % 2] for i, s in enumerate(students)}
    out = []
    names = {"accuracy": "Accuracy", "conceptual": "Conceptual", "process": "Process", "flexibility": "Flexibility",
             "self_correction": "Self-correction", "completion": "Completion", "presentation": "Presentation"}
    sc = {s: {r["key"]: r["score_0_100"] for r in ind if r["student"] == s} for s in students}

    # radar per student, plus both together
    ang = np.linspace(0, 2 * np.pi, len(COMPONENTS), endpoint=False).tolist()
    for group in [[s] for s in students] + ([students] if len(students) > 1 else []):
        fig, ax = plt.subplots(figsize=(5.6, 5.6), subplot_kw={"polar": True}, facecolor=SURFACE)
        ax.set_facecolor(SURFACE)
        for s in group:
            vals = [sc[s].get(k) for k in COMPONENTS]
            v = [0 if x is None else x for x in vals]
            ax.plot(ang + ang[:1], v + v[:1], color=col[s], linewidth=2, label=f"Student {s}")
            ax.fill(ang + ang[:1], v + v[:1], color=col[s], alpha=0.12)
            ax.scatter(ang, v, color=col[s], s=28, zorder=3, edgecolors=SURFACE, linewidths=1.5)
        labels = [names[k] + ("\n(n/a)" if any(sc[s].get(k) is None for s in group) else "") for k in COMPONENTS]
        ax.set_xticks(ang, labels, color=INK, fontsize=9)
        ax.set_ylim(0, 100)
        ax.set_yticks([25, 50, 75, 100], ["25", "50", "75", "100"], color=MUTED, fontsize=7)
        ax.grid(color=GRID)
        ax.spines["polar"].set_color(GRID)
        title = f"Indicator scores (0-100): student {group[0]}" if len(group) == 1 else "Indicator scores (0-100): both students"
        ax.set_title(title, color=INK, fontsize=11, pad=18)
        if len(group) > 1:
            ax.legend(loc="upper right", bbox_to_anchor=(1.25, 1.12), frameon=False, fontsize=9)
        p = CHARTS / (f"radar_{group[0]}.png" if len(group) == 1 else "radar_both.png")
        fig.tight_layout()
        fig.savefig(p, dpi=160, facecolor=SURFACE)
        plt.close(fig)
        out.append(p)

    # error types: counts per student (horizontal grouped bars, direct value labels)
    fig, ax = plt.subplots(figsize=(7, 3.8), facecolor=SURFACE)
    _style(ax)
    y = np.arange(len(ERROR_TYPES))
    h = 0.8 / max(len(students), 1)
    for i, s in enumerate(students):
        cnt = [sum(1 for it in items if it["student"] == s and it["model_correct"] == "false" and it["error_type"] == e)
               for e in ERROR_TYPES]
        bars = ax.barh(y + (i - (len(students) - 1) / 2) * h, cnt, height=h - 0.04, color=col[s], label=f"Student {s}")
        for b, c in zip(bars, cnt):
            if c:
                ax.text(b.get_width() + 0.08, b.get_y() + b.get_height() / 2, str(c), va="center", fontsize=8, color=INK)
    ax.set_yticks(y, [e.replace("_", " ") for e in ERROR_TYPES], color=INK)
    ax.invert_yaxis()
    ax.set_xlabel("wrong items (count)", color=MUTED, fontsize=9)
    ax.xaxis.get_major_locator().set_params(integer=True)
    ax.set_title("Error types among wrong items", color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    p = CHARTS / "error_types.png"
    fig.savefig(p, dpi=160, facecolor=SURFACE)
    plt.close(fig)
    out.append(p)

    # accuracy by item type
    types = sorted({r["item_type"] for r in acc_type})
    fig, ax = plt.subplots(figsize=(7, 0.6 * len(types) + 1.6), facecolor=SURFACE)
    _style(ax)
    y = np.arange(len(types))
    for i, s in enumerate(students):
        vals, ns = [], []
        for t in types:
            r = next((r for r in acc_type if r["student"] == s and r["item_type"] == t), None)
            vals.append(100 * r["accuracy"] if r else 0)
            ns.append(f"{r['correct']}/{r['checkable']}" if r else "none")
        bars = ax.barh(y + (i - (len(students) - 1) / 2) * h, vals, height=h - 0.04, color=col[s], label=f"Student {s}")
        for b, n in zip(bars, ns):
            ax.text(b.get_width() + 1, b.get_y() + b.get_height() / 2, n, va="center", fontsize=8, color=INK)
    ax.set_yticks(y, [t.replace("_", " ") for t in types], color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 112)
    ax.set_xlabel("accuracy on checkable attempted items (%); label = correct/checkable", color=MUTED, fontsize=9)
    ax.set_title("Accuracy by item type", color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    p = CHARTS / "accuracy_by_item_type.png"
    fig.savefig(p, dpi=160, facecolor=SURFACE)
    plt.close(fig)
    out.append(p)
    return out


# ------------------------------------------------------------------ workbook
def method_rows(cfg: dict) -> list[dict]:
    w = cfg["weights"]
    t = cfg["indicators"]["process_target_steps"]
    indep = set(cfg["indicators"]["chapter_independent"])
    rows = [
        ("accuracy", "Accuracy", "correct / attempted, checkable exercise items only (checker verdict true/false)", "x 100"),
        ("conceptual", "Conceptual accuracy", "mean definition rubric score (0-2) vs data/gradepulse/definitions_ncert.yaml", "x 50"),
        ("process", "Process transparency", "mean steps shown per attempted computation item", f"min(mean / {t}, 1) x 100"),
        ("flexibility", "Strategic flexibility", "share of attempted items with an alternative / 'other way' method", "x 100"),
        ("self_correction", "Self-correction rate", "checkable items with strikethroughs that end correct / checkable items with strikethroughs", "x 100"),
        ("completion", "Completion", "attempted / exercise items present (notes excluded)", "x 100"),
        ("presentation", "Presentation", "mean of [(legibility-1)/4, dated headings, numbering consistency]", "x 100"),
        ("error profile", "Error profile", "share of each error type among wrong items: " + ", ".join(
            ["conceptual", "procedural", "calculation", "place_value_notation", "transcription", "incomplete"]), "not scored"),
        ("language", "Language", "Hindi gloss rate = items with Devanagari gloss / items; spelling = 100 x misspelt words / words written", "not scored"),
    ]
    return [{"key": k, "indicator": n, "definition / formula": f, "to 0-100": s, "weight": w.get(k, ""),
             "chapter-independent (used for cross-student claims)": ("yes" if k in indep or k == "language" else "no")}
            for k, n, f, s in rows] + [
        {"key": "composite", "indicator": "Composite (0-100)",
         "definition / formula": "sum(weight x score) / sum(weights of indicators that have a value)",
         "to 0-100": "", "weight": sum(w.values()), "chapter-independent (used for cross-student claims)": "no"},
        {"key": "sensitivity", "indicator": "Sensitivity", "definition / formula":
         f"rankings under equal weights and each weight +/-{cfg['sensitivity']['delta']} points (renormalised to 100)",
         "to 0-100": "", "weight": "", "chapter-independent (used for cross-student claims)": ""},
        {"key": "error types", "indicator": "Error-type rules", "definition / formula":
         "procedural = answer equals a wrong-procedure value (left-to-right, brackets ignored, truncation, bad expansion); "
         "conceptual = sign error, wrong comparison, rounded to wrong place, face for place value; place_value_notation = "
         "right digits off by a power of ten, wrong comma grouping, number name/numeral mismatch; transcription = "
         "digits swapped, question copied wrongly, last step right but answer written differently; incomplete = no "
         "answer readable; calculation = any other wrong value. Reviewer can override.", "to 0-100": "", "weight": "",
         "chapter-independent (used for cross-student claims)": ""},
    ]


def workbook(cfg: dict, items, pages, ind, scores, agree, rel) -> Path:
    import pandas as pd
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    OUTPUTS.mkdir(parents=True, exist_ok=True)
    it_df = pd.DataFrame([{c: _j(i.get(c)) for c in ITEM_COLS} for i in items])
    ind_df = pd.DataFrame([{k: _j(v) for k, v in r.items() if k != "evidence_uids"} for r in ind])
    err = [{"uid": i["uid"], "student": i["student"], "page": i["page_ref"], "item_id": i["item_id"],
            "item_type": i["item_type"], "question": i.get("question_text"),
            "what was written": " | ".join(i["student_steps"]) + (f"  => {i['final_answer']}" if i.get("final_answer") else ""),
            "correct answer": i.get("expected"), "first wrong step": i.get("first_wrong_step"),
            "error type": i.get("error_type"), "reason": i.get("error_reason"), "teacher mark": i["teacher_mark"]}
           for i in items if i["model_correct"] == "false"]
    with pd.ExcelWriter(XLSX, engine="openpyxl") as xw:
        it_df.to_excel(xw, "Items", index=False)
        ind_df.to_excel(xw, "Indicators", index=False)
        pd.DataFrame(scores["per_student"]).to_excel(xw, "Scores", index=False)
        r0 = len(scores["per_student"]) + 3
        pd.DataFrame([{"note": f"Base ranking: {scores['base_ranking']}. Ranking flips in any scenario: "
                               f"{'YES' if scores['any_flip'] else 'no'}."}]).to_excel(xw, "Scores", index=False, startrow=r0)
        pd.DataFrame(scores["scenarios"]).to_excel(xw, "Scores", index=False, startrow=r0 + 3)
        summ = [{"measure": "items with teacher mark (tick/cross/correction)", "value": agree["n_teacher_marked"]},
                {"measure": "... of which checker could not check", "value": agree["n_teacher_marked_not_checkable"]},
                {"measure": "items with both (n)", "value": agree["n"]},
                {"measure": "% agreement", "value": None if agree["po"] is None else round(100 * agree["po"], 1)},
                {"measure": "chance agreement pe", "value": None if agree["pe"] is None else round(agree["pe"], 3)},
                {"measure": "Cohen's kappa", "value": "undefined (pe = 1)" if agree["kappa"] is None and agree["n"]
                 else (None if agree["kappa"] is None else round(agree["kappa"], 3))}]
        for s, k in agree["per_student"].items():
            summ.append({"measure": f"kappa, student {s} (n={k['n']})",
                         "value": None if k["kappa"] is None else round(k["kappa"], 3)})
        pd.DataFrame(summ).to_excel(xw, "Validation", index=False)
        conf = agree["confusion"]
        cdf = pd.DataFrame({"checker \\ teacher": ["checker: right", "checker: wrong"],
                            "teacher: right (tick)": [conf.get("right|right", 0), conf.get("wrong|right", 0)],
                            "teacher: wrong (cross/correction)": [conf.get("right|wrong", 0), conf.get("wrong|wrong", 0)]})
        cdf.to_excel(xw, "Validation", index=False, startrow=len(summ) + 3)
        r = len(summ) + 8
        pd.DataFrame([{"disagreement (uid)": u} for u in agree["disagreements"]] or [{"disagreement (uid)": "none"}]) \
            .to_excel(xw, "Validation", index=False, startcol=5)
        if rel:
            pd.DataFrame([{"note": f"Extraction reliability: second independent pass on {rel['n_pages']} random pages"
                                   + (f"; pass 2 failed on {', '.join(rel['failed_pages'])}" if rel["failed_pages"] else "")}]
                         ).to_excel(xw, "Validation", index=False, startrow=r)
            pd.DataFrame(rel["fields"]).to_excel(xw, "Validation", index=False, startrow=r + 3)
            pd.DataFrame(rel["pages"]).to_excel(xw, "Validation", index=False, startrow=r + 5 + len(rel["fields"]))
        else:
            pd.DataFrame([{"note": "Extraction reliability pass not run yet (python -m ganitguru.lens reliability)"}]
                         ).to_excel(xw, "Validation", index=False, startrow=r)
        pd.DataFrame(err or [{"uid": "no wrong items"}]).to_excel(xw, "Errors", index=False)
        pd.DataFrame(method_rows(cfg)).to_excel(xw, "Method", index=False)
        pd.DataFrame(pages).to_excel(xw, "Method", index=False, startrow=len(method_rows(cfg)) + 3)
        for ws in xw.book.worksheets:
            ws.freeze_panes = "A2"
            for c in ws[1]:
                c.font = Font(bold=True, color="FFFFFF")
                c.fill = PatternFill("solid", fgColor="2A78D6")
            for idx, column in enumerate(ws.columns, 1):
                width = max((len(str(c.value)) for c in column if c.value is not None), default=8)
                ws.column_dimensions[get_column_letter(idx)].width = min(max(10, width + 2), 60)
                for c in column:
                    c.alignment = Alignment(wrap_text=True, vertical="top")
    return XLSX


def export_all(cfg: dict, review_pending: int = 0) -> list[Path]:
    from .report import write_report
    items, pages, ind = _load("items.json"), _load("pages.json"), _load("indicators.json")
    scores, acc = _load("scores.json"), _load("accuracy_by_type.json")
    agree = _load("teacher_agreement.json")
    rel = _load("reliability.json") if (WORK / "reliability.json").exists() else None
    from .validation import teacher_agreement
    full = teacher_agreement(items)
    agree["confusion"] = {f"{m}|{t}": n for (m, t), n in full["confusion"].items()}
    paths = charts(ind, acc, items)
    paths.append(workbook(cfg, items, pages, ind, scores, agree, rel))
    paths.append(write_report(cfg, items, pages, ind, scores, agree, rel, review_pending))
    return paths
