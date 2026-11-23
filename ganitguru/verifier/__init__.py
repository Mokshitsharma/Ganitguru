"""Exact checker: the source of truth for correctness in both engines."""
from .check import CheckReport, check_calc_spans, check_sample, strip_calc, verify_answer
from .compare import CompareResult, answers_equal, compare
from .parse import Parsed, ground_truth, parse_question
from .safe_eval import CalcError, calc, safe_eval, to_sympy
from .solvers import SOLVERS, Answer, solve
from .steps import StepCheck, check_steps

__all__ = [
    "Answer", "CalcError", "CheckReport", "CompareResult", "Parsed", "SOLVERS", "answers_equal", "calc",
    "check_calc_spans", "check_sample", "compare", "ground_truth", "parse_question", "safe_eval", "solve",
    "strip_calc", "to_sympy", "verify_answer", "check_steps", "StepCheck",
]
