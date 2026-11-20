"""CLI: uv run python -m renardo_loop_agent.evaluation --models <ids> --cases N --repeats R
--judge <id> [--smoke] [--no-judge] [--budget USD]

This calls real LLMs and costs money (estimated cost and the budget are printed). --smoke runs 2
cases x 1 repeat with one model (the default, CHAT_MODEL; --models is ignored) and writes its
report next to the results, not to docs/.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import renardo_loop_agent  # noqa: F401  # Loads .env first (API key, JUDGE_MODEL, EVAL_MAX_COST_USD)
from renardo_loop_agent.core import llm, settings
from renardo_loop_agent.core.llm import LLMConfigError
from renardo_loop_agent.evaluation import preflight, report, runner
from renardo_loop_agent.evaluation.cases import DEFAULT_CASES_PATH, load_cases

PREFLIGHT_FAILED = 2  # Exit code: a model is blocked / not found, nothing was run
SMOKE_CASES = 2
SMOKE_REPEATS = 1


def judge_default() -> str:
    """JUDGE_MODEL (env / .env) or settings.DEFAULT_JUDGE_MODEL (same as judge.judge_model_name,
    without importing DeepEval, so --no-judge works without it)."""
    return os.getenv("JUDGE_MODEL", "").strip() or settings.DEFAULT_JUDGE_MODEL


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the co-composer agent (real LLM calls, costs money).")
    parser.add_argument("--models", nargs="+", default=None, help="OpenRouter model ids (default: CHAT_MODEL)")
    parser.add_argument("--cases", type=int, default=None, metavar="N", help="first N cases (default: all)")
    parser.add_argument("--repeats", type=int, default=runner.DEFAULT_REPEATS, metavar="R", help="runs per case (diversity)")
    parser.add_argument("--judge", default=None, metavar="ID", help=f"judge model (default: JUDGE_MODEL or {settings.DEFAULT_JUDGE_MODEL})")
    parser.add_argument("--no-judge", action="store_true", help="deterministic metrics only (no DeepEval)")
    parser.add_argument("--budget", type=float, default=None, metavar="USD", help="evaluation budget (default: EVAL_MAX_COST_USD or 3.00)")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help=f"quick check: the default model, {SMOKE_CASES} cases x {SMOKE_REPEATS} repeat",
    )
    parser.add_argument("--cases-file", type=Path, default=DEFAULT_CASES_PATH)
    parser.add_argument("--out", type=Path, default=runner.DEFAULT_OUT_DIR, help="results folder (default: outputs/eval)")
    parser.add_argument("--report", type=Path, default=report.DEFAULT_REPORT_PATH, help="report file (default: docs/evaluation_report.md)")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)
    if args.smoke:
        args.cases = SMOKE_CASES if args.cases is None else min(args.cases, SMOKE_CASES)
        args.repeats = SMOKE_REPEATS
        args.models = None  # One model: the default (resolved in main, after .env is loaded)
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    if args.cases is not None and args.cases < 1:
        parser.error("--cases must be at least 1")
    if args.budget is not None and args.budget < 0:
        parser.error("--budget must not be negative")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)
    try:
        llm.get_settings()  # Fail early without an API key
    except LLMConfigError as exc:
        print(exc, file=sys.stderr)
        return 1
    models = args.models or [llm.default_chat_model()]  # Smoke: always just the default
    cases = load_cases(args.cases_file, args.cases)
    judge = None if args.no_judge else (args.judge or judge_default())
    budget = runner.EvalBudget(runner.eval_budget_usd() if args.budget is None else args.budget)
    print(
        f"Evaluating {len(models)} model(s) x {len(cases)} case(s) x {args.repeats} repeat(s); "
        f"judge: {judge or 'off'}; budget ${budget.limit_usd:.2f}"
    )
    problems = preflight.check_models(models, judge, budget)  # One tiny request per model first
    if problems:
        print(preflight.problem_text(problems), file=sys.stderr)
        return PREFLIGHT_FAILED
    results, run_dir = runner.run_eval(models, cases, args.repeats, budget, judge, args.out)
    meta = {
        "models": models,
        "cases": len(cases),
        "case_kinds": dict(Counter(case.kind for case in cases)),
        "languages": sorted({case.language for case in cases}),
        "repeats": args.repeats,
        "judge": judge,
        "budget_usd": budget.limit_usd,
        "spent_usd": budget.spent_usd,
        "results_path": str(run_dir / "results.jsonl"),
        "smoke": args.smoke,
    }
    target = run_dir / "report.md" if args.smoke else args.report
    path = report.write_report(results, meta, target)
    print(f"Spent ${budget.spent_usd:.4f} of ${budget.limit_usd:.2f}. Report: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
