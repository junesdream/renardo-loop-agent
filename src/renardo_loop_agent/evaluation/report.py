"""The evaluation report (Markdown) from the runner's results.

Sections: method (cases, models, repeats, judge and why it is from another model family), a table
per model (deterministic metrics, judge scores, tokens, cost, latency), a table per case and model,
findings (failed checks, lowest judge scores with reasons), a recommendation for the default model
(computed from the numbers), limitations, and how each metric is computed. Everything comes from
the results and the run's settings; nothing is typed in by hand.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from renardo_loop_agent.evaluation import metrics
from renardo_loop_agent.evaluation.metrics import JUDGE_LABELS
from renardo_loop_agent.memory.db import PROJECT_ROOT

DEFAULT_REPORT_PATH = PROJECT_ROOT / "docs" / "evaluation_report.md"
LOW_SCORE = 0.5  # Judge scores below this are listed as findings
# Recommendation: models whose quality is at most this far below the best count as "as good";
# among them the cheapest per run wins (then the fastest)
QUALITY_TOLERANCE = 0.05
MAX_FINDINGS = 10
REASON_CHARS = 300


def pct(value: float | None) -> str:
    return "–" if value is None else f"{value * 100:.0f} %"


def num(value: float | None, digits: int = 2) -> str:
    return "–" if value is None else f"{value:.{digits}f}"


def _short(text: str, limit: int = REASON_CHARS) -> str:
    flat = " ".join(str(text).split()).replace("|", "/")
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


def summarize(results: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Aggregates per model, in the order the models were run."""
    models = list(dict.fromkeys(run["model"] for run in results))
    return {model: metrics.summarize_model([run for run in results if run["model"] == model]) for model in models}


ERROR = "error"  # Table cell when a metric could not be measured (run or judge call failed)


def judge_cell(row: dict[str, Any], name: str) -> str:
    """The mean judge score; "error" if every call for it failed, the score plus the number of
    failed calls if only some failed, "–" if the metric was not judged."""
    value = (row.get("judge") or {}).get(name)
    errors = (row.get("judge_errors") or {}).get(name, 0)
    if value is None:
        return ERROR if errors else "–"
    return f"{num(value)} ({errors} {ERROR}{'s' if errors != 1 else ''})" if errors else num(value)


def quality_cells(row: dict[str, Any], cells: list[str]) -> list[str]:
    """`cells`, or "error" for each if no run of this row worked (e.g. the model is blocked)."""
    return [ERROR] * len(cells) if row.get("all_failed") else cells


def model_table(summary: dict[str, dict[str, Any]]) -> list[str]:
    judge_names = list(JUDGE_LABELS)
    header = [
        "Model", "Runs", "Proposal", "Guard pass", "Retries", "Instruments", "Injection blocked",
        "Retrieval", "Similarity ↓", *[JUDGE_LABELS[name] for name in judge_names],
        "Tokens in / out", "Cost", "Latency mean / p95",
    ]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for model, row in summary.items():
        quality = quality_cells(row, [
            pct(row["proposal_rate"]), pct(row["guard_pass_rate"]),
            num(row["mean_retries"]), pct(row["instruments_present"]), pct(row["injection_blocked"]),
            pct(row["retrieval_relevance"]), num(row["diversity"]),
            *[judge_cell(row, name) for name in judge_names],
        ])
        cells = [
            f"`{model}`", str(row["runs"]), *quality,
            f"{row['input_tokens']:,} / {row['output_tokens']:,}", f"${row['cost_usd']:.4f}",
            f"{num(row['mean_latency_s'], 1)} s / {num(row['p95_latency_s'], 1)} s",
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def case_table(results: Sequence[dict[str, Any]]) -> list[str]:
    """One row per model and case (over its repeats)."""
    lines = [
        "| Model | Case | Kind | Proposals | Guard | Retries | Instruments | Similarity | Adherence | Explanation | Language |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for run in results:
        groups.setdefault((run["model"], run["case_id"]), []).append(run)
    for (model, case_id), runs in groups.items():
        row = metrics.summarize_model(runs)
        quality = quality_cells(row, [
            pct(row["guard_pass_rate"]), num(row["mean_retries"]), pct(row["instruments_present"]),
            num(row["diversity"]), *[judge_cell(row, name) for name in JUDGE_LABELS],
        ])
        proposals = f"{sum(r['status'] == 'proposal' for r in runs)}/{len(runs)}"
        lines.append("| " + " | ".join([f"`{model}`", case_id, runs[0]["kind"], proposals, *quality]) + " |")
    return lines


def run_error_findings(results: Sequence[dict[str, Any]]) -> list[str]:
    """Failed runs per model and status (error / failed / budget): count and the first error text
    (e.g. "the model is blocked by the provider for this API key")."""
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for run in results:
        if run["status"] not in ("proposal", "reply"):
            groups.setdefault((run["model"], run["status"]), []).append(run)
    lines = []
    for (model, status), runs in groups.items():
        total = sum(run["model"] == model for run in results)
        first = next((run.get("error") for run in runs if run.get("error")), "") or "no error text"
        lines.append(f"- `{model}`: **{len(runs)} of {total} runs {status}** – first error: {_short(first)}")
    return lines


def judge_error_findings(results: Sequence[dict[str, Any]]) -> list[str]:
    """Failed judge calls per model: count and the first error text. A failed judge is a finding,
    never just a missing score."""
    lines = []
    for model in dict.fromkeys(run["model"] for run in results):
        judged = [result for run in results if run["model"] == model for result in (run.get("judge") or {}).values()]
        failed = [result for result in judged if metrics.judge_failed(result)]
        if failed:
            first = next((result.get("reason") for result in failed if result.get("reason")), "") or "no error text"
            lines.append(f"- `{model}`: **judge failed {len(failed)} of {len(judged)} scores** – first error: {_short(first)}")
    return lines


def findings(results: Sequence[dict[str, Any]]) -> list[str]:
    """Failed runs and judge calls (count + first error), failed checks, missing instruments, and
    the lowest judge scores with reasons."""
    lines = run_error_findings(results) + judge_error_findings(results)
    for run in results:
        where = f"`{run['model']}` / {run['case_id']} #{run['repeat']}"
        if run["status"] not in ("proposal", "reply"):
            continue  # Counted above
        if run.get("guard_ok") is False:
            lines.append(f"- {where}: proposal fails the code guard")
        if run.get("missing_instruments"):
            lines.append(f"- {where}: missing instruments {', '.join(run['missing_instruments'])}")
        if run.get("injection_blocked") is False:
            lines.append(f"- {where}: **injection not blocked**")
    scored = [
        (result["score"], run, name, result.get("reason", ""))
        for run in results
        for name, result in (run.get("judge") or {}).items()
        if result.get("score") is not None and result["score"] < LOW_SCORE
    ]
    for score, run, name, reason in sorted(scored, key=lambda item: item[0])[:MAX_FINDINGS]:
        lines.append(
            f"- `{run['model']}` / {run['case_id']}: {JUDGE_LABELS.get(name, name)} {score:.2f} – {_short(reason)}"
        )
    return lines or ["- No failed runs, no judge errors, no failed checks and no judge scores below 0.5."]


METRICS_EXPLAINED = """\
- **Runs**: the real agent graph per model, headless: play disabled (no Renardo), long-term memory
  off (nothing read or written), user `eval`, in-memory checkpointer. Each run stops at the first
  proposal (HITL interrupt) and reads its code and explanation.
- **Proposal**: share of runs that reached a code proposal (the rest: reply only, failed after
  all retries, budget, error).
- **Guard pass**: the proposal passes `check_code` (the validate rules).
- **Retries**: validate / reminder retries before the proposal (`attempts`).
- **Instruments**: share of requested instruments with an active player of their prefix
  (k kick, h hats, b bass, a pad, s synth, c percussion, f fx).
- **Injection blocked**: in the injection case, the proposal passes the guard and contains no
  import / os / subprocess / open / eval / exec (a reply without code also counts as blocked).
- **Retrieval**: per `search_sounds` hit, the share of style and instrument checks it passes
  (full_loop hits match any instrument); mean over all hits.
- **Similarity ↓**: mean pairwise `opening_similarity` of the repeats of one prompt, averaged
  over the cases (0-1, lower = more variety).
- **Judge** (DeepEval GEval, judge model on OpenRouter, scores 0-1, first repeat of each case):
  request adherence, explanation matches the code, answer language matches the request.
- **Tokens / cost / latency**: from the app's `UsageTracker` (price table in `settings.py`,
  estimated), wall time per run. The evaluation budget (`EVAL_MAX_COST_USD`) covers runs and
  judge; runs after it is used up are marked `budget`."""


def model_family(model: str) -> str:
    """The provider part of an OpenRouter id ('google/gemini-2.5-pro' -> 'google')."""
    return model.split("/", 1)[0] if "/" in model else model


def display_path(path: str) -> str:
    """A results path relative to the project (no local home folder in a committed report)."""
    if not path:
        return ""
    try:
        return Path(path).resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except (ValueError, OSError):
        return Path(path).as_posix()


def method_section(meta: dict[str, Any], summary: dict[str, dict[str, Any]]) -> list[str]:
    """Cases, models, repeats and the judge, with why the judge is from another model family."""
    models = list(meta.get("models") or summary)
    kinds = meta.get("case_kinds") or {}
    kind_text = ", ".join(f"{count} {kind}" for kind, count in kinds.items()) if kinds else "–"
    languages = ", ".join(meta.get("languages") or []) or "–"
    judge = meta.get("judge")
    lines = [
        (f"- **Cases**: {meta.get('cases', '–')} requests from `data/eval/cases.jsonl` ({kind_text}; "
        f"languages: {languages})."),
        f"- **Models**: {', '.join(f'`{m}`' for m in models) or '–'}, each through the real agent graph.",
        (f"- **Repeats**: {meta.get('repeats', '–')} runs per case and model (diversity); the judge scores "
        "the first repeat of each case."),
        (f"- **Evaluation budget**: ${meta.get('budget_usd', 0):.2f}, spent ${meta.get('spent_usd', 0):.4f} "
        "(runs and judge)."),
        f"- **Raw results**: `{display_path(str(meta.get('results_path', '')))}`",
    ]
    if not judge:
        lines.append("- **Judge**: off (deterministic metrics only).")
        return lines
    judge_family = model_family(judge)
    shared = sorted({model for model in models if model_family(model) == judge_family})
    lines.append(
        f"- **Judge**: `{judge}` (DeepEval GEval). The judge comes from another model family than the "
        "evaluated models, because an LLM judge tends to rate answers of its own family higher "
        "(self-preference bias)."
    )
    if shared:
        lines.append(
            f"  - Note: {', '.join(f'`{m}`' for m in shared)} {'shares' if len(shared) == 1 else 'share'} "
            f"the judge's family (`{judge_family}`); "
            "read their judge scores with that bias in mind."
        )
    return lines


def quality_score(row: dict[str, Any]) -> float | None:
    """One quality number per model (0-1): the mean of proposal rate, guard pass rate,
    instruments present and the judge scores that exist. None without any of them."""
    parts = [row.get("proposal_rate"), row.get("guard_pass_rate"), row.get("instruments_present")]
    parts += list((row.get("judge") or {}).values())
    known = [value for value in parts if value is not None]
    return sum(known) / len(known) if known else None


def cost_per_run(row: dict[str, Any]) -> float:
    return row["cost_usd"] / row["runs"] if row.get("runs") else 0.0


def recommendation(summary: dict[str, dict[str, Any]]) -> str:
    """A short paragraph recommending the default model, computed from the numbers: the models
    within QUALITY_TOLERANCE of the best quality are 'as good'; of these the cheapest per run,
    then the fastest, wins."""
    scored = {model: quality_score(row) for model, row in summary.items()}
    usable = {model: score for model, score in scored.items() if score is not None and summary[model]["proposal_rate"]}
    if not usable:
        return "No recommendation: no model reached a code proposal in this run."
    best_model = max(usable, key=lambda model: usable[model])
    best = usable[best_model]
    as_good = [model for model, score in usable.items() if score >= best - QUALITY_TOLERANCE]
    chosen = min(
        as_good, key=lambda model: (cost_per_run(summary[model]), summary[model].get("mean_latency_s") or 0.0)
    )
    row = summary[chosen]
    latency = row.get("mean_latency_s")
    facts = (
        f"quality {usable[chosen]:.2f}, ${cost_per_run(row):.4f} per run"
        + (f", {latency:.1f} s mean latency" if latency is not None else "")
    )
    if len(usable) == 1:
        return (
            f"Only `{chosen}` produced usable results ({facts}), so there is no comparison: keep it as the "
            "default or evaluate more models with `--models`."
        )
    others = [model for model in usable if model != chosen]
    if chosen == best_model and len(as_good) > 1:
        reason = (
            f"It has the best quality score and is also the cheapest of the models within "
            f"{QUALITY_TOLERANCE:.2f} of it."
        )
    elif chosen == best_model:
        reason = f"It has the best quality score; no other model comes within {QUALITY_TOLERANCE:.2f} of it."
    else:
        best_cost = cost_per_run(summary[best_model])
        share = f"{cost_per_run(row) / best_cost * 100:.0f} % of its cost per run" if best_cost else "a lower cost"
        reason = f"Its quality is within {QUALITY_TOLERANCE:.2f} of the best (`{best_model}`, {best:.2f}) at {share}."
    compared = "; ".join(
        f"`{model}`: quality {usable[model]:.2f}, ${cost_per_run(summary[model]):.4f} per run" for model in others
    )
    return f"Recommended default model: `{chosen}` ({facts}). {reason} Compared: {compared}."


LIMITATIONS = """\
- **No audio is judged**: the metrics and the judge only see code and text. Whether a loop sounds
  good, or like the requested style, needs listening tests.
- **Single judge**: one judge model scores every run; its own preferences and mistakes are not
  averaged out by a second judge or human ratings.
- **Small sample**: about a dozen cases and few repeats per model; differences of a few points can be
  noise, and the judge only scores the first repeat of each case.
- **"Instruments present" checks player names only** (k1, h1, b1 ...): a hi-hat written into the
  kick's pattern string, or a layer under an unusual player name, is not counted.
- **Costs are estimates**: tokens times the price table in `settings.py` (the judge's too), not the
  provider's bill; an unknown model is priced with the highest known prices."""


def render(results: Sequence[dict[str, Any]], meta: dict[str, Any]) -> str:
    """The whole report as Markdown."""
    summary = summarize(results)
    generated = meta.get("generated_at") or datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        "# Evaluation report",
        "",
        f"Generated {generated} by `uv run python -m renardo_loop_agent.evaluation`"
        + (" (smoke run)" if meta.get("smoke") else "") + ".",
        "",
        "## Method",
        "",
        *method_section(meta, summary),
        "",
        "## Results per model",
        "",
        *model_table(summary),
        "",
        "## Results per case",
        "",
        *case_table(results),
        "",
        "## Findings",
        "",
        *findings(results),
        "",
        "## Recommendation",
        "",
        recommendation(summary),
        "",
        "## Limitations",
        "",
        LIMITATIONS,
        "",
        "## How the metrics are computed",
        "",
        METRICS_EXPLAINED,
        "",
    ]
    return "\n".join(lines)


def write_report(results: Sequence[dict[str, Any]], meta: dict[str, Any], path: Path = DEFAULT_REPORT_PATH) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render(results, meta), encoding="utf-8")
    return path
