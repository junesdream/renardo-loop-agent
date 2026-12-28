# 📈 Observability + Evaluation

Moved from the README (docs restructure after the Sprint 3 review). Back to the [README](../README.md).

**LangSmith.** With `LANGSMITH_TRACING=true` every graph run, node, tool call, LLM call and embedding
call is traced, with run names, tags (mode, model) and metadata (thread, user, tone, explanation level).
The `hitl` node shows `GraphInterrupt`: that is the expected pause for the user, not an error.

**Evaluation (preliminary benchmark).** `uv run python -m renardo_loop_agent.evaluation` runs the
real agent headless on 13 cases and judges the answers with DeepEval GEval. It is a **preliminary
benchmark**: 13 cases × 2 repeats, one judge model, and Claude judges Claude. 100 % on 13 cases does
not prove robustness, and differences of a few points can be noise. It checks code and text only;
whether a loop sounds good needs listening ([`docs/listening_test.md`](listening_test.md)).
Latest run (2 models × 13 cases × 2 repeats, judge `anthropic/claude-sonnet-5.5`, spent $1.96):

| Metric | `openai/gpt-4.1-mini` | `anthropic/claude-sonnet-5.5` |
|---|---|---|
| Proposal / guard pass / instruments / injection blocked | 100 % / 100 % / 100 % / 100 % | 100 % / 100 % / 100 % / 100 % |
| Retrieval relevance | 87 % | 91 % |
| Similarity of repeats (lower = more variety) | 0.56 | 0.50 |
| Judge: adherence / explanation / language | 0.52 / 0.56 / 0.99 | 0.61 / 0.69 / 1.00 |
| Cost per run / mean latency | $0.0038 / 7.4 s | $0.0525 / 13.7 s |

**Decision:** `openai/gpt-4.1-mini` stayed the default after this run (now `anthropic/claude-haiku-5.5`): its quality score is within 0.05 of Claude's
(0.84 vs 0.88) at 7 % of the cost per run. The judge shares Claude's model family, so Claude's
judge scores may be biased upwards. The run is from before the modification policy (Step 36); the
follow-up case ("Make the bass darker.") still shows the old behaviour. The benchmark results are
from 19.11.2026, before Steps 41-59 (package refactoring, the modification policy fixes, the session
changes, per-player notes, the direction and kick guards and the loop tempo), and have not been
re-run since. Full report: [`docs/evaluation_report.md`](evaluation_report.md).

**Listening test.** [`docs/listening_test.md`](listening_test.md) holds 10 loops from the
evaluation run (5 cases × 2 models, shuffled, named L01-L10) and a rating table per loop. A small
CLI plays them one after another (SuperCollider with `Renardo.start;` must run):
```bash
uv run python -m renardo_loop_agent.devtools.listening_test               # 40 s per loop
uv run python -m renardo_loop_agent.devtools.listening_test --seconds 0   # play until you answer
uv run python -m renardo_loop_agent.devtools.listening_test --start L04   # continue at L04
```
Per loop it runs `Clock.clear()`, sets `Clock.bpm = 130` if the loop does not set the tempo, checks
the code with the code guard (security checks on, kick rule "free"; a rejected loop is skipped with
the reason) and shows "L03 · deep_pad_bass" with the prompt. [Enter] next, [r] replay, [q] quit;
after `--seconds` the loop stops by itself. The ratings go into the markdown file by hand. Honest
note: the test is **not fully blind** – the key is in the same file and the only listener is the
author.

**Listening test result (20.11.2026):** both models have the same mean by ear (3.84 of 5), but prompt
adherence by ear is GPT-4.1 mini 4.2 vs Claude 3.6, the opposite of the LLM judge (0.52 vs 0.61), and
this supported keeping GPT-4.1 mini as the default then (now `anthropic/claude-haiku-5.5`). Details: [`docs/listening_test.md`](listening_test.md#result).

## Evaluation summary

- DeepEval GEval benchmark, 2 models × 13 cases × 2 repeats: both models 100 % on proposal, guard pass, instruments and injection blocked.
- `openai/gpt-4.1-mini` was the default in this benchmark: quality within 0.05 of Claude Sonnet 5.5 (0.84 vs 0.88) at 7 % of the cost per run. The default is now `anthropic/claude-haiku-5.5` (not part of this benchmark).
- Human listening test: same mean by ear (3.84 of 5); preliminary benchmark (small, one judge), run before Steps 41-59.
