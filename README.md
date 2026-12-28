# 🎛️ Renardo Loop Agent

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![uv](https://img.shields.io/badge/uv-package%20manager-DE5FE9)
![LangGraph](https://img.shields.io/badge/LangGraph-agent%20graph-1C3C3C)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?logo=streamlit&logoColor=white)
![Renardo](https://img.shields.io/badge/Renardo-1.0.0a22-6A5ACD)
![SuperCollider](https://img.shields.io/badge/SuperCollider-3.14-333333)
![Chroma](https://img.shields.io/badge/Chroma-vector%20DB-FF6F00)
![LangSmith](https://img.shields.io/badge/LangSmith-tracing-2C5BB4)
![DeepEval](https://img.shields.io/badge/DeepEval-GEval-7B61FF)

An AI co-composer for techno live coding. You describe a loop (or a whole track), the agent writes
[Renardo](https://github.com/e-lie/renardo) code, checks it, lets you preview it, and improves it
from your feedback. General LLMs barely know Renardo and invent synths and functions that only fail
when the code plays; this agent builds from auditioned snippets, validates every proposal before it
can play and waits for your decision.

---

## 🎬 Demo video

[▶ Watch the demo (MP4)](web/public/demo.mp4)

---

## 🏗️ Architecture

```
┌─────────────────────┐   ┌──────────────────────┐
│  Streamlit app      │   │  CLI                 │
│  app.py + ui/       │   │  cli.py              │
└──────────┬──────────┘   └──────────┬───────────┘
           └────────────┬────────────┘
                        ▼
              ┌───────────────────┐        ┌──────────────────┐
              │  agent/session.py │───────▶│  LangSmith       │
              │  (front-end API)  │ traces │  (optional)      │
              └─────────┬─────────┘        └──────────────────┘
                        ▼
              ┌───────────────────┐  LLM   ┌──────────────────┐
              │  agent/graph.py   │───────▶│  OpenRouter      │
              │  + agent/nodes/   │◀───────│  (chat, embed)   │
              └──┬──────┬──────┬──┘        └──────────────────┘
                 │      │      │
       ┌─────────┘      │      └───────────┐
       ▼                ▼                  ▼
┌─────────────┐  ┌─────────────┐   ┌───────────────────┐
│ agent/tools │  │ memory/     │   │ security/         │
│ rag/ Chroma │  │ SQLite      │   │ code_guard (AST)  │
└─────────────┘  └─────────────┘   └─────────┬─────────┘
                                             ▼
                                  ┌──────────────────────┐
                                  │ music/renardo_runner │──▶ SuperCollider
                                  │ Renardo subprocess   │    (sound)
                                  └──────────────────────┘
```

An HTTP API (FastAPI, `src/renardo_loop_agent/api/`) uses the same agent session layer
([API design](docs/v2/api.md)). `web/` is a static demo page; it does not run the agent.

File table, LangGraph nodes and design rationale: [docs/architecture.md](docs/architecture.md).

---

## 🧰 Tech stack

| Area | Tools |
|---|---|
| Language, packaging | Python 3.12, uv |
| Agent, LLM | LangGraph, OpenRouter (chat and embeddings) |
| Retrieval, memory | Chroma, SQLite |
| Interfaces | Streamlit, CLI, FastAPI |
| Sound | Renardo, SuperCollider |
| Tracing, evaluation, tests | LangSmith, DeepEval, pytest |
| Demo page | Next.js, React, Tailwind CSS |

---

## ✨ Features

| Feature | What it does |
|---|---|
| 🔁 Loop mode (ReAct) | Describe a loop; the agent searches, writes `submit_code`, the graph validates it; preview (▶ Play), Keep / Reject with a comment, refine in the chat. Comments change only the named instruments ([modification policy](docs/modification-policy.md)) |
| 🎼 Arrangement mode (Plan-and-Execute) | A planner turns style, length (3-10 min) and tempo into sections; you approve / edit / reject the plan, then it is built section by section, with auto-play and recording to WAV / MP3 |
| ✋ HITL | Nothing plays, is kept or is built on without your decision; what you approve is exactly the code that plays ([HITL boundary](docs/architecture.md#hitl-boundary-what-the-user-approves-is-what-plays)) |
| 🔎 Agentic RAG | Searches the sound library (187 snippets auditioned by ear, 183 kept), the Renardo tutorials and your kept loops (Chroma) |
| 🧠 Memory | Sessions survive restarts; kept loops, 1-5 star ratings and a taste profile per user (local login) |
| 🛡️ Security | AST-based static validation (not a sandbox) before every play / save / recording, prompt-injection tests in three languages, session budget, per-user rate limit |

All features (mix review, tempo, export, settings, tokens / costs, languages):
[docs/overview.md](docs/overview.md#-core-features).

---

## 🚀 Quickstart

**Prerequisites:** Python 3.12 with [uv](https://docs.astral.sh/uv/),
[SuperCollider](https://supercollider.github.io/) (tested 3.14.1, e.g. `brew install --cask supercollider`),
an [OpenRouter](https://openrouter.ai/) API key. Renardo 1.0.0a22 is installed by `uv sync`.

```bash
uv sync
cp .env.example .env                 # set OPENROUTER_API_KEY
uv run renardo --create-scfiles      # once: Renardo's SuperCollider class files
uv run renardo --webclient           # once: sets up Renardo's resources, close it afterwards
uv run python -m renardo_loop_agent.rag.indexer   # build the knowledge base (Chroma)
```

**Start order: first SuperCollider + `Renardo.start`, then the app.**

1. Open the SuperCollider IDE and run `Renardo.start;` (⚠️ only once per SuperCollider session).
2. Start the app:
   ```bash
   uv run streamlit run src/renardo_loop_agent/app.py
   # or the CLI: uv run python -m renardo_loop_agent.cli [--arrange hypnotic 4]
   ```
3. After a SuperCollider restart or a code change, restart the app too.

Full setup (all `.env` options, sc3-plugins, tests, model availability): [docs/setup.md](docs/setup.md).

---

## 🎹 Usage

1. Sign up / log in in the sidebar.
2. Type a request, e.g. *"Hypnotic techno with a rolling kick and offbeat hi-hats in 130 bpm."*
3. Read the proposal card (code, one-line explanation, one bullet per player) and press **▶ Play**.
4. **Keep** (and rate it with stars) or **Reject** with a comment, e.g. *"make the hi-hats a bit quieter"*; only the hats change.
5. For a whole track switch the mode to *Arrangement*, choose a style and length, approve the plan and accept each section.
6. **⏺ Record** the loop or arrangement and **Save** it as WAV / MP3; **Download .py** for the code.

More examples: [docs/overview.md](docs/overview.md#-usage-examples).

---

## 📈 Evaluation

- DeepEval GEval benchmark, 2 models × 13 cases × 2 repeats: both models 100 % on proposal, guard pass, instruments and injection blocked.
- `openai/gpt-4.1-mini` was the default in this benchmark: quality within 0.05 of Claude Sonnet 5.5 (0.84 vs 0.88) at 7 % of the cost per run. The default is now `anthropic/claude-haiku-5.5` (not part of this benchmark).
- Human listening test: same mean by ear (3.84 of 5); preliminary benchmark (small, one judge), run before Steps 41-59.

Details: [docs/observability-evaluation.md](docs/observability-evaluation.md) ·
[docs/evaluation_report.md](docs/evaluation_report.md) · [docs/listening_test.md](docs/listening_test.md).

---

## ⚠️ Known limitations

- **Not a sandbox:** the code guard is AST-based static validation with a blocklist; code that passes runs in Renardo's Python runtime.
- **Word lists:** the modification policy, direction guard, tempo (needs "bpm") and genre check read English / German word lists.
- **Small evaluation:** 13 cases, one judge from the same family as one model, one listener.
- **Local and alpha:** local login only, rate limit in memory, recording output on macOS only, Renardo 1.0.0a22 is an alpha.

All findings and limitations: [docs/findings.md](docs/findings.md).

---

## 📂 Documentation

| File | Content |
|---|---|
| [`docs/overview.md`](docs/overview.md) | Problem, target users, all features, usage examples |
| [`docs/architecture.md`](docs/architecture.md) | Architecture and file table, agent types, design rationale, tools, LangGraph nodes, HITL boundary, RAG, memory |
| [`docs/modification-policy.md`](docs/modification-policy.md) | How comments change only what they target (restore, direction guard, direction-only requests) |
| [`docs/loop-mode.md`](docs/loop-mode.md) | Tempo in loop mode, per-player explanation, unsupported genre check |
| [`docs/plugins.md`](docs/plugins.md) | Plugin system (how to add a tool) and the mix review rules R1-R6 |
| [`docs/error-handling.md`](docs/error-handling.md) | Every error, what the user sees, retry behaviour |
| [`docs/security.md`](docs/security.md) | Threat model, injection tests, rate limit, risk table |
| [`docs/setup.md`](docs/setup.md) | Full setup, tests and linting, model availability |
| [`docs/observability-evaluation.md`](docs/observability-evaluation.md) | LangSmith tracing, evaluation results, listening test CLI |
| [`docs/evaluation_report.md`](docs/evaluation_report.md) | Generated evaluation report: method, results per model and case, findings, recommendation, limitations |
| [`docs/listening_test.md`](docs/listening_test.md) | Human listening test: 10 loops, ratings, result (20.11.2026) |
| [`docs/optional-tasks.md`](docs/optional-tasks.md) | Official optional tasks (Easy, Medium, Hard) and extras, with where to find them |
| [`docs/findings.md`](docs/findings.md) | Findings from live tests, limitations, next steps |
| [`docs/decisions.md`](docs/decisions.md) | Decision log, Steps 1-61: what, why, alternatives, learned |
| [`docs/chatgpt_review.md`](docs/chatgpt_review.md) | ChatGPT's critique of the project and what I adopted (E1); raw answer in [`chatgpt_review_raw.md`](docs/chatgpt_review_raw.md) |

---

## 📄 License

Copyright (c) 2026 RainbowDev. All rights reserved. You may view this repository; use, copying,
modification and distribution require written permission. See [LICENSE](LICENSE).

---

**RainbowDev** (@junesdream) – AI Engineering • Software & Full-Stack Development • Electronic Music
