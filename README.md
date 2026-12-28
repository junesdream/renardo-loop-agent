# 🎛️ Renardo Loop Agent

An AI co-composer for techno live coding that writes [Renardo](https://github.com/e-lie/renardo) loops or whole tracks from your description, checks them, lets you preview them and improves them from your feedback.

[▶ Watch the demo video (MP4)](web/public/demo.mp4)

## 🧰 Tech stack

- **Language, packaging:** Python 3.12, uv
- **Agent, LLM:** LangGraph, OpenRouter (chat and embeddings)
- **Retrieval, memory:** Chroma, SQLite
- **Interfaces:** Streamlit, CLI, FastAPI
- **Sound:** Renardo, SuperCollider
- **Tracing, evaluation, tests:** LangSmith, DeepEval, pytest
- **Demo page:** Next.js, React, Tailwind CSS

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
| [`docs/v2/api.md`](docs/v2/api.md) | HTTP API (FastAPI) design |
| [`docs/v2/api-inventory.md`](docs/v2/api-inventory.md) | API inventory |

## 📄 License

Copyright (c) 2026 RainbowDev. All rights reserved. You may view this repository; use, copying,
modification and distribution require written permission. See [LICENSE](LICENSE).

**RainbowDev** (@junesdream) – AI Engineering • Software & Full-Stack Development • Electronic Music
