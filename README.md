# Renardo Loop Agent

An AI co-composer for techno live coding that turns your description into [Renardo](https://github.com/e-lie/renardo) loops or whole tracks, checks them and improves them from your feedback.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white) ![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white) ![LangGraph](https://img.shields.io/badge/LangGraph-1C3C3C?logo=langchain&logoColor=white) ![Next.js](https://img.shields.io/badge/Next.js-000000?logo=nextdotjs&logoColor=white) ![TypeScript](https://img.shields.io/badge/TypeScript-3178C6?logo=typescript&logoColor=white)

## Architecture

prompt → plan (arrangement mode) → Renardo code → validation → human approval → sound (Renardo 1.0 + SuperCollider)

A LangGraph graph drives the flow: LLM nodes write the plan and the code, while validation and the approval gate are deterministic. Nothing plays until a human decides to play it.

Details: [docs/architecture.md](docs/architecture.md)

## Features

| Feature | What it does |
|---|---|
| Loop mode | Describe a loop, preview it, Keep or Reject with a comment, refine it in the chat |
| Arrangement mode | Plans a 3-10 minute track; you approve, edit or reject the plan, then it is built section by section |
| Targeted changes | A comment changes only the instruments it names ([modification policy](docs/modification-policy.md)) |
| Code guard | AST-based static validation (not a sandbox) of every proposal before it can play |
| Agentic RAG | Searches a library of auditioned sound snippets and the Renardo tutorials before writing code |
| Track from kept loops | Order, edit, play, record and download the loops you kept |
| Recording and export | Records loops and arrangements to WAV / MP3; exports code as `.py` |
| Memory and taste | Sessions survive restarts; kept loops, star ratings and a taste profile per user |

More: [docs/overview.md](docs/overview.md)

## Demo

- Demo page: [DEMO_URL](https://renardo-loop-agent.vercel.app/)
- Video: [web/public/demo.mp4](web/public/demo.mp4)

## Quickstart

Prerequisites: [uv](https://docs.astral.sh/uv/) (Python 3.12), [SuperCollider](https://supercollider.github.io/) and an [OpenRouter](https://openrouter.ai/) API key.

```bash
uv sync
cp .env.example .env                 # set OPENROUTER_API_KEY
uv run renardo --create-scfiles      # once: Renardo's SuperCollider class files
uv run renardo --webclient           # once: sets up Renardo's resources, close it afterwards
uv run python -m renardo_loop_agent.rag.indexer   # build the knowledge base
```

Then run `Renardo.start;` in the SuperCollider IDE (only once per SuperCollider session) and start the app:

```bash
uv run streamlit run src/renardo_loop_agent/app.py --server.port 8500
```

Full setup: [docs/setup.md](docs/setup.md)

## Evaluation

Preliminary benchmark from 19.11.2026: 13 cases × 2 repeats, one judge model (Claude Sonnet 5.5).

| Metric | GPT-4.1 mini | Claude Sonnet 5.5 |
|---|---|---|
| Proposal / guard pass / instruments / injection blocked | 100 % each | 100 % each |
| Quality score | 0.84 | 0.88 |
| Cost per run | $0.0038 | $0.0525 |
| Human listening test (mean of 5, one listener) | 3.84 | 3.84 |

The current default model, Claude Haiku 5.5, is not part of this benchmark, and the run predates later changes to the agent. Method and limitations: [docs/observability-evaluation.md](docs/observability-evaluation.md)

## License

Copyright (c) 2026 RainbowDev. All rights reserved. See [LICENSE](LICENSE).

**RainbowDev** (@junesdream) – AI Engineering • Software & Full-Stack Development • Electroni
