# 🚀 Setup (full)

Moved from the README (docs restructure after the Sprint 3 review). Back to the [README](../README.md).

## Quickstart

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

## Full setup

1. **Install the dependencies** (Python 3.12, [uv](https://docs.astral.sh/uv/)):
   ```bash
   uv sync
   ```
2. **Configure `.env`:**
   ```bash
   cp .env.example .env
   ```
   - `OPENROUTER_API_KEY`: one key for chat models and embeddings.
   - `DEV_MODE=true` shows the developer settings (model, temperature, max tokens, tool switches,
     system prompt); `.env.example` sets `false`, so users see only the user settings.
   - `MAX_SESSION_COST_USD` sets the session budget (default $0.50).
   - Optional: `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT` for tracing.
   - Optional: `JUDGE_MODEL`, `EVAL_MAX_COST_USD` for the evaluation.
3. **Install SuperCollider** (tested with 3.14.1), e.g. on macOS:
   ```bash
   brew install --cask supercollider
   ```
   sc3-plugins are optional but missing here: without them the `crush`, `dist` and `piano`
   effects / synths do not load, and distorted (industrial) sounds are weaker.
4. **Set up Renardo's resources once.** Renardo 1.0.0a22 sets up its SuperCollider files and resources
   through its own launcher; without them the runtime crashes on start:
   ```bash
   uv run renardo --create-scfiles   # Renardo's SuperCollider class files
   uv run renardo --webclient        # first start sets up the resources; close it afterwards
   ```
5. **Start Renardo in SuperCollider:** open the SuperCollider IDE and run
   ```supercollider
   Renardo.start;
   ```
   ⚠️ Run it **only once per SuperCollider session**; if it ran twice, restart SuperCollider and the
   app. After every SuperCollider restart, restart the app too: the Renardo runtime in the app loads
   its SynthDefs and its connection to sclang only once ([Step 29](decisions.md#step-29-arrangement-plan-and-execute), [Step 38](decisions.md#step-38-silent-recording-failure-and-recordings-list)).
6. **Build the knowledge base** (sound library + docs → Chroma):
   ```bash
   uv run python -m renardo_loop_agent.rag.indexer
   ```
7. **Run the app:**
   ```bash
   uv run streamlit run src/renardo_loop_agent/app.py
   ```
   After code changes (e.g. a `git pull`), stop and restart the Streamlit app: a running app keeps
   the old modules and its Renardo runtime.

   or the CLI:
   ```bash
   uv run python -m renardo_loop_agent.cli                     # loop mode
   uv run python -m renardo_loop_agent.cli --arrange hypnotic 4 # a 4-minute arrangement
   uv run python -m renardo_loop_agent.cli --no-play --user alice
   ```
8. **Tests and linting** (over 2,250 tests, all offline: mocked LLM, Renardo, Wikipedia). They check
   what the app sends, not what Renardo plays; for the tempo there is a check against the real
   runtime: `uv run python -m renardo_loop_agent.devtools.tempo_check --bpm 100`.
   ```bash
   uv run pytest
   uvx ruff check .
   ```

Optional: `uv run python -m renardo_loop_agent.devtools.audition` plays the library snippets for rating;
`uv run python -m renardo_loop_agent.evaluation --smoke` runs a small evaluation (real LLM calls, costs money).

## Model availability

Which models work depends on the OpenRouter API key, not on the app. With the course key
(verified live on 20.11.2026, LangSmith traces):

| Model (dropdown) | Course key |
|---|---|
| GPT-4.1 mini (default is now `anthropic/claude-haiku-5.5`, not part of this check) | ✅ works |
| Claude Sonnet 5.5 | ✅ works |
| Gemini 2.5 Flash | ✅ works |
| GPT-4.1 | ❌ blocked by the provider guardrail of this key (404 "Model blocked by guardrail"); the app shows a clear error message, no crash |

Gemini 2.5 Pro (only used as the first evaluation judge) returned 404 on 19.11.2026 and was not
tested again. With another key the list can differ.
