# 🏗️ Architecture and agent design

Moved from the README (docs restructure after the Sprint 3 review). Back to the [README](../README.md).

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
([API design](v2/api.md)). `web/` is a static demo page; it does not run the agent.

| File (`src/renardo_loop_agent/…`) | Responsibility |
|---|---|
| `app.py`, `ui/` (`arrangement.py`, `sessions.py`, `recording.py`, `dev.py`, `help.py`, `login.py`, `rating.py`, `usage.py`) | Streamlit UI (no agent logic) |
| `ui/save_dialog.py` | Native macOS "Save as" dialog (osascript) for recordings; browser download fallback |
| `cli.py` | Command line front end (loop and `--arrange`) |
| `agent/session.py` | Front-end independent session API: create / reopen sessions, run until the next interrupt, help, ratings, usage |
| `agent/graph.py` | The workflow map: `build_graph` (nodes, edges) and the routing functions, loop and arrangement mode |
| `agent/state.py`, `agent/graph_tools.py` | `AgentState`, graph constants, `initial_state` / `initial_arrange_state`; the graph's own tools `submit_code`, `reply_only`, `submit_plan` |
| `agent/nodes/` (`loop.py`, `validate.py`, `hitl.py`, `planner.py`, `arrangement.py`, `common.py`) | The graph nodes: LLM agent step, validation (code guard, kick repair, modification policy, retries), HITL / play / feedback, planner, sections; shared `NodeContext` (model bindings, memory, budget) |
| `agent/prompts.py` | System, planner and help prompts; persona, tone, explanation level, security rule |
| `agent/tools.py` | Tool functions and schemas (`search_sounds`, `search_docs`, `validate_code`, `play_code`, `stop_playback`, `save_track`) |
| `agent/variation.py`, `agent/language.py` | Variation directives per proposal, reply language detection |
| `agent/genres.py` | Unsupported genre check: genre keywords, fixed answer with the supported styles |
| `agent/modification.py` | Modification policy: targeted layers of a comment, unrequested changes, restore from the previous loop |
| `security/code_guard.py` | AST code guard with Renardo name checks and kick rules |
| `security/safe_files.py` | Safe file names and paths |
| `music/renardo_runner.py`, `music/playback.py`, `music/sc_server.py` | Renardo runtime subprocess, playing / stopping code, SuperCollider server check |
| `music/arrangement.py`, `music/autoplay.py`, `music/recording.py`, `music/export.py` | Plans and timing, auto-play, recording to a temporary folder (AIFF → WAV → MP3), JSON / `.py` export |
| `rag/indexer.py`, `rag/search.py`, `rag/sound_library.py` | Building the Chroma index, semantic search, style / instrument vocabulary |
| `memory/` (`db.py`, `sessions.py`, `loops.py`, `recent.py`, `openings.py`, `taste.py`, `context.py`) | Checkpoints, session index, long-term store, taste profile, memory context |
| `core/llm.py`, `core/settings.py`, `core/usage.py` | OpenRouter clients, model choices and prices, tokens / cost / budget, provider error messages |
| `core/observability.py` | LangSmith run names, tags and metadata |
| `core/auth.py` | Local users (PBKDF2) |
| `plugins/` | Plugin system: loader (`__init__.py`), the example plugin `scale_notes.py` and the mix review `mix_review.py` |
| `evaluation/` | Evaluation runner, metrics, DeepEval judge, preflight, report |
| `external/wikipedia.py` | Wikipedia summary lookup: style → page mapping, host allowlist, 7-day disk cache, untrusted wrapper |
| `devtools/audition.py`, `devtools/listening_test.py` | Auditioning snippets by ear; listening test player |

## 🤖 How the agent works

### Two agent types

- **ReAct loop (loop mode).** The LLM reasons, calls tools (`search_sounds`, `search_docs`,
  `validate_code`) and finishes every turn with `submit_code` (a new loop) or `reply_only`
  (an answer without a code change). The graph validates the code, pauses for the user (HITL),
  plays it on request and goes back to the LLM with feedback or errors.
- **Plan-and-Execute (arrangement mode).** A planner turns style, length and tempo into a plan of
  sections (bars, layers, kick rule) starting from a style template. The plan is checked and shown
  to the user (approve / edit / reject). After approval the same agent loop builds the plan section
  by section; each section is checked, previewed and accepted. After 3 failed plans the style
  template is used.

### Design rationale

| Choice | Why it is used | Why not simpler |
|---|---|---|
| **ReAct** (loop mode) | A loop is short-horizon and iterative: search sounds, write code, validate, react to errors and to the user's comment | A single prompt cannot search, check its own code or retry with the error |
| **Plan-and-Execute** (arrangement mode) | A 3-10 minute track needs a structure (sections, bars, layers, kick rule) before any code; the user approves the plan, then each section is built against it | With one ReAct agent, sections, bars and layers would only live in the chat history; nothing could check a section against them. With a plan in the state the graph checks every section (layers, kick rule) in code, and the user approves the structure before any code is written |
| **HITL** (interrupts) | Nothing plays, is kept or is built on without the user's decision; the user approves the plan and every proposal | Auto-play of LLM code would run unreviewed code and take control away from the musician |
| **LangGraph** | Explicit state, conditional routing (retry, remind, validate), persistence (SQLite checkpoints) and interrupts in one graph | A plain LangChain chain has no interrupts, no persisted state and no retry loops |
| **Chroma** | Local, persisted vector store with metadata filters (style, instrument, user) and our own embeddings, no server to run ([Step 16](decisions.md#step-16-rag-layer-with-chroma-search_sounds-search_docs)) | `langchain-chroma` hides retrieval behind abstractions; a hosted vector DB adds a service and a second key |
| **OpenRouter** | One API key and one client for chat models of several providers and for embeddings; switching the model is one ID ([Step 15](decisions.md#step-15-shared-llm-module-via-openrouter)) | Direct provider APIs need one key and one client per provider |
| **Streamlit** | Fully Python, so the UI shares the code base with the agent; the agent logic stays in `session.py` and `graph.py`, so the front end is replaceable ([Step 4](decisions.md#step-4-frontend), [Step 24](decisions.md#step-24-streamlit-ui)) | Next.js + FastAPI: a second language and an API layer, more time for the same features |

Both modes share one graph (`mode` in the state), so the section loop reuses the same validate, HITL and play nodes as loop mode.

### Function calling: tools

| Tool | Called by | What it does |
|---|---|---|
| `search_sounds` | LLM (agent, planner) | Semantic search in the sound library and the user's kept loops; filters: style, instrument |
| `search_docs` | LLM (agent) | Semantic search in the Renardo tutorials |
| `validate_code` | LLM (agent) | Runs the code guard; returns the problems |
| `lookup_style_info` | Graph (once per style and session, deterministic); also bound to the LLM (agent, planner), which never chose it in live tests | External API: Wikipedia summary of a style (only library styles, only `en.wikipedia.org`, cached 7 days), wrapped as untrusted data |
| `submit_code` | LLM → graph | The complete loop + explanation + next idea + per-player notes; intercepted by the `validate` node |
| `reply_only` | LLM → graph | An answer without a code change (praise, questions) |
| `submit_plan` | LLM (planner) → graph | The arrangement plan; checked by `plan_check` |
| `play_code` | graph / app, never the LLM | Plays checked code in the Renardo runtime |
| `stop_playback` | app | Silences all players |
| `save_track` | app | Saves a loop to `outputs/` (never overwrites) |
| `scale_notes` (plugin) | LLM (agent); graph via `direct_answer` and `prompt_hint` | Notes of a Renardo scale from a root note, a short explanation and how to use its degrees in a player, offline (example plugin) |
| `mix_review` (plugin) | LLM (agent); graph via `turn_hook`; the 🎚️ Mix button | Mix issues of the current loop by rules R1-R6 (AST, no LLM) with suggested parameter changes; a mix turn may only change mix parameters |

Plugins (how to add a tool, mix review rules): [plugins.md](plugins.md).

### LangGraph nodes and HITL

One `StateGraph` with `mode` = `loop` or `arrange`:

- Loop: `agent` → `tools` / `validate` / `reply` / `remind` → `hitl` (interrupt: play / copy / keep / reject) → `play` → `feedback` (interrupt) → `agent`
- Arrangement: `planner` → `plan_tools` / `plan_check` / `plan_retry` → `plan_hitl` (interrupt: approve / edit / reject) → `next_section` → the loop nodes per section → `section_failed` (retry) when a section fails 3 times

```
                 START
                   │ mode?
        ┌──────────┴───────────┐
        ▼ loop                 ▼ arrange
     ┌───────┐  tool calls  ┌─────────┐   search    ┌────────────┐
     │ agent │◀───────────▶ │  tools  │   planner ◀▶│ plan_tools │
     └───┬───┘              └─────────┘      │      └────────────┘
         │ submit_code / reply_only          ▼
         ▼                               plan_check ── fail ──▶ plan_retry
     ┌──────────┐ error ──▶ agent            │ ok (or template after 3 fails)
     │ validate │                            ▼
     └────┬─────┘                        plan_hitl  ⏸ approve / edit / reject
          │ ok                               │ approve
          ▼                                  ▼
     ┌──────────┐                      next_section ──▶ agent (per section)
     │   hitl   │ ⏸ play / copy / keep / reject
     └────┬─────┘
   play   │ keep / copy        reject ──▶ agent (new proposal)
     ▼    ▼
  ┌──────┐  ┌──────────┐
  │ play │─▶│ feedback │ ⏸ comment ──▶ agent      done ──▶ END
  └──────┘  └──────────┘
```

⏸ = interrupt: the graph stops and waits for the user; the state is saved in a SQLite checkpoint,
so a session can be reopened later.

### HITL boundary: what the user approves is what plays

- **Exact code.** The proposal card shows the exact code that passed `validate` (including the app's
  own repairs, each shown in a 🔒 / 🔧 line); that same string is stored in the state (`code`) and is
  the only code `play` sends. The card adds `Clock.bpm = N` on top; `play` sends the tempo as a
  separate app instruction before it ([Step 58](decisions.md#step-58-tempo-in-loop-mode)). The LLM cannot change it after
  validation: a new version is a new proposal that goes through `validate` and the card again.
- **Play re-checks.** `play_code` runs the guard again on exactly that code (and on the stop lines
  of an arrangement section) right before it goes to Renardo. Save, auto-play and recording check
  again too.
- **Explicit action.** Code only plays after the user presses ▶ Play (or Play again / auto-play of
  sections the user accepted); `play_code` is never offered to the LLM.
- **Stop.** The Stop button silences all players (`Clock.clear()`) and also ends auto-play and a
  running recording.
- **Reject** goes back to the agent with the comment (new proposal, fresh attempts); nothing is played.
- **Failed play.** A Renardo error in the code goes back to the LLM as a retry (counts as an
  attempt, max 3); an environment problem (SuperCollider not running) is shown on the proposal,
  without a retry.
- Not done: proposals have no content hash or version id; the guarantee comes from the single
  `code` field in the checkpointed state.

Modification policy: [modification-policy.md](modification-policy.md). Tempo, per-player explanation and genre check: [loop-mode.md](loop-mode.md). Error handling: [error-handling.md](error-handling.md).

## 📚 RAG / Knowledge base

| Source | Content | Collection |
|---|---|---|
| Sound library (`data/sound_library.jsonl`) | 187 snippets for 11 techno styles (kick, hi-hat, bass, synth, percussion, pad, fx, full loop); **183 kept** after auditioning each one by ear (`audition.py`, `data/audition_results.json`) | `sounds` |
| Renardo docs | The English tutorials shipped with the `renardo` package, split into sections (max 1,500 characters per chunk) | `docs` |
| Wikipedia (external, live) | Summary of the style's article (acid, detroit, minimal and industrial techno have their own; other styles get "Techno"), fetched by `lookup_style_info` and cached in `data/cache/wikipedia/` | – (not embedded) |
| User loops | Loops a user kept, with their prompt, explanation and style | `user_loops` |

- **Embeddings:** `openai/text-embedding-3-small` via OpenRouter, computed by the app (`llm.embed_texts`).
- **Vector store:** Chroma, persisted in `data/chroma/` (git-ignored, rebuilt with the indexer).

**How retrieval works**
1. The LLM calls `search_sounds(query, style, instrument)`; the arguments are validated and normalized (style aliases like "Acid Techno", instrument aliases like "snare" → percussion).
2. In arrangement mode a missing or unknown style is replaced by the plan's style (from the state, not from the LLM).
3. The query is embedded once and searched in `sounds` (with the style / instrument filters) and in the user's `user_loops` (always filtered by `user_id`).
4. Hits are merged by distance; the tool samples 3 at random from the top 6, so repeated searches give different snippets (variety over consistency). There is no reranking.
5. The result is compact JSON (id, style, instrument, bpm, description, code, source `library` / `user`).
6. `search_docs` works the same way on the tutorial chunks.

**Limits.** Auditioning proves that every snippet sounds right, not that retrieval picks the best one.
Retrieval quality is only measured indirectly (the evaluation's style / instrument match of each hit,
87-91 %); there is no labelled query set with Precision@K / Recall@K yet, no deterministic retrieval
mode for evaluation and no comparison against a run without RAG.

## 🧠 Memory + personalization

| Layer | Where | What |
|---|---|---|
| Short-term | LangGraph state + `SqliteSaver` checkpoints | Messages, current code, attempts, plan and sections of one session; sessions can be reopened after a restart |
| Long-term | LangGraph `SqliteStore`, namespaces `("user", <user_id>, …)` | Kept loops, ratings, the last 20 proposals (no repeats), recent openings (variety) |
| Taste profile | Computed from kept loops (no LLM call) | Top styles and instruments, weighted by the 1-5 star ratings; sent as a soft preference with examples |
| Per user | `auth.py`, session table with `user_id` | Every user has their own memory, sessions and kept-loop search results; Clear memory only deletes your own data |
