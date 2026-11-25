# ✅ Optional tasks covered

Moved from the README (docs restructure after the Sprint 3 review). Back to the [README](../README.md).

Official list of the project (Easy 1-5, Medium 1-8, Hard 1-5), in its order.

| Task | Status | What | Where |
|---|---|---|---|
| **E1** ChatGPT critique | ✅ done | Critique of usability, security and prompts; what I adopted and why | [`docs/chatgpt_review.md`](chatgpt_review.md) |
| **E2** Personality | ✅ done | Persona tone (formal, friendly, concise) and explanation level, chosen by the user | `prompts.py`, `app.py` |
| **E3** Choose the LLM | ✅ done | Model dropdown: GPT-4.1 mini, GPT-4.1, Claude Sonnet 5.5, Gemini 2.5 Flash | `settings.py`, `ui/dev.py` |
| **E4** Model settings | ✅ done | Temperature and max tokens as sliders (developer settings) | `ui/dev.py`, `llm.py` |
| **E5** Interactive help | ✅ done | "Ask the guide": a help chat about the app | `ui/help.py`, `prompts.HELP_PROMPT` |
| **M1** Token usage + cost | ✅ done | Tokens and estimated cost per session; a session budget stops further LLM calls | `usage.py`, `ui/usage.py` |
| **M2** Memory | ✅ done | Short-term: checkpointed graph state; long-term: kept loops, ratings, recent proposals per user | `memory/` |
| **M3** External API tool | ✅ done | `lookup_style_info(style)` calls the Wikipedia REST summary endpoint on one fixed host; the argument is only the style Literal (no URL, no free title); cached 7 days | `external/wikipedia.py`, `tools.py` |
| **M4** Auth + personalization | ✅ done | Local login (PBKDF2); memory, sessions and searches per user | `auth.py`, `ui/login.py`, `memory/` |
| **M5** Rating feedback loop | ✅ done | 1-5 star ratings of kept loops → taste profile, sent with every request as a soft preference | `ui/rating.py`, `memory/taste.py`, `memory/context.py` |
| **M6** Extra tools + switches + plugins | ✅ done | 6 core tools + plugin system: add a tool by dropping a module into `plugins/`; plugins `scale_notes` and `mix_review` (mixing stage); switches in Developer settings ([how to add a plugin](plugins.md)) | `tools.py`, `plugins/`, `ui/dev.py` |
| **M7** Multi-model support | ✅ done | OpenAI, Anthropic and Google models through OpenRouter, per-model prices; evaluation compares two models | `settings.py`, `llm.py`, `evaluation/` |
| **M8** Security guard + separate dev settings | ✅ done | AST code guard before every play / save / recording; model, temperature, tool switches and system prompt only with `DEV_MODE=true` | `code_guard.py`, `ui/dev.py` |
| **H1** Agentic RAG | ✅ done | The LLM decides when to search the sound library, the Renardo docs and the user's kept loops | `rag/`, `tools.py` |
| **H2** Observability | ✅ done | LangSmith tracing of runs, nodes, tools, LLM and embedding calls | `observability.py` |
| **H3** Evaluation report | ✅ done | DeepEval GEval report: 2 models × 13 cases, deterministic metrics + judge, plus a human listening test | `evaluation/`, [`docs/evaluation_report.md`](evaluation_report.md) |
| **H4** Learns from feedback | ✅ done | The system learns, not the model weights: Keep / Reject and ratings → taste profile; kept loops come back as few-shot examples and through RAG (`user_loops`); recent openings avoid repeats | `memory/taste.py`, `memory/loops.py`, `memory/openings.py`, `memory/context.py` |
| **H5** External knowledge | ✅ done | The Wikipedia result is added to the agent's (loop) or planner's (arrangement) context as untrusted data before generation / planning. The model never chose the tool on its own in live tests, so the graph calls it once per style and session | `agent/nodes/common.py` (`auto_style_lookup`), `external/wikipedia.py` |

**Extras (own additions, not in the official list)**

| Extra | Where |
|---|---|
| Plan-and-Execute planner for whole tracks (second agent type) | `agent/nodes/planner.py`, `music/arrangement.py`, `ui/arrangement.py` |
| Export: loop `.py`, arrangement JSON + commented `.py` | `export.py` |
| Recording (WAV / MP3), auto-play, native macOS Save dialog | `recording.py`, `autoplay.py`, `save_dialog.py`, `ui/recording.py` |
| Listening test CLI | `listening_test.py`, [`docs/listening_test.md`](listening_test.md) |
