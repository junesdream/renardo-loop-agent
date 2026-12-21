# v2 API inventory (read-only code survey)

Basis: branch `v2`, no code changed. Paths are under `src/renardo_loop_agent/`. Note: the files named in the task live at `agent/session.py` and `core/auth.py`; the Streamlit entry point is `app.py`, UI modules are `ui/*.py`.

## 1. `agent/session.py` public API

Legend: **LLM** = LLM call, **SC** = Renardo/SuperCollider, **DB** = SQLite memory DB, **FS** = files. "Session" = dataclass (compiled graph + config + UsageTracker).

| Function | Returns | Side effects |
|---|---|---|
| `create_session(play_enabled, model, temperature, enabled_tools, explanation, thread_id, db_path, max_tokens, tone, budget_usd, user_id)` | `Session`. Raises `LLMConfigError`, `SessionAccessError`, `ValueError` (bad user id) | DB: new `sessions` row if no `thread_id`; reads checkpoint for saved usage. Builds + compiles a graph per call. No LLM call yet |
| `run_until_interrupt(session, graph_input, on_event)` | `(list[Event], payload \| None)`. Raises `RateLimitExceededError`, `BudgetExceededError`, `GraphRecursionError` | **LLM** (many calls, blocking, seconds to minutes), DB (checkpoints, kept loops on Keep), SC (play node), Chroma (search/keep), `sessions.touch` in `finally` |
| `restore_session(session)` | `RestoredSession(messages, payload, status, last_error, arrangement)` | DB read only |
| `start_input(text, play_enabled)` / `continue_input(session, text)` | graph input dict / `None` (no history yet, or arrangement) | `continue_input` reads checkpoint |
| `arrange_input(style, minutes, bpm, message, play_enabled)` / `start_arrangement(...)` | input dict / `(events, payload)` | pydantic `ValidationError` for bad style/minutes/bpm. `start_arrangement` = LLM run |
| `confirm_resume(decision, comment)` | `Command` (`play\|copy\|keep\|reject`) | pure. `ValueError` on bad decision |
| `feedback_resume(text)` / `section_feedback(text)` | `Command`. `"done"` ends the loop session (not in arrangement) | pure |
| `plan_approve()` / `plan_edit(plan)` / `plan_reject(comment)` / `retry_section(comment)` | `Command` | pure |
| `check_plan_edit(plan)` | `list[str]` of errors | pure |
| `arrangement_values(session)` / `arrangement_progress(values)` | state dict / progress dict (plan, timing, current, section_codes, comments, done) or `None` | DB read |
| `final_state(session)` / `loop_tempo(session)` | `{status,last_error,code,next_idea}` / `loop_bpm` dict or `None` | DB read |
| `play_code(code, kick_rule, bpm)` | `"OK: ..."`, `"ERROR [code]: ..."`, `"ERROR: ..."` | **SC**: code guard, tempo line, play; sets global `_last_played` |
| `play_section(session, index)` | same strings | **SC**: stops players of the previous code, plays section with its kick rule + plan tempo |
| `stop_playback()` | result string | **SC**: silences all players, runtime stays |
| `runtime_running()` | bool | none (`peek`, never starts a runtime) |
| `save_code(code, name, session)` | `"OK: ..."` / `"ERROR: ..."` | **FS**: `outputs/<name>.py`, never overwrites; honors the `save_track` switch |
| `shutdown()` | None | stops the runner process |
| `list_sessions(limit, user_id)` | `list[SessionInfo]` (thread_id, title, created_at, updated_at, user_id, custom_title) | DB read |
| `session_label(info, values)` / `escape_label(text)` | Markdown-escaped label string with emoji | one checkpoint read per call. **Streamlit-specific**, see section 6 |
| `session_values(thread_id, db_path)` | raw checkpoint `channel_values` or `{}` | DB read, swallows errors |
| `rename_session(thread_id, title, user_id)` / `delete_session(thread_id, user_id)` | `"OK: ..."` / `"ERROR: ..."` / `SESSION_NOT_FOUND` | DB. Delete removes checkpoints + index row; kept loops stay |
| `rate_loop(session, code, stars)` | `"OK: ..."` / `"ERROR: ..."` | DB store: sets `rating` on a kept loop |
| `taste_profile(user_id)` / `clear_memory(user_id)` | `TasteProfile` / result string | DB store + Chroma `user_loops` (clear deletes) |
| `ask_help(session, question)` | answer string. Raises `ValueError`, `BudgetExceededError`, `LLMConfigError` | **LLM** (1 call, no tools), updates UsageTracker (not persisted until the next graph run) |
| `session_usage` / `budget_exceeded` / `budget_message` / `tool_enabled` / `plugin_actions` | dict / bool / str / bool / list | pure reads |
| `is_error` / `is_code_error` / `is_user_turn` / `format_events` / `history_from_messages` / `confirm_value` / `feedback_value` / `plan_value` / `set_seed` | helpers | `set_seed` changes **global** RNGs |

## 2. Streamlit actions → functions → state

`st.session_state` keys (app.py `init_state`): `session`, `payload`, `messages`, `status`, `last_error`, `applied_settings`, `config_error`, `card_id`, `preview`, `playing`, `notice`, `confirm_clear`, `mode_active`, `pending_mode`, `infos`, `play_error`, `rate_notice`, `turn_start`. Plus `user_id`, `login_error` (login), `confirm_delete`, `rename_session` (sessions), `played_once` (playback), `plan_editing`, `plan_draft`, `plan_edit_errors`, `arr_notes`, `arr_error` (arrangement), `perf_recording`, `perf_error`, `perf_save_message`, `perf_was_busy` (recording).

| User action | Function(s) called | State keys |
|---|---|---|
| Log in / sign up | `auth.verify` / `auth.register` | `user_id`, `login_error` |
| Log out | `stop_before_switch()`, then clears all session_state | all |
| New session / mode switch | `stop_before_switch()` (`ui_recording.stop`, `agent.stop_playback`) then `create_session` | `session`, `messages`, `payload`, `status`, `applied_settings`, `playing`, `preview` |
| Open session | `create_session(thread_id=)` then `restore_session` | `session`, `messages`, `payload`, `status`, `pending_mode`, `mode_active`, `card_id` |
| List sessions | `list_sessions` + `session_label` per entry | none (`sessions_show_all` widget) |
| Rename session | `rename_session` | `rename_session`, `notice` |
| Delete session | `delete_session` (open one: also `replace_open_session`) | `confirm_delete`, `session` |
| Send message (loop) | `continue_input` or `start_input`, else `feedback_resume` if payload is `feedback`; then `run_until_interrupt` | `payload`, `messages`, `status`, `card_id`, `infos`, `turn_start`, `rate_notice` |
| Loop: ▶ Play (preview) | `play_code(code, bpm=loop_tempo)`. Does not resume the graph | `preview`, `playing`, `played_once` |
| Loop: Copy / Keep / Reject | `confirm_resume(decision, comment)` via `run_until_interrupt`. Keep stores the loop in the long-term memory (inside the graph) | `payload`, `messages[-1].rate_code`, `card_id` |
| Rating (stars) | `rate_loop(session, code, stars)` | `rating_<id>` widget, `notice` |
| Try next idea / Done / plugin button | `feedback_resume(text)` / `feedback_resume("done")` / `plugin_actions` | `payload` |
| Arrangement: start | `arrange_input(...)` then `run_until_interrupt` | as above |
| Arrangement: plan approve / edit / reject | `plan_approve()` / `check_plan_edit` + `plan_edit(plan)` / `plan_reject(comment)` | `plan_editing`, `plan_draft`, `plan_edit_errors`, `arr_notes` |
| Arrangement: section play / keep / reject / feedback | `confirm_resume("play"\|"keep"\|"reject")` / `section_feedback` (play runs inside the graph) | `payload`, `card_id`, `infos` |
| Arrangement: retry failed section | `retry_section(comment)` | `payload` |
| Arrangement: play accepted section | `play_section(session, index)` | `playing`, `arr_error` |
| Arrangement: progress | `arrangement_values` + `arrangement_progress` (each rerun) | none |
| Arrangement: export | `music.export.build_export_json/_py(values)` (no session.py call) | none |
| Stop | `ui_recording.stop` (`autoplay.player.cancel`, `Recording.cancel`) + `stop_playback` | `playing` |
| Play again | `play_code(code, bpm=loop_tempo)` | `playing`, `play_error`, `played_once` |
| Auto-play arrangement | `autoplay.build_cues(values)` + `autoplay.player.start` | `perf_error`, `playing` |
| Record loop (30 s) / arrangement | `recording.record_loop` / `recording.record_arrangement(values)` (background threads) | `perf_recording`, `perf_error`, `perf_was_busy` |
| Save WAV/MP3 | native macOS dialog (`save_dialog.save_as`) or browser download | `perf_save_message` |
| Save track (.py) / Download | `save_code(code, name, session)` / text download | `track_name` |
| Help ("Ask the guide") | `ask_help(session, question)` (builds a session if none) | `help_answer`, `help_error` |
| Usage panel | `session_usage(session)` | none |
| Taste / clear memory | `taste_profile(user_id)` / `clear_memory(user_id)` | `confirm_clear` |
| Developer settings (`DEV_MODE=true` only) | `ui/dev.py`: `settings.app_model_choices`, `tools.PLUGINS`, `prompts.effective_system_prompt` / `build_planner_prompt` (read-only prompt view). Settings go into the next `create_session` | `model`, `temperature`, `max_tokens`, `tool_<name>`, `applied_settings` |

## 3. `core/auth.py`

| Item | Detail |
|---|---|
| Functions | `register(username, password) -> user_id` (raises `AuthError`), `verify(username, password) -> user_id \| None`, `user_exists`, `validate_username`, `normalize_username`, `hash_password` |
| Hashing | PBKDF2-HMAC-SHA256, 210,000 iterations, 16-byte random salt, iterations stored per user, `hmac.compare_digest`; dummy hash for unknown users (timing) |
| Rules | user name 3-32 chars `[a-z0-9_-]`, lower-cased. Password 8-1024 chars |
| Storage | table `users` in the memory DB (same file as checkpoints), cached connection + `threading.Lock` |
| Login state | **No token, cookie or expiry in the backend.** `verify` just returns a string. Streamlit keeps it in `st.session_state.user_id` |
| user_id flow | `create_session(user_id=)` → `check_user_id` → `config["configurable"]["user_id"]` and `build_graph(user_id=)` (memory, tools such as `search_sounds`) → `sessions` rows → store namespaces `("user", <id>, loops\|recent\|openings)` and the Chroma `user_id` metadata. Never from LLM arguments |
| Ownership | `create_session(thread_id=)` raises `SessionAccessError` for another user's thread. `rename_session`/`delete_session` filter by `user_id` and return not-found. Not checked: `session_values`, `restore_session` (they take a thread_id/session without an owner check) |
| Rate limit | `core/rate_limit.py`, per `user_id`, 10 turns/min (env `RATE_LIMIT_PER_MINUTE`), in process memory |

## 4. Database

One SQLite file (`data/memory/checkpoints.sqlite`, env `RENARDO_MEMORY_DB`, WAL) plus a Chroma directory (`data/chroma`). Table list checked against the live file.

| Store | Table / collection | Columns / content |
|---|---|---|
| SQLite (own SQL) | `users` | user_id PK, password_hash, salt, iterations, created_at |
| SQLite (own SQL) | `sessions` | thread_id PK, title, created_at, updated_at, user_id, custom_title. Index `sessions_user(user_id, updated_at)`. Migration by `ALTER TABLE` in `memory/sessions.py:migrate` |
| SQLite (LangGraph `SqliteSaver`) | `checkpoints`, `writes` | thread_id, checkpoint_ns, checkpoint_id, blobs. The full graph state (messages, code, plan, section_codes, `usage`, `loop_bpm`, status) lives here |
| SQLite (LangGraph `SqliteStore`) | `store`, `store_migrations` | prefix (= namespace), key, value JSON, created_at, updated_at. Namespaces `user/<id>/loops` (kept loops incl. `rating`), `user/<id>/recent` (max 20), `user/<id>/openings` (max 30) |
| Chroma | `sounds`, `docs` | RAG library and Renardo docs (shared by all users, read-only at run time) |
| Chroma | `user_loops` | embeddings of kept loops, metadata incl. `user_id`, `thread_id`. Deleted in `clear_memory` |
| Files | `outputs/<name>.py`, temp dir `renardo-loop-agent-recordings-*` | saved tracks / recordings (temp, removed at exit) |

**Favorite flag for sessions:** add a column `favorite INTEGER NOT NULL DEFAULT 0` to `sessions`, in the same style as `custom_title` (`_SCHEMA` + a `_MIGRATE_FAVORITE` in `migrate()`). Add `session_index.set_favorite(thread_id, flag, user_id)`, which does not touch `updated_at` (like `rename`), a thin wrapper in `session.py`, and the field in `SessionInfo`. Do not put it in the checkpoint (that would create a graph write). Kept-loop favorites are a different thing: the `rating` field in `user/<id>/loops`.

## 5. State that must live between requests

| Object | Where today | Can it be rebuilt per request? |
|---|---|---|
| Compiled graph (`Session.graph`) | `st.session_state.session` | Yes: `create_session(thread_id=...)` rebuilds it from checkpointer + settings. Cost: graph compile + chat-model init each time |
| thread_id | `session.config` | Client sends it; ownership check via `sessions.user_id` |
| Interrupt payload | `st.session_state.payload` | **Yes**: `restore_session` reads `snapshot.interrupts[0]`. API can be stateless here |
| Chat history | `st.session_state.messages` | Mostly (`history_from_messages`); the Keep-rating markers (`rate_code`) and `info` lines are UI-only |
| Session settings (model, tone, explanation, tools, temperature, max_tokens, play_enabled) | `applied_settings` | **No**: not stored in the checkpoint (only `usage` and `play_enabled` in state). Client must resend them or the API must store them (open question) |
| UsageTracker | in `Session` | Restored from the checkpoint `usage`. Help-question cost is lost on rebuild if no graph run follows |
| Playback state | **Process-global**: `playback._last_played` (+ `RLock`), `runner_provider` (one Renardo subprocess), `autoplay.player` (one thread + cancel Event), `recording._latest` | No: must stay in the API process. `playing`, `played_once`, `preview`, `perf_recording` are only UI mirrors |
| Locks | `playback._lock` (RLock), `AutoPlayer._lock`, `RunnerProvider._lock`, db/auth/sessions module locks, `UsageTracker._lock`, rate-limiter lock | Process-local. **No per-thread_id lock** (Streamlit serializes one browser session; an API must add one) |
| Rate-limit counters | in-memory per user | Reset on restart; per process |

## 6. Risks for an API

| Risk | Detail | Mitigation idea |
|---|---|---|
| Blocking calls | `run_until_interrupt` is synchronous and can take minutes (LLM + tool rounds). `playback.play` holds the RLock while sending to the runner (runner start waits up to 15 s; `server_running` up to 0.5 s; recording start waits up to 5 s, stop up to 10 s; `AutoPlayer.cancel` joins 5 s). PBKDF2 210k rounds blocks ~0.1 s CPU | Plain `def` endpoints (threadpool) or `run_in_threadpool`; no `async def` calling these directly |
| Live progress | Streamlit shows events via `on_event` callback inside the run | Use `on_event` with a queue for SSE, or return events at the end |
| Global module state | `playback._last_played`, `runner_provider`, `autoplay.player`, `recording._latest`, `variation.variation_rng`, `tools.sound_rng` (`set_seed` is global), db/auth/sessions connection caches, `_checkpointers`/`_stores` | Run **one worker process** (`--workers 1`) |
| Single SuperCollider / Renardo | One runtime for the whole process: user B's play replaces user A's loop; Stop stops everybody; `last_played` is not per user | Fine for local single-user use; for multi-user add an "audio owner" lock or restrict to one active user |
| Threads | `AutoPlayer` and `Recording` use daemon threads started from the request thread; the recording result is read by polling `done` Event. `recording._latest` is the "newest take of the process" | Expose status endpoints; do not tie lifetime to a request |
| Concurrent runs on one thread_id | Two requests on the same thread can corrupt the checkpoint order (`run_until_interrupt` has no lock) | `dict[thread_id, Lock]` or 409 while a run is active |
| Streamlit-specific code in session.py | Only `escape_label` / `session_label` (Markdown escaping and emoji for a Streamlit button label). No `st` import. Comments reference "Streamlit" in `db.py` (`check_same_thread=False`) and `rate_limit.py` | Return raw fields for the API (title, custom_title, mode, stage, date) and do not call `session_label` |
| Desktop-only features | `save_dialog.py` (osascript on the server's Mac, up to 600 s), `save_code` writes to the server's `outputs/`, recordings are temp files on the server | Replace by `GET` file download endpoints; keep the dialog out of the API |
| Auth | No token/expiry; passwords sent in the clear (needs HTTPS locally/prod); no brute-force limit on `verify` | JWT or signed session cookie; rate-limit login |
| Unchecked owner | `restore_session`, `session_values`, `play_section`, `final_state` take a thread/session without owner check | Resolve the `Session` in one dependency that checks ownership |
| Errors as strings | Many functions return `"OK: ..."`/`"ERROR: ..."` instead of raising | Map in the API layer (`is_error`, `is_code_error`) to 4xx/5xx |
| Import order | `import renardo_loop_agent` loads `.env` before LangChain (LangSmith reads env once) | Import it first in the FastAPI module |
| Exceptions to map | `LLMConfigError`, `SessionAccessError`, `RateLimitExceededError` (429, has `retry_after`), `BudgetExceededError`, `GraphRecursionError`, `pydantic.ValidationError`, `AuthError`, `sqlite3.Error` | Exception handlers |

## 7. Draft endpoints

All under `/api/v1`. Every route except register/login needs the user from the token (`user_id`).

| Method | Path | Purpose | Wraps |
|---|---|---|---|
| POST | `/auth/register` | create account | `auth.register` |
| POST | `/auth/login` | check password, issue token | `auth.verify` |
| POST | `/auth/logout` | stop music (optional), drop token | `stop_playback` |
| GET | `/sessions` | list own sessions (+ mode, stage, favorite) | `list_sessions` + `session_values`/`arrangement_stage` |
| POST | `/sessions` | create (settings in body) | `create_session` |
| GET | `/sessions/{id}` | history, pending payload, status, arrangement progress | `create_session(thread_id)` + `restore_session` |
| PATCH | `/sessions/{id}` | rename, favorite (new) | `rename_session`, new `set_favorite` |
| DELETE | `/sessions/{id}` | delete | `delete_session` |
| POST | `/sessions/{id}/messages` | chat prompt or feedback (loop) | `continue_input`/`start_input`/`feedback_resume` + `run_until_interrupt` |
| POST | `/sessions/{id}/decision` | `play\|copy\|keep\|reject` + comment | `confirm_resume` + `run_until_interrupt` |
| POST | `/sessions/{id}/rating` | 1-5 stars for a kept loop | `rate_loop` |
| POST | `/sessions/{id}/arrangement` | start (style, minutes, bpm) | `start_arrangement` |
| POST | `/sessions/{id}/plan` | approve / edit / reject | `plan_approve`/`plan_edit`/`plan_reject` (+ `check_plan_edit`) |
| POST | `/sessions/{id}/plan/validate` | check an edited plan without LLM | `check_plan_edit` |
| POST | `/sessions/{id}/sections/retry` | retry a failed section | `retry_section` |
| GET | `/sessions/{id}/arrangement/export?format=json\|py` | export | `export.build_export_json/_py` |
| POST | `/playback/play` | play code (+ bpm) | `play_code` |
| POST | `/sessions/{id}/sections/{n}/play` | play accepted section | `play_section` |
| POST | `/playback/stop` | stop everything | `stop_playback` + `autoplay.player.cancel` |
| GET | `/playback/status` | runtime up, last played code, autoplay status, recording status | `runtime_running`, `last_played_code`, `autoplay.player.status`, `recording.latest` |
| POST | `/sessions/{id}/autoplay` | auto-play arrangement | `autoplay.build_cues` + `player.start` |
| POST / GET | `/recordings`, `/recordings/{id}/files/{wav\|mp3}` | record loop / arrangement, download | `recording.record_loop/_arrangement`, file response |
| POST | `/tracks` | save to `outputs/` | `save_code` |
| POST | `/help` | ask the guide | `ask_help` |
| GET | `/sessions/{id}/usage` | tokens, cost, budget | `session_usage` |
| GET / DELETE | `/memory/taste`, `/memory` | taste profile / clear memory | `taste_profile`, `clear_memory` |
| GET | `/config` | models, tones, explanation levels, tool switches, arrangement styles | `settings`, `prompts`, `load_templates` |

**Open questions**
1. Session settings: store them (new `sessions` column or JSON) or have the client resend them on every call?
2. Streaming progress (SSE/WebSocket with `on_event`) or a single response after the run? A run can take minutes.
3. Auth format: JWT in header or HttpOnly cookie? Token lifetime? Brute-force protection on login?
4. Is the API meant for one local user (shared SuperCollider is fine) or several users (needs an audio lock)?
5. Recordings and track saves: serve files via download, and who deletes them? The macOS dialog has no API equivalent.
6. `DEV_MODE` settings (model, temperature, tools): which of them does the Next.js UI expose, and who may use them?
7. Per-thread run lock: reject (409) or queue a second request on the same thread?
8. Should `ask_help` without an open session create a (hidden) session, as Streamlit does, or use a separate usage budget?
9. Favorite: sessions only, or kept loops too (`rating` already exists)? Sort favorites first in the list?
10. Rename `agent/session.py` functions that return `"OK:/ERROR:"` strings, or only wrap them in the API?
