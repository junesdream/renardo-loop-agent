# v2 API design (FastAPI, `/api/v1`)

Final design, based on `docs/v2/api-inventory.md` section 7. No code exists yet. Agent logic and the names in `agent/session.py` stay unchanged. Paths are under `src/renardo_loop_agent/`.

## 1. Decisions applied

| # | Decision | Consequence |
|---|---|---|
| 1 | Settings are stored per session in `sessions.settings` (JSON) | Client sends them once in `POST /sessions`; every later request rebuilds the `Session` from the stored JSON |
| 2 | One JSON response after the run, no SSE | Run endpoints return events + full state at the end. All endpoints are plain `def` (threadpool) |
| 3 | JWT in an httpOnly cookie | PyJWT HS256, secret `JWT_SECRET` (.env, at least 32 chars, app refuses to start without it), 7 days, no refresh. Login limit 5 failed attempts / 5 min per username (in memory) |
| 4 | One local user at a time, uvicorn `--workers 1` | Process-global playback, locks and counters are acceptable (see limitations) |
| 5 | Files via download endpoints | `FileResponse` for recording files, attachment responses for exports and `.py`. Only the latest take per user is kept in memory; a new take discards the previous one (`recording.discard`, temp files only). Files saved to `outputs/` (`POST /tracks`) are never deleted by the API |
| 6 | Developer settings for every logged-in user | `DEV_MODE` is ignored by the API; settings are validated server-side |
| 7 | Per-session run lock | A second graph run on the same session gets 409 `session_busy` |
| 8 | Help without open session creates a hidden session | `POST /help` without `session_id` creates one with an empty title (hidden in the list, like Streamlit) and returns its id. The help cost is saved to that session and counts toward its budget (step 1.6c, section 4) |
| 9 | Favorite on sessions only | `GET /sessions`: favorites first, then `updated_at` descending |
| 10 | `agent/session.py` names stay | The API layer (`errors.py`) turns `"OK:"`/`"ERROR:"` strings and exceptions into HTTP codes |
| 11 | One ownership dependency | `get_owned_session(session_id)` in `deps.py` (returns the `SessionInfo`; alias `OwnedSession`): 404 `session_not_found` if the session is missing or belongs to another user (never 403). `build_session` in `session_settings.py` then opens the agent session from the stored settings |
| 12 | Shared defaults, no duplication | New `core/ui_defaults.py` (no Streamlit import) holds the default settings and the arrangement ranges; `ui/*` and `api/session_settings.py` both import it (step 1.5, section 4) |

Common to all endpoints except `register` and `login`: 401 `not_authenticated` without a valid cookie. Every `{id}` route: 404 `session_not_found`. Request bodies are JSON; invalid bodies give 422 `validation_error`. Run endpoints (marked **run**) also give 409 `session_busy`, 429 `rate_limited` (with `Retry-After`) and 503 `llm_not_configured`.

## 2. Endpoints

`RunOut` is the result of a graph run (section 3). Step column = phase step.

| Method | Path | Request body | Response | Status codes | Wraps | Step |
|---|---|---|---|---|---|---|
| POST | `/auth/register` | `RegisterIn` | `UserOut` + cookie | 201, 409 `username_taken`, 422 | `auth.register` | 1.4 |
| POST | `/auth/login` | `LoginIn` | `UserOut` + cookie | 200, 401 `invalid_credentials`, 429 `login_rate_limited` | `auth.verify` | 1.4 |
| POST | `/auth/logout` | none | empty, cookie cleared | 204 | `playback_ops.stop_all` (best effort; only with a valid cookie) | 1.4, 1.6a |
| GET | `/auth/me` | none | `UserOut` | 200, 401 | JWT only | 1.4 |
| GET | `/config` | none | `ConfigOut` | 200 | `ui_defaults` (defaults, ranges), `settings.app_model_choices`, `prompts.TONES`, `tools.PLUGINS`, `load_templates` | 1.5 |
| GET | `/sessions?limit=50` | none | `list[SessionSummary]` (untitled hidden) | 200 | `list_sessions` (favorites first), `session_values`, `arrangement_stage` | 1.5 |
| POST | `/sessions` | `SessionCreateIn` | `SessionDetail` | 201, 422, 503 | `create_session`, `set_settings` (new) | 1.5 |
| GET | `/sessions/{id}` | none | `SessionDetail` | 200, 404, 503 | `create_session(thread_id=)`, `restore_session`, `plugin_actions`, `session_usage` | 1.5 |
| PATCH | `/sessions/{id}` | `SessionPatchIn` (title, favorite, settings) | `SessionSummary` | 200, 404, 409 `session_busy` (settings only), 422 | `rename_session`, `set_favorite` (new), `session_index.set_settings` (new) | 1.5 |
| DELETE | `/sessions/{id}` | none | empty | 204, 404, 409 `session_busy` | `delete_session` | 1.5 |
| POST | `/sessions/{id}/messages` | `MessageIn` | `RunOut` | 200, 404, 409 `action_pending` / `wrong_mode`, 422, 429, 503 | **run**: `feedback_resume`, `section_feedback`, `continue_input`, `start_input`, `run_until_interrupt` | 1.6a |
| POST | `/sessions/{id}/decision` | `DecisionIn` | `RunOut` | 200, 404, 409 `no_decision_pending`, 422 `use_playback_play`, 429 | **run**: `confirm_resume`, `run_until_interrupt` | 1.6a |
| POST | `/sessions/{id}/rating` | `RatingIn` | `MessageOut` | 200, 404 `loop_not_kept`, 422 | `rate_loop` | 1.6a |
| POST | `/playback/play` | `PlayIn` | `MessageOut` | 200, 403 `play_disabled`, 409 `no_code`, 422 `code_error`, 503 `audio_unavailable` | `final_state`, `loop_tempo`, `play_code` | 1.6a |
| POST | `/playback/stop` | none | `MessageOut` | 200, 503 `audio_unavailable` | `stop_playback`, `autoplay.player.cancel`, recording cancel | 1.6a |
| GET | `/playback/status` | none | `PlaybackStatusOut` | 200 | `runtime_running`, `last_played_code`, `autoplay.player.status` | 1.6a |
| POST | `/tracks` | `TrackIn` | `MessageOut` | 201, 403 `tool_disabled`, 409 `no_code`, 422 | `final_state`, `loop_tempo`, `with_tempo`, `save_code` | 1.6a |
| GET | `/sessions/{id}/track?name=loop` | none | `.py` attachment | 200, 404, 409 `no_code` | `final_state`, `with_tempo`, `sanitize_track_name` | 1.6a |
| GET | `/sessions/{id}/usage` | none | `UsageOut` | 200, 404 | `session_usage` | 1.6a |
| POST | `/sessions/{id}/arrangement` | `ArrangementStartIn` | `RunOut` | 200, 404, 409 `session_not_empty`, 422, 429, 503 | **run**: `start_arrangement` | 1.6b |
| POST | `/sessions/{id}/plan` | `PlanActionIn` | `RunOut` | 200, 404, 409 `no_plan_pending`, 422 `invalid_plan` (edit; `details.errors`), 429 | **run**: `plan_approve`, `plan_edit`, `plan_reject` | 1.6b |
| POST | `/sessions/{id}/plan/validate` | `PlanValidateIn` | `PlanValidateOut` | 200, 404, 422 | `check_plan_edit` | 1.6b |
| POST | `/sessions/{id}/sections/retry` | `RetryIn` | `RunOut` | 200, 404, 409 `no_failed_section`, 429 | **run**: `retry_section` | 1.6b |
| POST | `/sessions/{id}/sections/{index}/play` | none (`index` 0-based) | `MessageOut` | 200, 404, 409 `section_not_ready`, 422 `code_error`, 503 | `play_section` | 1.6b |
| POST | `/sessions/{id}/autoplay` | none | `AutoplayOut` (`PlaybackStatusOut` + `notes`: finished sections it skips) | 202, 404, 409 `busy` / `nothing_to_play`, 503 `audio_unavailable` | `arrangement_values`, `autoplay.build_cues`, `autoplay.player.start` | 1.6b |
| GET | `/sessions/{id}/arrangement/export?format=json\|py` | none | attachment | 200, 404, 409 `no_arrangement`, 422 | `arrangement_values`, `export.build_export_json` / `build_export_py` / `default_name` | 1.6b |
| POST | `/recordings` | `RecordingStartIn` | `RecordingOut` | 202, 404, 409 `busy` / `nothing_playing`, 503 | `recording.discard` (previous take), `recording.record_loop`, `recording.record_arrangement` | 1.6c |
| GET | `/recordings/{rid}` | none | `RecordingOut` | 200, 404 `recording_not_found` | in-memory registry | 1.6c |
| POST | `/recordings/{rid}/stop` | none | `RecordingOut` | 200, 404 | `Recording.cancel` | 1.6c |
| GET | `/recordings/{rid}/files/{ext}` | none | `FileResponse` (wav, mp3, m4a, aiff) | 200, 404, 409 `recording_not_finished` | `RecordingResult.files` | 1.6c |
| POST | `/help` | `HelpIn` | `HelpOut` | 200, 403 `budget_exceeded`, 404, 422, 503 | `create_session` (hidden), `ask_help` (saves usage, see section 4) | 1.6c |
| GET | `/memory/taste` | none | `TasteOut` | 200 | `taste_profile` | 1.6c |
| DELETE | `/memory` | none | `MessageOut` | 200, 500 | `clear_memory` | 1.6c |

Dispatch rules that Streamlit keeps in the UI and the API must enforce:
- `/messages`: pending `feedback` (loop) → `feedback_resume` (`"done"` ends it); pending `feedback` (arrangement) → `section_feedback`; no pending interrupt in a loop session → `continue_input`, else `start_input(text, play_enabled)`; if the last run was cut off while handling the same text (failed before the graph reached a stop, next node still pending) the text is a retry: the graph continues from its checkpoint (input `None`, counted by the rate limit), so the message is in the history once; arrangement session without a feedback interrupt, or any pending `confirm`/`plan`/`section_failed` → 409.
- `/decision`: in a loop session `play` is rejected (422 `use_playback_play`, the preview does not resume the graph); in an arrangement `play` resumes the graph, which plays the section.
- `/playback/play` plays the session's current code with the loop tempo; it takes no code from the client.
- Arrangement (1.6b): `/arrangement` only in an empty session (no mode, messages or plan: else 409 `session_not_empty`; a planner that failed needs a new session, as in Streamlit); `/plan` and `/sections/retry` only while the matching interrupt (`plan` / `section_failed`) is pending; an edit is checked with `check_plan_edit` first (422 `invalid_plan`, nothing is sent); section play only for an accepted section (0-based `index`, else 409 `section_not_ready`); auto-play needs a finished section and an idle runtime (409 `nothing_to_play` / `busy`) and is stopped with `/playback/stop`; export needs a plan (409 `no_arrangement`). Section play, auto-play and export read the saved checkpoint, so they need no LLM key and are not gated by the `play_code` switch (like Streamlit).
- Run endpoints take the per-session lock (`locks.py`, non-blocking). `DELETE` also takes it.

## 3. Pydantic schemas (`api/schemas/`)

| Step | Schema | Fields |
|---|---|---|
| all | `ErrorResponse` | `error: ErrorBody{code, message, details?}` |
| all | `MessageOut` | `message: str` (text after `OK:`) |
| 1.4 | `RegisterIn`, `LoginIn` | `username: str`, `password: str` (lengths checked by `auth`) |
| 1.4 | `UserOut` | `user_id: str` |
| 1.5 | `SessionSettings` | `model: str`, `temperature: float` (0.0-1.0), `max_tokens: int` (256-16384), `explanation: "short"\|"detailed"`, `tone: "formal"\|"friendly"\|"concise"`, `tools: list[str]` (core switches + plugins; `play_enabled` = `"play_code" in tools`) |
| 1.5 | `SessionCreateIn` | `settings: SessionSettings \| None` (missing fields use defaults) |
| 1.5 | `SessionSettingsIn` | every `SessionSettings` field optional (missing or null = unchanged); unknown fields give 422. Model and tool names are checked in `session_settings.py` |
| 1.5 | `SessionPatchIn` | `title: str \| None` (`""` resets, absent = unchanged), `favorite: bool \| None`, `settings: SessionSettingsIn \| None` (merged into the stored settings); at least one field |
| 1.5 | `UsageOut` | `input_tokens`, `output_tokens`, `cost_usd`, `calls`, `budget_usd`, `exceeded`, `model` (used by `SessionDetail`; also by `/usage` in step 1.6a) |
| 1.5 | `SessionSummary` | `id`, `title`, `custom_title`, `favorite`, `mode: "loop"\|"arrange"\|null`, `stage: str \| null` (arrangement), `created_at`, `updated_at` |
| 1.5 | `ChatMessage` | `role`, `text`, `code?`, `note?`, `info?: bool` |
| 1.5 | `PluginActionOut` | `name`, `label`, `message`, `help` |
| 1.5 | `SessionDetail` | `SessionSummary` + `settings`, `messages: list[ChatMessage]`, `payload: dict \| null`, `status`, `last_error`, `arrangement: dict \| null`, `plugin_actions`, `usage: UsageOut` |
| 1.5 | `ModelOut` | `id`, `label`, `input_usd_per_m`, `output_usd_per_m`, `supports_temperature`, `known` (in the price table), `default` |
| 1.5 | `ToolOut` | `name`, `description`, `plugin: bool`, `llm_tool`, `default_enabled` |
| 1.5 | `StyleOut` | `name`, `default_bpm` |
| 1.5 | `RangeOut` | `min`, `max`, `step?`, `default?` |
| 1.5 | `ConfigOut` | `models`, `default_settings`, `tones`, `explanation_levels`, `tools`, `temperature_range`, `max_tokens_range`, `arrangement{styles, minutes_range, bpm_range}`, `kick_rules` |
| 1.6a | `MessageIn` | `text: str` (non-empty) |
| 1.6a | `DecisionIn` | `decision: "play"\|"copy"\|"keep"\|"reject"`, `comment: str \| None` |
| 1.6a | `EventOut` | `node`, `kind`, `text` |
| 1.6a | `RunOut` | `session_id`, `status`, `last_error`, `payload`, `events: list[EventOut]`, `infos: list[str]`, `messages: list[ChatMessage]` (full history after the run), `arrangement`, `usage` |
| 1.6a | `RatingIn` | `code: str`, `stars: int` (1-5) |
| 1.6a | `PlayIn` | `session_id: str` |
| 1.6a | `TrackIn` | `session_id: str`, `name: str` |
| 1.6a | `AutoplayStatusOut`, `PlaybackStatusOut` | `runtime_running`, `last_played_code`, `autoplay{running, label, elapsed, total, error, cancelled}`, `recording: RecordingStateOut \| null` (1.6a: `running`, `done`, `cancelled`, `error` of the newest take; 1.6c replaces it by `RecordingOut` with id and files) |
| 1.6b | `ArrangementStartIn` | `style: str`, `minutes: float` (3-10), `bpm: int \| null` (100-180), `message: str = ""` |
| 1.6b | `PlanActionIn` | `action: "approve"\|"edit"\|"reject"`, `plan: dict \| null` (required for edit: the whole plan with style, bpm, minutes and sections; the API does not remove a kick from a `none` section, the plan check reports it), `comment: str \| null` |
| 1.6b | `PlanValidateIn`, `PlanValidateOut` | `plan: dict` / `valid: bool`, `errors: list[str]` |
| 1.6b | `RetryIn` | `comment: str \| null` |
| 1.6c | `RecordingStartIn` | `kind: "loop"\|"arrangement"`, `session_id: str \| null` (required for arrangement) |
| 1.6c | `RecordingOut` | `id`, `kind`, `running: bool`, `done: bool`, `cancelled`, `error`, `warnings`, `files: list[{ext, name, url}]` |
| 1.6c | `HelpIn`, `HelpOut` | `question: str`, `session_id: str \| null` / `answer: str`, `session_id: str` |
| 1.6c | `TasteOut` | `kept_count`, `top_styles: list[{name, count}]`, `top_instruments: list[{name, count}]`, `empty` |

## 4. Module layout (`api/`, each file under 300 lines)

| File | Content |
|---|---|
| `app.py` | `create_app()`, `app = create_app()`, `import renardo_loop_agent` first (loads `.env`), logging, CORS (`CORS_ORIGINS`, credentials), router includes, exception handlers. Start: `uvicorn renardo_loop_agent.api.app:app --workers 1` |
| `deps.py` | `get_current_user` / `CurrentUser` (cookie → user_id), `get_owned_session` / `OwnedSession` (404 check, returns `SessionInfo`) |
| `auth.py` | JWT encode/decode, cookie set/clear, `LoginLimiter` (5 / 300 s per normalized username, purges expired entries, capped size) |
| `errors.py` | `ApiError`, `ErrorResponse` handlers, `ok_or_raise` (translation of `OK:`/`ERROR:` strings), handlers for `LLMConfigError` (503) and `SessionAccessError` (404) (section 6) |
| `locks.py` | `session_locks.hold(thread_id)`: a set of busy ids, non-blocking, 409 `session_busy` (step 1.5: DELETE and settings changes; step 1.6: the run endpoints) |
| `session_views.py` | `summary_of`, `detail_of`: build `SessionSummary` / `SessionDetail` from the index entry and the saved state |
| `runner.py` | `send_message`, `decide` (take the session lock, open the session with its stored settings, pick the graph input from the pending interrupt) and `run(session, graph_input)`: calls `run_until_interrupt`, maps failures to `status` (`failed` / `budget_exceeded`, still 200; `RateLimitExceededError` goes to the 429 handler), then `restore_session` and builds `RunOut` |
| `results.py` | `play_result_or_raise`, `rating_result_or_raise`, `save_result_or_raise`: the `OK:` / `ERROR [code]:` / `ERROR:` strings of `session.py` to `ApiError` |
| `arrangement_ops.py` | `start`, `answer_plan`, `retry_section` (lock, open session, check the pending interrupt, `runner.run`) and the reads from the saved checkpoint: `play_section`, `start_autoplay` (no graph, no LLM key) |
| `playback_ops.py` | process-wide `stop_all` (recording, auto-play, players) and `status`; also used by logout |
| `session_settings.py` | `effective_settings` (defaults + stored), `resolve_settings` (validation: model, tools, canonical tool order, temperature rounded to 0.1), `build_session` (arguments of `create_session`, as the Streamlit sidebar derives them). Defaults and ranges come from `core/ui_defaults.py`. Does not import `ui/*` (those import Streamlit) |
| `recordings_registry.py` | In-memory `dict[user_id, Recording]`: the latest take per user (the API counterpart of Streamlit's "latest take per browser session"). `start()` calls `recording.discard(previous)` first, then registers the new take. The recording `id` is the take's file stem; an older id gives 404 `recording_not_found` |
| `routers/auth.py`, `config.py`, `sessions.py`, `chat.py` (messages, decision, rating), `playback.py` (play, stop, status, tracks, track download, usage), `arrangement.py` (arrangement, plan, retry, section play, autoplay, export), `recordings.py`, `help.py`, `memory.py` | One `APIRouter` per area, thin: parse, call, translate |
| `schemas/common.py`, `auth.py`, `sessions.py`, `agent.py` (messages, decisions, `RunOut`), `playback.py`, `arrangement.py`, `recordings.py`, `config.py`, `memory.py` | Pydantic models of section 3 |

### Changes to existing code (outside `api/`)

| Step | File | Change |
|---|---|---|
| 1.5 | `core/ui_defaults.py` (new, no `streamlit` import) | Moved out of `ui/*`: `default_settings()`, `default_tools()`, `model_options()`, `TOOL_HELP` (from `ui/dev.py`); `MIN_MINUTES`/`MAX_MINUTES`/`DEFAULT_MINUTES`, `MIN_BPM`/`MAX_BPM` (from `ui/arrangement.py`). New: `DEFAULT_EXPLANATION`, `TEMPERATURE_RANGE`/`TEMPERATURE_STEP`, `default_session_settings()` (adds tone and explanation). Plugin switches are read from `agent.tools.PLUGINS` inside the functions; nothing in `agent/` imports this module, so there is no cycle |
| 1.5 | `ui/dev.py`, `ui/arrangement.py`, `app.py` | Import these values from `core/ui_defaults.py` instead of defining them (`ui/dev.py` re-exports the moved names); behavior unchanged. `api/session_settings.py` and `api/routers/config.py` import the same module |
| 1.5 | `memory/sessions.py`, `agent/session.py` | `favorite` and `settings` columns, `set_favorite`, `set_settings`, `list_sessions(favorites_first=)` (section 5). `agent/session.py` gets `set_favorite` (same result strings as `rename_session`) and the `favorites_first` flag of `list_sessions`; no existing name changes |
| 1.6c | `agent/session.py: ask_help` | After the LLM call and `usage.record(response)`, save `tracker.snapshot()` to the checkpoint of the help session (`graph.update_state(config, {"usage": snapshot})`), so `create_session(thread_id=)` restores it and `usage.check()` counts it. The `/help` route holds the per-session run lock for this write (409 `session_busy` if a run is active). To verify first: `update_state` on a thread without a checkpoint and on a thread with a pending interrupt; if either misbehaves, store the extra usage in a small `sessions` column instead. Streamlit gets the same fix |

New dependencies in `pyproject.toml`: `fastapi`, `uvicorn`, `PyJWT`. New .env keys: `JWT_SECRET` (required), `CORS_ORIGINS` (default `http://localhost:3000`), `COOKIE_SECURE` (default false for localhost). Next.js should call the API through a same-origin rewrite where possible.

Cookie: name `rla_token`, `HttpOnly`, `SameSite=Lax`, `Path=/`, `Max-Age=604800`, `Secure` only with `COOKIE_SECURE=true`. JWT claims: `sub` (user_id), `iat`, `exp`. Logout only clears the cookie.

## 5. Database migrations

Both are additive and run in `memory/sessions.py:migrate()` (guarded by `PRAGMA table_info`, like `user_id` and `custom_title`). Streamlit keeps working.

| Change | SQL | Code that goes with it |
|---|---|---|
| Favorite | `ALTER TABLE sessions ADD COLUMN favorite INTEGER NOT NULL DEFAULT 0` | `SessionInfo.favorite`, `session_index.set_favorite(thread_id, flag, user_id)` (does not change `updated_at`), `list_sessions(..., favorites_first=False)` |
| Settings | `ALTER TABLE sessions ADD COLUMN settings TEXT` (JSON, NULL = current defaults) | `SessionInfo.settings`, `session_index.set_settings(thread_id, settings, user_id)` |
| Index | `CREATE INDEX IF NOT EXISTS sessions_user_fav ON sessions (user_id, favorite, updated_at)` | Order: `favorite DESC, updated_at DESC, created_at DESC, rowid DESC` |

Stored settings JSON: `{"model", "temperature", "max_tokens", "explanation", "tone", "tools"}`. Unknown keys are ignored on read; unreadable JSON counts as NULL. Implemented in step 1.5 (`memory/sessions.py`: columns in `_SCHEMA` and `migrate()`, which is idempotent) with the thin `set_favorite` wrapper in `agent/session.py`. `users`, checkpoints, store and Chroma are untouched.

## 6. Error format

Every error uses one shape (including FastAPI validation errors and unhandled exceptions → 500 `internal_error`, details only in the log):

```json
{"error": {"code": "session_busy", "message": "A run is already active on this session.", "details": null}}
```

`details` holds extra data: `retry_after` for 429, the field list for 422.

| Source | HTTP | `code` |
|---|---|---|
| `play_code`/`play_section` → `ERROR [code]: ...` (`is_code_error`) | 422 | `code_error` |
| `ERROR: ...` environment error (SuperCollider not running, runtime not ready, timeout) | 503 | `audio_unavailable` |
| `SAVE_TRACK_OFF`, play switched off | 403 | `tool_disabled`, `play_disabled` |
| `SESSION_NOT_FOUND` | 404 | `session_not_found` |
| `rate_loop` "not in your kept loops" | 404 | `loop_not_kept` |
| `section N has no accepted code yet` | 409 | `section_not_ready` |
| other `ERROR:` of `save_code` | 422 | `save_failed` |
| other `ERROR:` of `clear_memory` | 500 | `internal_error` |
| `AuthError` (`TAKEN` constant / other) | 409 / 422 | `username_taken` / `validation_error` |
| `LLMConfigError` | 503 | `llm_not_configured` |
| `SessionAccessError` | 404 | `session_not_found` |
| `RateLimitExceededError` | 429 + `Retry-After` | `rate_limited` |
| `BudgetExceededError` outside a run (`/help`) | 403 | `budget_exceeded` |
| `pydantic.ValidationError` (arrangement) | 422 | `validation_error` |
| run in progress / pending action / wrong mode | 409 | `session_busy`, `action_pending`, `wrong_mode` |

Failures **inside** a run (`BudgetExceededError`, `GraphRecursionError`, provider errors via `provider_error_message`, other exceptions) return 200 with `RunOut.status` `budget_exceeded` or `failed` and `last_error`, like Streamlit: the session stays usable and the state is saved. Only refusals before the graph runs (rate limit, busy, validation, config) are HTTP errors. `RunOut.status` otherwise follows `restore_session`: `awaiting_confirm`, `awaiting_feedback`, `awaiting_plan`, `section_failed`, or the graph status (`done`, `arrangement_done`, ...).

## 7. Known limitations

| Area | Limitation |
|---|---|
| Single user | One uvicorn worker, one Renardo/SuperCollider runtime. Playback, autoplay and recording are process-global: any logged-in user can stop or replace another's music. Locks, login limiter and rate limiter are in memory |
| Long runs | Run endpoints block for seconds to minutes; no progress until the end. A disconnecting client does not cancel the run, and the session lock stays held until it ends. The proxy timeout must be long (5 min or more) |
| Auth | A JWT cannot be revoked before it expires (logout only clears the cookie). No refresh. The login limit is per username (a stranger can lock a user out for 5 min), is lost on restart, and registration is not limited. `Secure` cookie needs HTTPS (`COOKIE_SECURE`) |
| Settings | Stored per session; `PATCH /sessions/{id}` may change them later (it needs the session lock, so not during a run), and the change applies from the next request on. `temperature` is rounded to 0.1. Sessions created before v2 (NULL) use today's defaults, which may differ from the original. Every user may pick any listed model and any tools; only the per-session budget (`MAX_SESSION_COST_USD`) and the turn rate limit bound the cost |
| Help | Until step 1.6c is done, `ask_help` cost is held in the request's `UsageTracker` only. After it, the cost is saved and budgeted, but `/help` returns 409 while a run is active on that session. Hidden help sessions stay as empty-title rows |
| Opening sessions | `GET /sessions/{id}` and all run endpoints rebuild graph and chat model per request and need a configured API key, even to read history |
| Sessions list | Reads one checkpoint per entry (same as Streamlit); empty untitled sessions are never cleaned |
| Files | No native Save dialog. `POST /tracks` writes to the server's `outputs/`; the API never deletes those files. Only the latest recording per user exists: starting a new one discards the previous take, so the client must download a take before it records again. Takes live in the process temp folder and are removed at process exit |
| Code reuse | `ui/*` imports Streamlit, so the API must not import it. Shared defaults and ranges live in `core/ui_defaults.py` (step 1.5); `api/` imports nothing from `ui/` |
| Payloads | `RunOut.messages` returns the full history every time; `payload` and `arrangement` are untyped dicts (same as the graph produces) |
