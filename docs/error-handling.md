# 🧯 Error handling

Moved from the README (docs restructure after the Sprint 3 review). Back to the [README](../README.md).

No error ends in a traceback in the UI; unexpected exceptions are logged with their traceback in
the terminal and shown as a short error.

| Error | What the user sees | Retry |
|---|---|---|
| Code guard rejects a proposal (syntax, blocked name, invented synth) | Nothing at first: the problems go back to the LLM | Automatic, max 3 attempts per proposal; then "The agent stopped: …" with the reason |
| Every attempt of a turn only repeats a recent loop (duplicate check) | An info box: "No new variation found - your current loop stays. Try describing the change more specifically, e.g. add a clap on 2 and 4."; the loop from before stays and plays | No error status: back to the feedback state, the next message starts a new turn ([Step 59](decisions.md#step-59-kick-rhythm-check-and-no-dead-end-on-duplicates)) |
| The kick is not exactly one hit per beat (four_on_floor, e.g. `play("V", dur=1/4)`) | The repaired kick plus the line "🔧 Kick fixed: one kick per beat" | No retry: repaired in code (same kick character, one-character pattern, `dur=1`), no attempt counted |
| Renardo runtime error on ▶ Play | The error on the proposal; the LLM gets Renardo's message | Automatic, counts as an attempt (max 3) |
| SuperCollider not running | "SuperCollider server is not running – run Renardo.start; …" on the proposal card; nothing is sent, not even the tempo | No; start SuperCollider, then ▶ Play again |
| Model blocked by the provider (404 / 403) | "The model … is blocked by the provider for this API key … Choose another model" | No; choose another model. The evaluation's preflight stops before any run |
| Rate limit (429) | "The provider is rate-limiting … Wait a moment and try again." | No agent retry (only the OpenAI client's built-in short retries); send the message again |
| Session budget used up | The budget message; the session stops before the next LLM call, nothing is sent | No; start a new session (the budget is per session) |
| Unsupported genre (e.g. "polka") | Fixed message with the supported styles, no LLM call | No attempt counted; the session waits for a techno request |
| Recording not started (sclang did not confirm within 5 s) | "SuperCollider did not start the recording …", before any music plays | No; restart SuperCollider (`Renardo.start;` once) and the app, then ⏺ Record again |
| Save dialog cancelled | "Not saved (cancelled)." | The take stays until the next recording; press Save again |
| A proposal moves a named instrument the wrong way ("hats quieter" → amp up) | The fixed value plus the line "🔧 Direction fixed: …" | No retry: fixed in code from the old value, no attempt counted |
| A proposal changes instruments the comment did not ask for (also the players named only as context in *add …*) | The requested change, the other players as before, and the line "🔒 Unchanged (not requested): …" | No retry when the requested change is there; otherwise one fix hint, then the restore |
| A direction-only request (*"mach die Hi-Hats etwas leiser"*) also changes pattern, `dur`, sample … | Only the target value changed, the line "🔒 Unchanged - not requested: h1 pattern, dur, sample"; no explanation text | No retry: reset in code with the per-parameter merge |
