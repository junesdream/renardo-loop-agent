# 🧩 Plugins and mix review

Moved from the README (docs restructure after the Sprint 3 review). Back to the [README](../README.md).

## Plugins: how to add a tool

Every module in `src/renardo_loop_agent/plugins/` is a plugin. At start the loader finds the modules
of this package (`pkgutil`), imports them and validates `register()`. A valid plugin is merged into
the tool registry and gets a switch "(plugin)" in the developer settings; an invalid one (import
error, bad name, name of a core tool) is skipped and logged, the app still starts. Plugins are local
package code with the same trust as the app: the loader never imports from outside the package.
Optional `direct_answer(message) -> str | None`: in loop mode the graph asks every enabled plugin
before the LLM; a text is the reply (no LLM call, no attempt, the loop stays), `None` passes the
message on. `scale_notes` uses it for questions like *"which notes are in the dorian scale?"*,
*"Explain pentatonic scale"* or *"Was ist die Moll-Tonleiter?"*. Optional
`prompt_hint(message) -> str | None`: a text added to the agent's LLM call (transient, like the
memory context); `scale_notes` uses it to give Renardo's real scale names for a build request
(*"make a pentatonic bassline"* → `Scale.minorPentatonic` / `Scale.majorPentatonic`).
Optional `turn_hook(message, code) -> TurnPlan | None`: like `direct_answer`, but with the current loop
code; a `TurnPlan` is a direct `reply` (no LLM call) or a `hint` for every LLM call of the turn plus
optional `allowed_params`, and validate then accepts only player lines that differ in those keyword
arguments (other changes are restored after one fix hint). Optional `action`: a button in the
feedback area that sends a fixed message.

**`mix_review`** (Step 48) uses both. The rules read each player's role (by name prefix, like the
modification policy) and amp, lpf, hpf, pan, room, mix, echo, oct, scale from the AST:

| Rule | Checks (thresholds are named constants in `plugins/mix_review.py`) |
|---|---|
| R1 gain staging | Nothing louder than the kick (suggested: kick amp × 0.8); hi-hats / percussion amp ≤ 0.7; pads amp ≤ 0.4; warning if more than 2 players are at amp ≥ 0.9 |
| R2 low end | Pads and synths need hpf ≥ 150 (suggested 200); the bass needs an lpf (suggested 1200) |
| R3 dry low end | No room / mix above 0.1 and no echo on kick or bass |
| R4 center | Kick and bass pan 0, no wide or moving pan |
| R5 masking | Two melodic players (bass, synth, pad) in the same role and octave need pan apart by ≥ 0.3 or different filters |
| R6 scale clash | Melodic players with different explicit scales (`Scale.default` counts for players without one) |

"🎚️ Mix" (after Keep) or *"mix it"*, *"fix / check the mix"*, *"mische den Loop"*: no issues → "The mix
looks balanced." without an LLM call; otherwise the issues go to the agent as a hint. Only the players
with an issue may change, and only the parameters that fix it. The accepted code is rebuilt from the
original loop with the proposal's values for exactly those parameters (everything else it changed is
undone and listed). A proposal that fixes nothing gets one hint, then the suggested values are applied.
The explanation is built in code, one line per change with rule id and reason (*"R1 c1 (percussion):
amp 0.8 → 0.7 – percussion ≤ 0.7"*), plus *"Still open: …"* for issues the result still has. Play /
Keep / Reject as usual.

```python
# src/renardo_loop_agent/plugins/my_tool.py
from langchain_core.tools import StructuredTool
from renardo_loop_agent.plugins import PluginSpec


def my_tool(text: str) -> str:
    """Plain text for the LLM; 'ERROR: ...' for problems."""
    return f"OK: {text}"


def register() -> PluginSpec:
    tool = StructuredTool.from_function(func=my_tool, name="my_tool", description="What it does and when to use it.")
    return PluginSpec(name="my_tool", description="Shown as help in the developer settings", tool=tool,
                      llm_tool=True, default_enabled=True)
```
