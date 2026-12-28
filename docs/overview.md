# 📖 Overview, features and usage

Moved from the README (docs restructure after the Sprint 3 review). Back to the [README](../README.md).

## 📖 Overview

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

**Problem.** Live coding techno in Renardo (a FoxDot-based Python environment that plays through
SuperCollider) means remembering player syntax, synth and sample names, and patterns that sound
right for a style. General LLMs barely know Renardo: asked directly, they invent functions, synths
and attributes that only fail when the code plays.

**Agent purpose.** Turn a request like *"hypnotic techno with a rolling kick and offbeat hats"*
into working Renardo code, built from tested snippets, checked by a code guard before it can play,
and improved step by step from the user's comments.

**Target users.** Electronic musicians who want to start live coding, and live coders who want a
fast jam partner for ideas, variations and full arrangements.

**Why an agent, not a single prompt.** One prompt cannot look up the right sounds, check the code,
react to errors and wait for the user. The agent searches a sound library and the Renardo docs,
writes code, validates it, retries with the error message, pauses for the user's decision and
remembers what the user liked.

**What makes it different.**
- Domain RAG over **auditioned** snippets: all 187 library snippets were played and rated by ear, 183 were kept.
- AST-based static validation (not a sandbox) that knows Renardo's real names and rejects known dangerous code before it reaches the runtime.
- Two agent types in one graph: a ReAct loop for single loops and Plan-and-Execute for whole tracks.
- Comments change only what they target: "make the bass darker" keeps the kick and hats (modification policy, enforced in code).
- Real sound: preview, auto-play of an arrangement and recording to WAV / MP3.

## 🌟 Highlights

| Feature | What it does |
|---|---|
| 🔁 Loop mode (ReAct) | Describe a loop; the agent searches, writes `submit_code`, the graph validates it; preview (▶ Play), Keep / Reject with a comment, refine in the chat. Comments change only the named instruments ([modification policy](modification-policy.md)) |
| 🎼 Arrangement mode (Plan-and-Execute) | A planner turns style, length (3-10 min) and tempo into sections; you approve / edit / reject the plan, then it is built section by section, with auto-play and recording to WAV / MP3 |
| ✋ HITL | Nothing plays, is kept or is built on without your decision; what you approve is exactly the code that plays ([HITL boundary](architecture.md#hitl-boundary-what-the-user-approves-is-what-plays)) |
| 🔎 Agentic RAG | Searches the sound library (187 snippets auditioned by ear, 183 kept), the Renardo tutorials and your kept loops (Chroma) |
| 🧠 Memory | Sessions survive restarts; kept loops, 1-5 star ratings and a taste profile per user (local login) |
| 🛡️ Security | AST-based static validation (not a sandbox) before every play / save / recording, prompt-injection tests in three languages, session budget, per-user rate limit |

## ✨ Core Features

| Feature | What it does |
|---|---|
| 🔁 Loop mode | Describe a loop, preview it (▶ Play), Keep / Reject with a comment, refine it in the chat |
| 🗒️ Per-player explanation | A one-line summary plus one bullet per new or changed player (why it is there + the exact code change); small lines say what the app changed: 🔒 kept unchanged, 🔧 fixed (direction, kick), ⏱ tempo |
| 🎯 Changes stay on target | Comments change only the named instruments (modification policy): unrequested changes are restored, *add …* requests protect the existing players, *"hats quieter"* must really lower the hats (direction guard) and changes nothing else, the kick is checked for exactly one hit per beat |
| ⏱ Tempo | *"… in 135 bpm"* (or the style's default) sets the loop tempo; the app sends it to Renardo itself (`Clock.update_tempo_now`), arrangements play at the plan's BPM |
| 🖥️ UI layout | Sidebar: login, mode, persona, help, New session, a collapsible "Sessions (N)" list (8 newest, "Show all"), taste, usage, track, developer settings. Main area: chat, proposal cards and a playback bar (■ Stop playback, ▶ Play again, ⏺ Record loop) above the chat input, shown once something played |
| 🎚️ Mix review | A deterministic mixing stage (plugin): gain, low end, dry kick / bass, centered low end, masking and scale clashes; "🎚️ Mix" or *"fix the mix"* lets the agent fix only mix parameters |
| 🎼 Arrangement mode | Plan a 3-10 minute track (style, tempo, sections), approve / edit / reject the plan, build it section by section |
| 🔎 Agentic RAG | Searches the sound library (187 snippets auditioned, 183 kept) and the Renardo tutorials before writing code |
| 🌐 External knowledge | Background on a style (origin, sound, structure, tempo) from Wikipedia, cached for 7 days and treated as untrusted data |
| 🛡️ Code guard | AST-based static validation (not a sandbox) of every proposal: imports, files, network, Renardo server access and invented names are rejected |
| 🎧 Preview, auto-play, recording | Plays through Renardo / SuperCollider; records a loop (30 s to 10 min) or a whole arrangement to WAV + MP3 (M4A fallback) |
| 💾 Export | Save / download the loop as `.py`; export an arrangement as JSON and as a commented `.py` with timing |
| 🧠 Memory + taste | Sessions survive restarts and can be renamed (✏️) or deleted in the sidebar; kept loops, 1-5 star ratings and a taste profile per user |
| 🌍 Languages | Answers in the language of the user (e.g. English, German, Korean); code comments stay English |
| ⚙️ Settings | Persona tone, explanation level, help guide; developer settings (model, temperature, max tokens, tool switches, system prompt) behind `DEV_MODE` |
| 💰 Tokens + budget | Tokens and estimated cost per session; a session budget stops further LLM calls |
| 👤 Login | Local accounts; memory, sessions and searches are separate per user |
| 📈 Observability + evaluation | LangSmith tracing; a DeepEval evaluation with a generated report |

## 🧭 Quick walkthrough

1. Sign up / log in in the sidebar.
2. Type a request, e.g. *"Hypnotic techno with a rolling kick and offbeat hi-hats in 130 bpm."*
3. Read the proposal card (code, one-line explanation, one bullet per player) and press **▶ Play**.
4. **Keep** (and rate it with stars) or **Reject** with a comment, e.g. *"make the hi-hats a bit quieter"*; only the hats change.
5. For a whole track switch the mode to *Arrangement*, choose a style and length, approve the plan and accept each section.
6. **⏺ Record** the loop or arrangement and **Save** it as WAV / MP3; **Download .py** for the code.

## 🎹 Usage examples

**Loop mode** (sign up / log in first)
1. Type a request, e.g.:
   - *"Hypnotic techno with a rolling kick and offbeat hi-hats."*
   - *"Mach mir einen treibenden Techno-Loop mit Kick, Hi-Hats und einer Bassline."*
   - *"Deep techno loop with a warm rolling bass in 128 bpm."* (sets the tempo)
   - *"Add a squelchy acid bassline."* (as feedback: only the new bass may change)
   - *"Make the hi-hats a bit quieter."* (only the hats' `amp` changes)
2. The proposal card shows the code (with `Clock.bpm` on top), a one-line explanation with one bullet per new or changed player, the small 🔒 / 🔧 / ⏱ lines and a next idea. Press **▶ Play** to preview,
   then **Keep** (the agent learns your taste; rate it with the stars) or **Reject** with a comment.
3. Keep refining in the chat, or press **Try next idea** / **Done**. If the agent only repeats a
   recent loop, your current loop stays and an info asks for a more specific wish.

**Arrangement mode**
1. Switch the mode to *Arrangement*, choose a style (e.g. hypnotic), a form (Standard, Rolling DJ tool, Peak time, Long journey or Short edit), 3-10 minutes and optionally the tempo.
2. Approve, edit or reject the plan (sections, bars, layers, kick rule).
3. Each section is built and previewed; accept it to move on. A failed section can be retried.

**Record and export**
- **⏺ Record loop** records the playing loop for the chosen length (30 s, 1, 2, 5 or 10 min); **⏺ Record arrangement** auto-plays the finished sections and records them. You get WAV + MP3 (M4A if `lameenc` is missing).
- **Recordings are temporary until you click Save.** After a recording you get a player and **Save WAV…** / **Save MP3…**. Each button opens the native macOS "Save as" dialog (default folder `~/Downloads`, default file name with style and time, e.g. `hypnotic_arrangement_2026-11-20_1839.wav`); you pick folder and file name, and the app copies the file there ("Saved to …"; Cancel saves nothing). Until then the take lives in a temporary folder: a new recording deletes the previous take, and the folder is removed when the app stops. Nothing is written to `outputs/recordings/`. Without macOS the buttons are browser downloads.
- **Save** writes the loop to `outputs/`, **Download .py** downloads it; an arrangement exports as JSON and as a commented `.py` with the timing of each section.
