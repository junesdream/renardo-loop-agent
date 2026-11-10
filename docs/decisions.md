# Decision Log

All decisions made by me, 2026-11-10.

## Step 1: Idea
- What: A coding agent harness for music live coding: the user describes a loop, the agent writes Renardo code, validates it, plays it after confirmation and improves it from feedback.
- Why: Mentor's suggestion, job-relevant (coding agents), unique through the music specialisation.
- Alternative: Low-carb meal plan agent, workflow automation for small companies, image forensics helper.
- Learned: A personal problem makes the agent purpose easy to explain.

## Step 2: Music tool
- What: Plan A Renardo (Python, FoxDot fork, sound via SuperCollider), Plan B Sonic Pi.
- Why: Music code in Python is easy to explain and to validate with Python tools; real synth sound, no MIDI.
- Alternative: Sonic Pi (Ruby-based, simpler install, harder to validate from Python).
- Learned: General LLMs barely know Renardo, so RAG + validation is the core of the agent, not an extra.

## Step 3: Scope
- What: One genre (techno/electronic), full loops built from building blocks (kick, bass, hi-hat, synth).
- Why: Course requires a small scope.
- Alternative: Several genres (later as future improvement).
- Learned: Keep the MVP small and add genres later.

## Step 4: Frontend
- What: Streamlit; agent logic in separate modules.
- Why: Fully Python, less effort, more time for optional tasks.
- Alternative: Next.js + FastAPI (better for the capstone).
- Learned: Separating UI from agent logic keeps the frontend replaceable.

## Step 5: Goal for optional tasks
- What: Cover as many optional tasks as possible, not only 2 medium + 1 hard.
- Why: Avoid the point deductions from Sprints 1 and 2.
- Alternative: Minimum only.
- Learned: Plan optional tasks into the architecture from the start (tools, knowledge base, memory).

## Step 6: Renardo version
- What: Renardo 1.0.0a22 (alpha), tested with a timebox, Sonic Pi as fallback.
- Why: Exec/pipe mode is documented and actively maintained; stable 0.9.13 has not been updated since 2024.
- Alternative: Stable 0.9.13.
- Learned: Alpha software needs a setup test before writing code.

## Step 7: Setup test
- What: SuperCollider 3.14.1 (Homebrew) + Renardo 1.0.0a22; synth and drums play; code sent from a Python script; errors come back.
- Why: Check the riskiest part of the project first.
- Alternative: Start coding directly and hope it works.
- Learned: Without the web client, Renardo does not set up its resources and the runtime crashes (`FileNotFoundError: .../special_sccode/play1.py`); fix: provision them once via Python. Pipe mode shows no errors in the terminal, only in `~/Library/Logs/renardo/` (CLI help still says `/tmp/renardo.log`). The `themes/default.json` warning is harmless.

## Step 8: Sending code to Renardo
- What: `play_code` starts the Renardo runtime (`exec_loop.py`) as its own Python subprocess and sends code blocks via stdin.
- Why: Errors (e.g. `NameError`) come back directly via stderr, which the agent needs for validate + retry.
- Alternative: `renardo --pipe` (errors only in a log file).
- Learned: Reading the library source code was faster than guessing from outdated docs.

## Step 9: Project setup
- What: uv src layout (`uv init --package`), folders `tests/`, `data/`, `docs/`, `.env.example`, `.gitignore` (incl. `.env`, `.venv`, `__pycache__`, `chroma_db/`); local project connected to the Turing College repo.
- Why: Sprint 1 review lesson: clean package structure from the start.
- Alternative: Flat scripts + `requirements.txt`.
- Learned: Connect to the school repo with `git remote add` + `git pull` instead of cloning again.
