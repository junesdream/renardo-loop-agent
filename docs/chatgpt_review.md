# ChatGPT critique (Easy E1)

I gave the README to ChatGPT and asked for a senior AI engineering review. The full answer is in
[`chatgpt_review_raw.md`](chatgpt_review_raw.md). Date: 2026-11-20.

## Summary of the critique

- **Verdict:** a strong capstone, but not a production-grade agent. High technical ambition and a
  well thought out architecture; the evidence for reliability, security and musical quality is weaker
  than the feature list.
- **Biggest risks:** the AST code guard is a blocklist and was described more strongly than it
  protects; the evaluation measures code and text, not sound, and is small (13 cases, one judge,
  Claude judging Claude).
- **Agent behaviour:** follow-up comments change more than asked ("make the bass darker" also
  changed the kick); an explicit modification policy with regression tests was missing.
- **Documentation:** the design choices (ReAct, Plan-and-Execute, HITL, LangGraph), the HITL
  boundary and the RAG strategy were not explained; 183 vs 187 snippets looked inconsistent.
- **Strategy:** no new features and no big restructure before the review; make the existing system
  credible and explain its limits.
- The review is based on the README only, not on the code. Some points (e.g. HITL boundary) were
  already true in the code but not documented.

## Points and what I did

| # | Point | Decision | Why | What changed |
|---|---|---|---|---|
| 1 | Code execution security: a blocklist is not a sandbox | **Adopted** (docs) / future (isolation) | Correct: code that passes the guard runs in the Renardo subprocess with the app's user, files and network. Isolation is too big a change before the review | README: "AST-based static validation (not a sandbox)" everywhere, a threat model (what it blocks, known limits, why it is not a security boundary, future: isolated process / container) in `README.md` → Security |
| 2 | Evaluation does not measure the music | **Partly** | A real listening test needs time and listeners; the template can be done now, the ratings by me | `docs/listening_test.md`: 10 loops (5 per model, same prompts) from the evaluation run, blind order, 5 criteria (1-5), key at the end. README links it and says audio is not judged |
| 3 | Evaluation dataset too small, one judge, self-preference | **Partly** | Calling it what it is costs nothing; 25-30 cases and a second judge cost money and time | README: "preliminary benchmark (13 cases × 2 repeats, one judge, Claude judges Claude)"; noise and robustness limits stated. Larger benchmark and a second judge: **not adopted now**, in Next Steps |
| 4 | Architecture may be too complex; rationale missing | **Adopted** (docs) | The choices were deliberate (Step 29) but only explained in the decision log | README: "Design rationale" table (ReAct / Plan-and-Execute / HITL / LangGraph: why, and why not simpler) |
| 5 | No modification policy; "bass darker" changes the kick | **Adopted** (code + prompt + tests) | Same finding as my own evaluation (adherence 0.30 on the follow-up case). Prompt rules alone did not hold before (Steps 19, 26, 29), so it is enforced in code like the kick auto-repair | `prompts.py`: `MODIFICATION_POLICY`; `modification.py` (targets from the comment, unrequested changes, restore); `graph.py` (feedback / first message / reject set the restriction, `validate` gives one hint, then restores); `session.py` (info event); 9 regression tests (14 cases) in `tests/test_modification.py`; Step 36 |
| 6 | RAG: random sampling, no reranking, no retrieval metrics | **Partly** (docs) | The sampling is on purpose (variety, Step 26); a labelled query set and Precision@K are real work | README → RAG: "samples 3 at random from the top 6 (variety over consistency), no reranking", and a "Limits" paragraph: no Precision@K, no deterministic mode, no no-RAG baseline. Retrieval evaluation in Next Steps |
| 7 | UI may overwhelm musicians | **Not adopted** | The UI already keeps developer settings behind `DEV_MODE` and has a visible Stop button; a UI redesign before the review is risky | Only the HITL section now names the Stop button. A more musician-oriented UI stays a future idea |
| 8 | Code organization: folder restructure (presentation / application / agents / domain / infrastructure) | **Not adopted** | A big restructure right before the review risks regressions in a working system; ChatGPT itself says it is not necessary. Core logic is already testable without Streamlit or SuperCollider (scripted model, fake runner, mocked HTTP) | Nothing moved. The new logic went into its own pure module (`modification.py`) instead of growing `graph.py` further |
| 9 | HITL boundary unclear | **Adopted** (docs) | It was already true in the code (one validated `code` field, guard again in `play_code`), just not written down | README: "HITL boundary" (exact validated code, play re-checks, explicit action, Stop, Reject, failed play). Content hash per proposal: **not adopted**, stated as not done |
| 10 | Documentation / reproducibility, 183 vs 187 | **Partly** | The number fix is quick; screenshots and a GIF need the running app | README: "187 auditioned, 183 kept" everywhere; docs table lists the new files. Screenshot / GIF: still open |

## Not adopted, and why

- **Big folder restructure before the review:** high regression risk for little gain right now; the
  modules already have clear jobs (see the README file table) and are tested in isolation.
- **Larger benchmark (25-30 cases by category) and a second judge from another family:** worth
  doing, but it costs evaluation budget and time; planned as future work. Until then the README calls
  the evaluation a preliminary benchmark.
- **Isolated execution (subprocess / container with OS limits):** the right fix for point 1, but a
  runtime change of that size does not fit before the review; documented as future work.
- **Content hash per proposal:** the single validated `code` field in the checkpointed state plays
  the same role in this app; a hash would matter once code can come from more than one place.

## Learned

- An outside review of the README alone found the same weak spot as my own evaluation (follow-up
  comments change more than asked). Two independent signals made it the first thing to fix.
- Wording matters for credibility: "code guard" sounded like a sandbox. Naming the limits is
  stronger than a bigger claim.
- Several points were documentation gaps, not code gaps: the HITL boundary already held in the code.
