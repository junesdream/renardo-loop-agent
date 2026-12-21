# Mastering feature: inventory

Read-only inventory (21.12.2026). No code was changed. Goal: a "Master" step after a loop or arrangement is
recorded: loudness target, limiter, EQ, optional reference matching. The original WAV stays untouched; the
output is `*_master.wav`; the agent suggests the settings as structured output.

## 1. Recording today

| Topic | Fact | Where |
|---|---|---|
| Capture | sclang records Renardo's server (`server.record`, stereo) to an **AIFF, 32-bit float** (SuperCollider's default header) | `music/recording.py` `start_script` |
| Conversion | `afconvert -f WAVE -d LEI16`: **WAV, 16-bit PCM, stereo, 44.1 kHz** (verified with `afinfo` on a take from 20.11.2026); the sample rate is whatever scsynth ran at, the app never sets it | `convert()` |
| MP3 | `lameenc`, 192 kbit/s, quality 2, encoded from the 16-bit WAV (`wave` + `lameenc`); no ffmpeg. Without lameenc: M4A (AAC) via `afconvert` | `encode_mp3()` |
| AIFF | **Deleted after conversion** (`aiff_path.unlink`): the float original is gone, the WAV is already 16-bit and any peak above 0 dBFS was clipped by `afconvert` | `convert()` |
| Paths | Per-process temp folder `renardo-loop-agent-recordings-*`, removed at exit (`atexit`). Names `<style>_arrangement_YYYY-MM-DD_HHMM` / `loop_YYYY-MM-DD_HHMM`, `.aiff` first, then `.wav` / `.mp3` share the stem. Never `outputs/` unless the user saves | `new_recording_path`, `safe_files.py` |
| Lifetime | `discard()` deletes only temp files and only when a new take starts. `SUFFIXES = (.aiff, .wav, .mp3, .m4a)` is the list it cleans, so `*_master.wav` would be **left behind** unless added | `discard()` |
| Size | 16-bit stereo 44.1 kHz is ~10.6 MB/min: the 3-minute take in `outputs/recordings/` is 32 MB WAV + 4.3 MB MP3 | measured |
| State | `Recording.result: RecordingResult(files, warnings, error, cancelled)`; the newest take is process-global (`recording.latest()`) | `recording.py` |
| Streamlit | `ui/recording.py`: Record buttons, background threads, `st.fragment(run_every=1)` progress, then `save_buttons` per file: native macOS Save dialog (`ui/save_dialog.py`, osascript) or `st.download_button` fallback; the latest take per browser session | `ui/recording.py` |
| API today | `/playback/status` returns only `RecordingStateOut` (running, done, cancelled, error). Recording endpoints are designed, **not built** (step 1.6c): `POST /recordings`, `GET /recordings/{rid}`, `POST .../stop`, `GET .../files/{ext}`, latest take per user in `recordings_registry.py` | `docs/v2/api.md` |
| Stale doc | `docs/decisions.md` (step 38) mentions a "recordings list in `outputs/recordings`"; no code reads or writes that folder any more. The folder only holds old takes (git-ignored) | `outputs/recordings/` |

## 2. Mixing today

| Topic | Fact |
|---|---|
| What it is | `plugins/mix_review.py`: deterministic review of the **Renardo code** (parsed with `ast`, never executed). Rules R1 gain staging, R2 low end (hpf/lpf), R3 dry low end, R4 centre (pan), R5 masking, R6 scale clash |
| What it changes | Only per-player parameters `amp lpf hpf pan room mix echo` in the code, before sound is made. Thresholds are constants (`HATS_MAX_AMP`, `MIN_HPF`, ...) |
| Where the result lives | `review(code) -> list[Issue]`, in memory per turn. It becomes a `TurnPlan` (hint, `allowed_params`, `changes`) and then a proposal in the chat. Nothing is persisted and nothing refers to audio |
| Scope | Loop mode only; arrangement sections are not reviewed (documented limitation). The 🎚️ Mix button is a plugin `action` that sends "Check and fix the mix" |
| Overlap with mastering | Partial. Both touch balance and low end, but at different levels: mix review works per instrument in the source (before rendering), mastering works on the finished stereo file (loudness, peak control, tonal tilt). Mastering must not try to repair per-player problems (kick vs bass level, pan); it only needs to know "was the mix reviewed", and can reuse the R-rule vocabulary in its explanations |
| Plugin pattern | `PluginSpec` (tool, `turn_hook`, `action`) is built for **code** turns. A master step is not a code turn, so it is better as a normal module plus a small tool or endpoint than as a plugin |

## 3. Dependencies

| Library | Declared in `pyproject.toml` | In `uv.lock` / venv | Note |
|---|---|---|---|
| numpy 2.5.4 | no (transitive: streamlit, chromadb, pandas, pydeck, onnxruntime) | yes / yes | must be declared directly if the app imports it |
| lameenc 1.9.0 | **yes** | yes / yes | MP3 encoder, takes raw PCM bytes |
| stdlib `wave` | n/a | n/a | reads **integer PCM only** (no float WAV); fine for the current 16-bit WAV |
| scipy, soundfile, pedalboard, pyloudnorm, matchering, librosa | no | **no / no** | none installed |
| ffmpeg | no | `/opt/homebrew/bin/ffmpeg` exists on this Mac only; not a project dependency | do not rely on it |
| afconvert | no | macOS system tool, used by `convert()` | not available on Linux/Windows |

`uv pip install --dry-run pedalboard pyloudnorm matchering soundfile scipy` (nothing installed, nothing changed) resolves against the current
venv: 14 packages, among them scipy 1.18.1, pedalboard 0.9.26, pyloudnorm 0.2.0, soundfile 0.14.0, matchering 2.0.6
and, through matchering, **numba, llvmlite, resampy, statsmodels, patsy, formulaic**.

| Option | Covers | Cost |
|---|---|---|
| numpy + scipy + soundfile + pyloudnorm | LUFS measure and gain, own peak limiter and EQ (biquads, `scipy.signal`) | small installs; limiter and EQ are written by us and must be tested |
| pedalboard (+ pyloudnorm) | Limiter, compressor, shelf/peak/high-pass filters, WAV read/write, resampling, in C++ | one wheel (needs numpy); closest to "limiter + EQ" with least code; LUFS still from pyloudnorm |
| matchering | Reference matching (loudness, RMS, frequency response, stereo width) incl. limiter | pulls numba/llvmlite/statsmodels (heavy, version pins; compatibility with numpy 2.5 not tested here). Not recommended as a base dependency; if wanted, an optional extra |

## 4. Where it fits

| Layer | Proposal |
|---|---|
| New module | `music/mastering.py` (pure functions, no Streamlit/FastAPI/LLM): `analyze(wav) -> AudioStats` (peak, LUFS, crest), `apply(src, settings) -> Path` writing `<stem>_master.wav` through `safe_files` (`free_stem`, `inside`, `write_new`, never overwrite). `MasterSettings` (pydantic): `target_lufs`, `ceiling_db`, `limiter_release_ms`, `eq_bands[]` (type, freq, gain, q), `reference` (optional). Hard limits on every value (like `core/ui_defaults.py`) |
| Agent suggestion | `agent/` has no `with_structured_output` today; structured data comes from tool calls with pydantic args (`submit_code`, `submit_plan`). Use the same style, or one `llm.invoke` with a pydantic schema and clamp the result. Input: `AudioStats`, style/bpm, optional mix-review issues. Cost goes through `core/usage.py` like `ask_help`. The LLM only suggests; the DSP and the limits stay deterministic |
| Recording lifecycle | Add `.wav` stems with `_master` to `recording.SUFFIXES` (or keep masters in a sibling list) so `discard()` and `free_stem` know them; extend `RecordingResult` with `master: Path \| None` |
| Input quality | Master from the **float** take if possible: change `convert()` to also keep a 32-bit float WAV (`afconvert -d LEF32@44100`) or skip deleting the AIFF until mastering is done; otherwise mastering starts from clipped 16-bit audio. Output can be 16-bit with TPDF dither |
| Streamlit | In `ui/recording.py` `result_view`/`save_buttons`: a "Master" button per finished take, a settings expander (agent suggestion prefilled), a result block with before/after LUFS and `Save master WAV…` (reuses `save_file`). Long runs use the existing thread + fragment pattern, not a blocking call |
| API (step 1.6c) | `POST /recordings/{rid}/master` (body `MasterIn`, 202; `409 recording_not_finished`), `GET /recordings/{rid}/master/suggestion` (LLM, 200/403/429), result as a new `files` entry `ext="master.wav"` in `RecordingOut`, status via `GET /recordings/{rid}`. Rate limit and run lock as for other LLM routes. Add the schemas and examples to the 1.6c design before coding |
| Tests | Synthetic numpy sine/noise WAVs in `tmp_path`; no SuperCollider, no real LLM (`ScriptedModel`); assert original bytes unchanged, peak <= ceiling, LUFS within tolerance, name never overwritten |

## 5. Risks

| Risk | Detail | Mitigation |
|---|---|---|
| Clipped source | Takes are 16-bit after `afconvert`; hot mixes are already clipped | Keep the float take (see section 4); warn when the source peak is at 0 dBFS |
| File size and memory | 10-minute arrangement: ~106 MB WAV; as float64 stereo ~212 MB in RAM per pass, more with copies | float32, process in blocks (pedalboard does), cap the length |
| Processing time | Limiter/EQ on 3 min takes ~seconds; reference matching (matchering) tens of seconds; LUFS needs a full pass | Background thread or job, progress in status, timeout |
| Blocking | Streamlit reruns and FastAPI sync endpoints: a long call blocks the UI or a worker thread. The API runs one uvicorn worker | Thread + status polling (as recordings), never inside the request |
| MP3 and ffmpeg | MP3 today needs only lameenc; M4A and AIFF->WAV need macOS `afconvert`. ffmpeg is not required and not guaranteed | Master as WAV only; MP3 of the master through `encode_mp3` (reads 16-bit WAV, so write 16-bit) |
| Platform | `afconvert` and the Save dialog are macOS-only; the AIFF stays on other systems, `wave` cannot read it | Read AIFF with soundfile, or document macOS as the supported platform |
| Heavy installs | matchering adds numba/llvmlite/statsmodels; wheels for new Python/numpy may lag | optional extra, import inside the function, clear error if missing |
| Untouched original | A bug or crash must not damage the take | Read-only open, write temp then rename to `*_master.wav` (`write_new` semantics), test that source bytes are identical |
| Cleanup | Temp folder is process-bound; a master left outside `SUFFIXES` survives until exit; the API keeps one take per user | Include masters in `discard()`; masters are temporary until saved, same note as takes |
| LLM trust | Suggested numbers can be extreme (LUFS +5, ceiling +3 dB) | pydantic bounds + clamp; show values to the user before applying |

## Summary

- Recordings are AIFF float -> WAV 16-bit/44.1 kHz stereo (+ MP3 192k via lameenc), in a per-process temp folder; the AIFF is deleted, so clipping is baked in.
- `mix_review` works on Renardo code (per-player amp/filters/pan, loop mode only), not on audio: complementary to mastering, little real overlap.
- Installed: numpy (transitive), lameenc. Missing: scipy, soundfile, pedalboard, pyloudnorm, matchering; all resolve in a dry run (matchering pulls numba and statsmodels).
- Suggested stack: pedalboard + pyloudnorm (+ soundfile); matchering only as an optional extra.
- New `music/mastering.py` (pure, `safe_files`), hooks: `ui/recording.py` result view, and 1.6c `POST /recordings/{rid}/master` plus a suggestion endpoint.
- Decide first: keep a float take for mastering, and add `_master` names to `recording.SUFFIXES`/`discard()`.
- Main risks: 16-bit clipped source, memory/time on long takes (thread + status, not in the request), macOS-only tools, heavy optional deps.
