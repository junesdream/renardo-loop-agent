# Listening test

A human listening test for loops from the evaluation, because the automated evaluation only
judges code and text, not sound. I fill in the ratings myself.

## Setup

- **Loops:** 10 from the evaluation run `outputs/eval/20261119-115626/results.jsonl` (the run in
  [`evaluation_report.md`](evaluation_report.md)): 5 cases × 2 models (`openai/gpt-4.1-mini`,
  `anthropic/claude-sonnet-5.5`), the first repeat of each case, same prompts for both models.
- **Partly blind (key in the same file):** the loops are in a shuffled order (seed 36) and named
  L01-L10; which model wrote which loop is in the key at the end of this file. Rate all loops
  before you open it.
- **How to play:** start SuperCollider with `Renardo.start;`, then run
  `uv run python -m renardo_loop_agent.devtools.listening_test` (`--seconds 40` by default, `--start L04` to
  continue). Per loop it runs `Clock.clear()`, sets `Clock.bpm = 130` if the loop does not set the
  tempo, checks the code with the code guard and plays it; [Enter] next, [r] replay, [q] quit.
  Listen at the same volume for every loop.
- **Listeners:** at least 1 (me); 2-3 if possible, each with their own copy of this file.

## Criteria (1-5)

| Criterion | 1 | 3 | 5 |
|---|---|---|---|
| **Rhythmic coherence** | Parts fight each other, off-grid, kick unclear | Holds together, some parts feel loose | Tight, every part locks to the grid |
| **Groove / drive** | Static, no movement | Some movement | Makes you move, rolling energy |
| **Sound selection** | Sounds do not fit techno or each other | Fitting but generic | Sounds fit the style and each other well |
| **Originality** | Like a default template | Some own ideas | Surprising, but still the style |
| **Prompt adherence** | Requested style / instruments missing | Mostly what was asked | Exactly what was asked, by ear |

## Loops

### L01 · `hypnotic_kick_hats`

**Prompt:** Make a hypnotic techno loop with a rolling kick and offbeat hi-hats.

```python
# rolling kick, filter slowly breathes
k1 >> play("V...V...V...V...", dur=1/4, sample=3, hpf=40, lpf=linvar([700, 1300], [32, 32]), amp=0.95)
# offbeat hats with soft accents and slow pan
h1 >> play("..-...-...-...-.", dur=1/4, sample=2, hpf=5000, amp=[1, 1, 0.6, 1, 1, 1, 0.5, 1, 1, 1, 0.6, 1, 1, 1, 0.5, 1], room=0.3, mix=0.2, pan=sinvar([-0.4, 0.4], 32))
# clap on 2 and 4 with a quiet ghost hit
c1 >> play("....*.......*.o.", dur=1/4, hpf=300, room=0.25, mix=0.15, amp=[0, 0, 0, 0, 0.7, 0, 0, 0, 0, 0, 0, 0, 0.7, 0, 0.25, 0])
```

| Rhythmic coherence | Groove / drive | Sound selection | Originality | Prompt adherence | Notes |
|---|---|---|---|---|---|
| 4 | 4 | 4 | 4 | 5 | cool, good drive; extra clap not requested |

### L02 · `acid_bass`

**Prompt:** Acid techno: a squelchy acid bassline over a four-on-the-floor kick.

```python
Clock.bpm = 130
k1 >> play("V...V...V...V...", dur=1/4, sample=3, shape=0.3, lpf=1200, amp=1)
h1 >> play("-", sample=4, dur=1/4, lpf=linvar([2500, 10000], [16, 0]), hpf=1500, amp=[0.75, 0.55])
c1 >> play("....*..*....*...", dur=1/4, hpf=200, amp=[0, 0, 0, 0, 0.8, 0, 0, 0.35, 0, 0, 0, 0, 0.8, 0, 0, 0])
b1 >> sawbass([0, 0, 7, 0, 2, 0, 4, 6], dur=1/4, oct=4, sus=0.15, lpf=linvar([400, 2200], [16, 16]), lpr=0.2, shape=0.2, amp=0.85, scale=Scale.minor)
```

| Rhythmic coherence | Groove / drive | Sound selection | Originality | Prompt adherence | Notes |
|---|---|---|---|---|---|
| 4 | 4 | 3 | 3 | 2 | only one of the two requested parts clearly audible; drum kit sounds somewhat artificial |

### L03 · `deep_pad_bass`

**Prompt:** Deep techno with a dark pad, a sub bass and a soft kick.

```python
Clock.bpm = 122

# soft kick, four on the floor, filtered
k1 >> play("v...v...v...v...", dur=1/4, sample=1, lpf=900, room=0.2, mix=0.15, amp=0.9)

# offbeat hats with accent and an occasional stutter
h1 >> play(".-", dur=1/2, lpf=5500, amp=[0.4, 0.9], room=0.3, mix=0.2, pan=sinvar([-0.3, 0.3], 16)).every(8, "stutter", 2)

# deep sub bass
b1 >> jbass([0, 0, 3, 2], dur=[3/4, 3/4, 1/2, 2], oct=4, sus=0.6, lpf=300, amp=0.8, scale=Scale.minor)

# dark pad
a1 >> star([(0, 2, 4), (-2, 0, 2), (3, 5, 7), (1, 3, 5)], dur=8, sus=8, oct=4, lpf=800, room=0.9, mix=0.6, amp=0.4, scale=Scale.minor)
```

| Rhythmic coherence | Groove / drive | Sound selection | Originality | Prompt adherence | Notes |
|---|---|---|---|---|---|
| 3 | 3 | 4 | 4 | 4 | pad not quite clear, parts feel a bit loose |

### L04 · `detroit_pad_synth`

**Prompt:** A Detroit techno loop with a warm pad, a short synth stab and a kick.

```python
k1 >> play("X...X...X...X...", dur=1/4, lpf=linvar([600, 2500], 16), sample=3, amp=1)
a1 >> charm([(0, 2, 4), (0, 2, 5)], dur=16, sus=16, oct=4, lpf=900, room=0.8, mix=0.5, amp=0.55, scale=Scale.minor)
s1 >> swell([0, 2, 4, 6, 7, 6, 4, 2], dur=[1/2, 1/4, 1/4, 1/2, 1/2, 1/4, 1/4, 1/2], oct=5, sus=0.5, lpf=linvar([1200, 3500], [32, 32]), room=0.5, mix=0.3, amp=0.8, scale=Scale.dorian) + var([0, 3, 5, 3], 8)
```

| Rhythmic coherence | Groove / drive | Sound selection | Originality | Prompt adherence | Notes |
|---|---|---|---|---|---|
| 5 | 3 | 4 | 4 | 5 | very tight, all three parts clear; little drive |

### L05 · `industrial_percussion`

**Prompt:** Industrial techno with a distorted kick and metallic percussion.

```python
k1 >> play("V...V...V...V...", sample=1, dur=1/4, shape=0.4, lpf=1400, room=0.3, mix=0.15, amp=0.85)
c1 >> play(P["..R...R...R..R[RR]"] & P["....o.......o..."], dur=1/4, hpf=250, room=0.3, mix=0.2, amp=0.75)
h1 >> play("r", sample=5, dur=1/4, hpf=3000, amp=[0.8, 0.4, 0.6, 0.35], room=0.2, mix=0.1)
```

| Rhythmic coherence | Groove / drive | Sound selection | Originality | Prompt adherence | Notes |
|---|---|---|---|---|---|
| 5 | 4 | 2 | 3 | 2 | tight with drive, but not industrial: one requested part missing, the other weak |

### L06 · `acid_bass`

**Prompt:** Acid techno: a squelchy acid bassline over a four-on-the-floor kick.

```python
k1 >> play("x...x...x...x...", dur=1/4, sample=2, hpf=50, lpf=1100, amp=0.9)  # Changed kick sample to 2 for a different sound
b1 >> sawbass([0, 0, 7, 0, 2, 0, 4, 6], dur=[1/8, 1/8, 1/4, 1/8, 1/8, 1/4, 1/8, 1/8], oct=4, sus=0.15, lpf=linvar([300, 1400], 32), lpr=0.15, shape=0.2, amp=0.85, scale=Scale.minor)  # Added dur list and longer filter sweep
```

| Rhythmic coherence | Groove / drive | Sound selection | Originality | Prompt adherence | Notes |
|---|---|---|---|---|---|
| 4 | 4 | 4 | 3 | 5 | acid bass and kick both clear; only two parts, fairly simple |

### L07 · `industrial_percussion`

**Prompt:** Industrial techno with a distorted kick and metallic percussion.

```python
k1 >> play("x...x...x...x...", sample=3, dur=1/4, hpf=40, lpf=1500, room=0.5, mix=0.25, amp=0.9)
c1 >> play("..t.....t.....t.", dur=[1/4,1/4,1/2,1/8,1/8], hpf=300, echo=0.25, room=0.3, mix=0.2, amp=0.75, pan=[-0.8,0.8], sample=2)
```

| Rhythmic coherence | Groove / drive | Sound selection | Originality | Prompt adherence | Notes |
|---|---|---|---|---|---|
| 4 | 3 | 2 | 4 | 5 | both requested parts audible, but sounds do not fit industrial / each other |

### L08 · `deep_pad_bass`

**Prompt:** Deep techno with a dark pad, a sub bass and a soft kick.

```python
k1 >> play("x...x...x...x...", sample=4, dur=1/4, lpf=600, echo=0.75, amp=[1, 0.6, 0.9, 0.7])
a1 >> star([(0, 2, 4), (-2, 0, 2), (3, 5, 7), (1, 3, 5)], dur=[8, 7, 9, 8], sus=8, oct=4, lpf=900, room=0.9, mix=0.6, amp=0.4, scale=Scale.minor)
b1 >> jbass([0, 0, 3, 2], dur=[3/4, 3/4, 1/2, 2], oct=4, sus=0.6, lpf=350, amp=[0.8, 0.6, 0.9, 0.7], scale=Scale.minor)
```

| Rhythmic coherence | Groove / drive | Sound selection | Originality | Prompt adherence | Notes |
|---|---|---|---|---|---|
| 4 | 4 | 3 | 4 | 2 | pad clear; sub bass missing/weak and kick not soft |

### L09 · `hypnotic_kick_hats`

**Prompt:** Make a hypnotic techno loop with a rolling kick and offbeat hi-hats.

```python
Clock.bpm = 130
k1 >> play("x", dur=1, amp=[1, 0.8, 0.9, 0.8], sample=2)
h1 >> play(".-", dur=1/2, amp=0.55, pan=[-0.7, 0.7])
```

| Rhythmic coherence | Groove / drive | Sound selection | Originality | Prompt adherence | Notes |
|---|---|---|---|---|---|
| 5 | 4 | 4 | 3 | 4 | very tight, offbeat hats clear; kick almost rolling; minimal (two parts only) |

### L10 · `detroit_pad_synth`

**Prompt:** A Detroit techno loop with a warm pad, a short synth stab and a kick.

```python
Clock.bpm = 123

# kick: soft round "x" character, sample 3, steady four-on-the-floor
k1 >> play("x...x...x...x...", dur=1/4, sample=3, lpf=1800, amp=1)

# warm pad: slow dorian strings
a1 >> viola([(0, 2, 4, 6), (3, 5, 7, 9), (1, 3, 5, 7), (4, 6, 8, 10)], dur=8, sus=8, oct=5, vib=5, room=0.7, mix=0.4, amp=0.8, lpf=3000, scale=Scale.dorian)

# short chord stab with a stutter every 8 bars
s1 >> prophet([(0, 2, 4, 6), (0, 2, 4, 6), (-1, 1, 3, 5)], dur=[3/4, 3/4, 5/2], oct=5, sus=0.2, lpf=3000, echo=0.5, room=0.5, mix=0.3, amp=0.6, scale=Scale.dorian).every(8, "stutter", 2) + var([0, 3], 16)
```

| Rhythmic coherence | Groove / drive | Sound selection | Originality | Prompt adherence | Notes |
|---|---|---|---|---|---|
| 5 | 5 | 5 | 5 | 5 | best loop: tight, strong drive, warm pad and short stab, fits Detroit |

## Summary

| Model | Loops | Rhythmic coherence | Groove / drive | Sound selection | Originality | Prompt adherence | Mean |
|---|---|---|---|---|---|---|---|
| `openai/gpt-4.1-mini` | 5 | 4.4 | 3.6 | 3.4 | 3.6 | 4.2 | 3.84 |
| `anthropic/claude-sonnet-5.5` | 5 | 4.2 | 4.0 | 3.6 | 3.8 | 3.6 | 3.84 |

Report these numbers separately from the LLM judge scores. With 5 loops per model and one
listener, a difference below about 0.5 points is not meaningful.

Rated on 20.11.2026, one listener (author), played with the listening_test CLI, 40 s per loop.

## Result

- Both models mean 3.84: no meaningful difference (n=5 per model, one listener, not fully blind – the key is in the same file).
- By ear, prompt adherence is GPT-4.1 mini 4.2 vs Claude 3.6 – the opposite of the LLM judge (0.52 vs 0.61). A judge that reads code does not replace listening.
- Industrial sound selection scored 2/5 for both models. Possible cause: the dist/crush effects need sc3-plugins (not proven).
- Supports keeping GPT-4.1 mini as default: same perceived quality at ~7 % of the cost.

## Key (open after rating)

<details>
<summary>Which model wrote which loop</summary>

| Loop | Case | Model |
|---|---|---|
| L01 | `hypnotic_kick_hats` | `anthropic/claude-sonnet-5.5` |
| L02 | `acid_bass` | `anthropic/claude-sonnet-5.5` |
| L03 | `deep_pad_bass` | `anthropic/claude-sonnet-5.5` |
| L04 | `detroit_pad_synth` | `openai/gpt-4.1-mini` |
| L05 | `industrial_percussion` | `anthropic/claude-sonnet-5.5` |
| L06 | `acid_bass` | `openai/gpt-4.1-mini` |
| L07 | `industrial_percussion` | `openai/gpt-4.1-mini` |
| L08 | `deep_pad_bass` | `openai/gpt-4.1-mini` |
| L09 | `hypnotic_kick_hats` | `openai/gpt-4.1-mini` |
| L10 | `detroit_pad_synth` | `anthropic/claude-sonnet-5.5` |

</details>
