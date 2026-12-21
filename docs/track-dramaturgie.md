# Track-Dramaturgie: 7-Minuten-Tracks für die 11 Stile

Nachschlagewerk für den Coach (Skill `renardo-track-coach`): Wie baut man einen ca. 7 Minuten langen
Track pro Stil, welche Bausteine kommen wann, wie verläuft die Spannung.

Grundlage sind die Arrangement-Vorlagen der App (`data/arrangement_templates.json`) und die
Sound-Bibliothek (`data/sound_library.jsonl`). Die Takte unten sind mit derselben Rechnung wie
`music/arrangement._scale_bars` auf 7 Minuten beim Standard-BPM skaliert (8-Takt-Schritte).

## Allgemeine Regeln (alle Stile)

- **Bausteine der App:** `kick`, `hihat`, `percussion`, `bass`, `synth`, `pad`, `fx` (plus `full_loop`).
- **Abschnitte der App:** `intro`, `build`, `main`, `breakdown`, `outro`.
- **Phrasen:** Alles in 8er-Takten denken; spürbare Änderung alle 16 oder 32 Takte.
- **Ein Element pro Phrase:** Pro 16/32 Takte kommt höchstens ein neues Element dazu oder geht weg.
  Das Ohr merkt jede Änderung, deshalb sparsam.
- **DJ-freundlich:** Intro und Outro 16–32 Takte, nur Kick + Hats/Percussion, keine Melodie.
  So kann ein DJ ein- und ausmixen.
- **Kick ist der Anker:** Sie läuft fast immer (`four_on_floor`). Fehlt sie (Breakdown), entsteht
  Spannung. Kommt sie zurück, ist das der Drop.
- **Spannung ohne neue Spuren:** Filter langsam öffnen (`lpf=linvar(...)`), Hall/Echo steigern,
  Hats dichter machen, Pitch/Rate steigen lassen. Im Techno oft wichtiger als neue Instrumente.
- **Vor dem Drop:** 1–2 Takte vorher ausdünnen (Kick weg, Snare-Roll, Riser), dann alles auf die "Eins".
- **Energiekurve (typisch):** niedrig → steigend → Plateau → kurzer Absturz (Breakdown) →
  Höhepunkt (zweiter Main) → Abbau.

Zeit pro Takt = 240 / BPM Sekunden (bei 130 BPM ≈ 1,85 s; 32 Takte ≈ 59 s).

## Grundablauf (Beispiel 130 BPM, ca. 7 Min)

| Zeit | Takte | Abschnitt | Was passiert | Energie |
|---|---|---|---|---|
| 0:00–1:00 | 32 | intro | Kick + Hats, Groove etablieren | 2/10 |
| 1:00–2:00 | 32 | build | Bass, dann Percussion; Filter öffnen | 4–5/10 |
| 2:00–4:10 | 64–72 | main | Hauptmotiv (Synth), alles läuft, kleine Variationen alle 16 T. | 7/10 |
| 4:10–4:55 | 16–24 | breakdown | Kick raus, Pad/Synth/FX, Riser am Ende | 3 → 6/10 |
| 4:55–6:25 | 48 | main | Drop: alles zurück + ein neues Element (FX/Percussion) | 9/10 |
| 6:25–7:05 | 24–32 | outro | Abbau auf Kick + Hats | 2/10 |

---

## 1. hypnotic – 130 BPM (typisch 128–134)

Lange, tranceartige Grooves, wenig Wechsel, Schichten kommen einzeln.

| Zeit | Takte | Abschnitt | Bausteine | Hinweis |
|---|---|---|---|---|
| 0:00–0:59 | 32 | intro | kick, hihat | Puls setzen |
| 0:59–1:58 | 32 | build | + bass, percussion | Rollender Bass, eine Percussion |
| 1:58–4:11 | 72 | main | + synth | Repetitives Motiv, langsame Filterfahrt |
| 4:11–4:55 | 24 | breakdown | pad, synth, fx | Ohne Kick, langer Hall |
| 4:55–6:24 | 48 | main | alles + fx | Zurück mit dezentem FX |
| 6:24–7:08 | 24 | outro | kick, hihat | Zum Ausmixen |

**Dramaturgie:** Spannung über Wiederholung und Mikro-Bewegung (Filter, Rate), nicht über Wechsel.
**Sounds:** Rolling floor kick, Rising 16th hats, Rolling 16th bass, Filtered pluck arp, Rotating blip sequence, Dark minor drone.

## 2. raw – 135 BPM (typisch 130–138)

Rau, loop-basiert, percussionlastig, kaum Melodie.

| Zeit | Takte | Abschnitt | Bausteine | Hinweis |
|---|---|---|---|---|
| 0:00–0:56 | 32 | intro | kick, percussion | Trockene Kick, raue Percussion |
| 0:56–1:53 | 32 | build | + hihat, bass | Dunkler, kurzer Bass |
| 1:53–3:47 | 64 | main | + fx | Voller Groove mit Noise-Hits |
| 3:47–4:16 | 16 | breakdown | percussion, fx | Kurz: nur Percussion und Noise |
| 4:16–6:09 | 64 | main | kick, hihat, perc, bass, synth | Rückkehr mit hartem Synth-Stab |
| 6:09–7:06 | 32 | outro | kick, percussion | Abbau |

**Dramaturgie:** Energie über Verzerrung und Dichte; Breakdown bleibt perkussiv statt flächig.
**Sounds:** Heavy snare backbeat, Chopped 16th bass, Gritty dirt riff, Euclidean star stabs, Open hat riser.

## 3. deep – 124 BPM (typisch 120–126)

Warm, weich, atmosphärisch; Pads von Anfang an.

| Zeit | Takte | Abschnitt | Bausteine | Hinweis |
|---|---|---|---|---|
| 0:00–1:01 | 32 | intro | kick, hihat, pad | Weiche Kick, warmes Pad |
| 1:01–2:03 | 32 | build | + bass | Runder Sub-Bass |
| 2:03–3:52 | 56 | main | + synth | Sanfte Akkorde |
| 3:52–4:54 | 32 | breakdown | pad, synth | Lang und atmosphärisch |
| 4:54–6:11 | 40 | main | alles + percussion | Leichte Percussion dazu |
| 6:11–6:58 | 24 | outro | kick, pad | Ausklingen |

**Dramaturgie:** Flache Kurve, weiche Übergänge, Höhepunkt eher emotional als laut.
**Sounds:** Warm dotted bass, Dub pluck line, Dub chord stabs, Lush minor progression, Falling tone wash.

## 4. driving – 132 BPM (typisch 130–135)

Konstante Vorwärtsenergie, zweiter Build vor dem Höhepunkt.

| Zeit | Takte | Abschnitt | Bausteine | Hinweis |
|---|---|---|---|---|
| 0:00–0:43 | 24 | intro | kick, hihat | Punchy Kick, Offbeat-Hats |
| 0:43–1:41 | 32 | build | + bass, percussion | Pumpender Bass, Claps |
| 1:41–3:38 | 64 | main | + synth | Treibender Riff |
| 3:38–4:21 | 24 | breakdown | synth, fx | Riff allein + Riser |
| 4:21–4:50 | 16 | build | kick (frei), hihat, bass, synth, fx | Kick als Roll/Half-Time |
| 4:50–6:18 | 48 | main | alles | Peak |
| 6:18–7:01 | 24 | outro | kick, hihat | Abbau |

**Dramaturgie:** Nie ganz loslassen; der Re-Build macht den Drop doppelt stark.
**Sounds:** Octave-jump 16th bass, Pumping pluck arp, Offbeat chord stabs, Layered clap and snare, Octave slide riser.

## 5. groove – 128 BPM (typisch 125–130)

Swing und Percussion tragen den Track.

| Zeit | Takte | Abschnitt | Bausteine | Hinweis |
|---|---|---|---|---|
| 0:00–0:45 | 24 | intro | kick, percussion | Geswingte Percussion |
| 0:45–1:45 | 32 | build | + hihat | Shuffle-Hats |
| 1:45–3:45 | 64 | main | + bass | Funky Bassline |
| 3:45–4:30 | 24 | breakdown | percussion, bass | Kick raus, Groove bleibt |
| 4:30–6:15 | 56 | main | + synth | Kurzer Synth-Stab |
| 6:15–7:00 | 24 | outro | kick, percussion | Abbau |

**Dramaturgie:** Der Groove stoppt nie ganz; Spannung über Swing, Ghost Notes, Call-and-Response.
**Sounds:** Busy shuffled snares, Swung funk bass, Laid-back jbass, Swung chord jabs, Warm seventh pad.

## 6. hardgroove – 140 BPM (typisch 135–145)

Schnell, loopig, unerbittlich; sehr kurzer Breakdown.

| Zeit | Takte | Abschnitt | Bausteine | Hinweis |
|---|---|---|---|---|
| 0:00–0:41 | 24 | intro | kick, percussion | Dichter Percussion-Loop |
| 0:41–1:36 | 32 | build | + hihat | Schnelle Hats |
| 1:36–3:39 | 72 | main | + bass | Straffer, hüpfender Bass |
| 3:39–4:06 | 16 | breakdown | percussion, fx | Sehr kurz |
| 4:06–6:24 | 80 | main | + fx | Voller Loop mit FX-Hits |
| 6:24–7:05 | 24 | outro | kick, percussion | Abbau |

**Dramaturgie:** Fast ein Plateau; Variation über Percussion-Fills und Tom-Loops.
**Sounds:** Pitched snare tom loop, Swung low pulse bass, Offbeat double-stab bass, Euclidean fifth stabs, Snare roll fill.

## 7. berlin_minimal – 126 BPM (typisch 124–128)

Reduziert, kleine Änderungen über lange Strecken.

| Zeit | Takte | Abschnitt | Bausteine | Hinweis |
|---|---|---|---|---|
| 0:00–1:00 | 32 | intro | kick, hihat | Trockene Kick, tickende Hats |
| 1:00–2:01 | 32 | build | + percussion | Clicks, Rimshots, sparsam |
| 2:01–4:03 | 64 | main | + bass | Minimaler Sub |
| 4:03–4:34 | 16 | breakdown | percussion, fx | Clicks und Echo |
| 4:34–6:05 | 48 | main | + synth | Ein kleiner Blip als einziges Neues |
| 6:05–6:51 | 24 | outro | kick, hihat | Abbau |

**Dramaturgie:** Weniger ist mehr; jede Änderung ist ein Ereignis. Echo/Delay als Bewegung.
**Sounds:** Echoing rimshots, Offbeat 16th sub, Syncopated dub bass, Euclidean blip, Reverse cymbal marker.

## 8. detroit – 128 BPM (typisch 125–132)

Melodisch, soulig, Pads und Akkorde im Zentrum.

| Zeit | Takte | Abschnitt | Bausteine | Hinweis |
|---|---|---|---|---|
| 0:00–1:00 | 32 | intro | kick, hihat, pad | Streicherartiges Pad |
| 1:00–2:00 | 32 | build | kick, hihat, bass, synth | Bass + erste Akkord-Stabs |
| 2:00–3:45 | 56 | main | + pad | Akkorde und Pad zusammen |
| 3:45–4:45 | 32 | breakdown | pad, synth | Melodie allein, lang |
| 4:45–6:15 | 48 | main | alles + percussion | Claps dazu |
| 6:15–7:00 | 24 | outro | kick, hihat, pad | Ausklang |

**Dramaturgie:** Emotionaler Bogen über Harmonie; der lange Breakdown ist das Herzstück.
**Sounds:** Dorian octave bass, Prophet chord stabs, Swelling string riff, Viola string pad, Claps and congas.

## 9. industrial – 138 BPM (typisch 135–145)

Hart, mechanisch, Noise durchgehend.

| Zeit | Takte | Abschnitt | Bausteine | Hinweis |
|---|---|---|---|---|
| 0:00–0:41 | 24 | intro | kick (frei), fx | Gebrochene Kick, metallischer Noise |
| 0:41–1:37 | 32 | build | kick, percussion, fx | Kick rastet ein |
| 1:37–3:42 | 72 | main | + bass, hihat | Verzerrter Bass |
| 3:42–4:10 | 16 | breakdown | fx, synth | Noise und Drone |
| 4:10–6:15 | 72 | main | alles + synth | Volle Wucht mit Drone |
| 6:15–6:57 | 24 | outro | kick (frei), fx | Kick zerfällt in Noise |

**Dramaturgie:** Druck statt Melodie; Spannung über Verzerrung, Dissonanz, Rhythmusbrüche.
**Sounds:** Metallic hits and snare, Grinding 16th bass, Dissonant blip stab, Low prophet drone, Noise bursts.

## 10. acid – 132 BPM (typisch 128–138)

Die quietschende Acid-Bassline ist der Lead; ihr Filter erzählt den Track.

| Zeit | Takte | Abschnitt | Bausteine | Hinweis |
|---|---|---|---|---|
| 0:00–0:43 | 24 | intro | kick, hihat | Grundpuls |
| 0:43–1:41 | 32 | build | + bass | Acid-Line, Filter geschlossen |
| 1:41–3:38 | 64 | main | + percussion | Filter öffnet, Claps |
| 3:38–4:21 | 24 | breakdown | bass, fx | Acid allein, Resonanz hoch |
| 4:21–6:18 | 64 | main | + synth | Peak mit zusätzlichem Synth |
| 6:18–7:01 | 24 | outro | kick, hihat | Abbau |

**Dramaturgie:** Cutoff und Resonanz sind der Spannungsregler: zu → halb → ganz offen am Peak.
**Sounds:** Squelchy sawbass line, Sliding saw acid, Resonant pulse lead, Clap and cowbell, Falling resonant swoop.

## 11. hard – 150 BPM (typisch 145–160)

Schnell, intensiv, für den Höhepunkt der Nacht.

| Zeit | Takte | Abschnitt | Bausteine | Hinweis |
|---|---|---|---|---|
| 0:00–0:38 | 24 | intro | kick, hihat | Harte Kick sofort |
| 0:38–1:29 | 32 | build | + percussion, bass | Rumble-Bass, Claps |
| 1:29–3:12 | 64 | main | + synth | Aggressiver Lead |
| 3:12–3:37 | 16 | breakdown | synth, fx | Lead + Riser |
| 3:37–4:03 | 16 | build | synth, fx, percussion (Kick frei) | Snare-Roll |
| 4:03–6:11 | 80 | main | alles | Peak |
| 6:11–7:02 | 32 | outro | kick, hihat | Abbau |

**Dramaturgie:** Kurze Abschnitte, schnelle Spannungswechsel, langer Peak.
**Sounds:** Rumbling sawbass, Driving saw riff, Aggressive chord stab, Clap and rimshot drive, Rising blip swoop.

---

## Quellen

- Vorlagen und Sounds der App: `data/arrangement_templates.json`, `data/sound_library.jsonl`
- [Techno Arrangement Rules](https://menketechnologies.github.io/Audio-Haxor/TECHNO_ARRANGEMENT_RULES.md)
- [Elektronauts: Simple tips in techno structure](https://elektronauts.com/t/simple-tips-in-techno-structure/151609)
- [Beat Kitchen: From Loop to Track](https://beatkitchen.io/guides/electronic-music/10-from-loop-to-track/)
- [Beatportal: Peak Time Techno step by step](https://www.beatportal.com/articles/783088-step-by-step-guide-to-producing-techno-peak-time-driving-in-the-style-of-layton-giordani-eli-brown-and-adam-beyer)
- [Berklee: Electronic Music Genres](https://www.berklee.edu/news/electronic-music-genres-guide-most-influential-styles)

BPM-Bereiche "typisch" sind Erfahrungswerte aus der Szene, die Standard-BPM kommen aus der App.
