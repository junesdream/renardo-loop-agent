// The four cards of "Listen to the loops".
// Code: full loops from data/sound_library.jsonl (the tempo is the Clock.bpm line).
// Prompts are placeholders. When you replace an example with a real run, set placeholder: false.
// MP3 files go to web/public/loops/ under the names used in `audio`.

export type Loop = {
  style: string;
  bpm: number;
  prompt: string;
  code: string;
  audio: string;
  placeholder: boolean;
};

export const loops: Loop[] = [
  {
    style: "Hypnotic",
    bpm: 130,
    prompt: "A hypnotic techno loop with a rolling bass, a filtered arpeggio and a dark pad.",
    code: `Clock.bpm = 130
k1 >> play("x...x...x...x...", dur=1/4, lpf=900)
h1 >> play(".-", dur=1/2, amp=0.6)
b1 >> bass([0, 0, 0, 0], dur=[rest(1/4), 1/4, 1/4, 1/4], oct=4, sus=0.2, lpf=linvar([300, 900], 32), scale=Scale.minor)
s1 >> pluck([0, 2, 4, 2, 7, 4], dur=1/4, sus=0.3, lpf=linvar([800, 3000], [32, 32]), room=0.4, mix=0.3, amp=0.5, scale=Scale.minor)
a1 >> charm((0, 2, 4), dur=8, sus=8, oct=4, lpf=1200, room=0.8, mix=0.5, amp=0.4, scale=Scale.minor)`,
    audio: "/loops/hypnotic.mp3",
    placeholder: true,
  },
  {
    style: "Acid",
    bpm: 130,
    prompt: "A driving acid techno loop with a squelchy bass line and offbeat stabs.",
    code: `Clock.bpm = 130
k1 >> play("x...x...x...x...", dur=1/4, shape=0.3, lpf=1500, amp=1)
h1 >> play("-n=n", dur=1/4, hpf=3000, amp=[0.7, 0.45, 0.9, 0.45])
c1 >> play(P["....*.......*..."] & P["..T......T...T.."], dur=1/4, hpf=200, amp=0.75)
b1 >> sawbass([0, 0, 7, 0, 2, 0, 4, 6], dur=1/4, oct=4, sus=0.15, lpf=linvar([300, 1400], [16, 16]), lpr=0.15, shape=0.2, amp=0.85, scale=Scale.minor)
s1 >> varsaw([(0, 2, 4)], dur=[rest(1/2), 1/2], sus=0.15, lpf=linvar([600, 2500], [32, 32]), lpr=0.3, room=0.3, mix=0.2, amp=1.1, scale=Scale.minor) + var([0, 0, -2, 1], 8)`,
    audio: "/loops/acid.mp3",
    placeholder: true,
  },
  {
    style: "Deep",
    bpm: 122,
    prompt: "A deep late-night loop with a soft kick, a warm bass and minor pads.",
    code: `Clock.bpm = 122
k1 >> play("v...v...v...v...", dur=1/4, lpf=700)
h1 >> play(".-", dur=1/2, lpf=5000, amp=0.5)
b1 >> jbass([0, 0, 3, 2], dur=[3/4, 3/4, 1/2, 2], oct=4, sus=0.6, lpf=350, amp=0.8, scale=Scale.minor)
a1 >> star([(0, 2, 4), (-2, 0, 2), (3, 5, 7), (1, 3, 5)], dur=8, sus=8, oct=4, lpf=900, room=0.9, mix=0.6, amp=0.35, scale=Scale.minor)`,
    audio: "/loops/deep.mp3",
    placeholder: true,
  },
  {
    style: "Detroit",
    bpm: 124,
    prompt: "A soulful Detroit groove with dorian chords and strings.",
    code: `Clock.bpm = 124
k1 >> play("X...X...X...X...", dur=1/4, lpf=2000, amp=1)
h1 >> play(P["..=."] & P["~.~~"], dur=1/4, hpf=1800, amp=0.7)
c1 >> play(P["....*.......*..."] & P["c..c..c...c..c.."], dur=1/4, room=0.2, mix=0.15, amp=0.75, pan=[-0.2, 0.2])
b1 >> bass([0, 7, 0, 4, 0, 2], dur=[1/2, 1/4, 1/4, 1/2, 1/4, 1/4], oct=4, sus=0.3, lpf=900, amp=0.85, scale=Scale.dorian) + var([0, 3, 5, 3], 8)
s1 >> prophet([(0, 2, 4, 6), (0, 2, 4, 6), (-1, 1, 3, 5)], dur=[3/4, 3/4, 5/2], oct=5, sus=0.3, lpf=2500, echo=0.5, room=0.5, mix=0.3, amp=0.6, scale=Scale.dorian) + var([0, 3, 5, 3], 8)
a1 >> viola([(0, 2, 4, 6), (3, 5, 7, 9), (1, 3, 5, 7), (4, 6, 8, 10)], dur=8, sus=8, oct=5, vib=5, room=0.7, mix=0.4, amp=0.9, scale=Scale.dorian)`,
    audio: "/loops/detroit.mp3",
    placeholder: true,
  },
];
