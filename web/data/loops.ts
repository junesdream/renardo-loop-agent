// The four cards of "Listen to the loops".
// Code: full loops from data/sound_library.jsonl (the tempo is the Clock.bpm line).
// Prompts are illustrative. placeholder: true shows the "Placeholder example" badge.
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
k1 >> play("x", dur=1, lpf=900, amp=[1, 0.8, 0.9, 0.8])
b1 >> bass([0, 0, 0, 0], dur=[rest(1/4), 1/4, 1/4, 1/4], oct=3, sus=0.25, lpf=linvar([250, 700], 32), scale=Scale.minor)
s1 >> pluck([0, 2, 4, 2, 7, 4], dur=1/4, sus=0.3, lpf=linvar([800, 3000], [32, 32]), room=0.4, mix=0.3, amp=0.6, scale=Scale.minor).every(8, "stutter", 2)
a1 >> charm([(0, 2, 4), (0, 3, 5)], dur=8, sus=8, oct=4, lpf=900, room=0.8, mix=0.5, amp=0.5, scale=Scale.minor)
h1 >> play("-.-.-.-[--]", sample=3, dur=1/4, amp=0.5, lpf=linvar([3000, 9000], [32, 32]), hpf=2000)`,
    audio: "/loops/hypnotic.mp3",
    placeholder: false,
  },
  {
    style: "Acid",
    bpm: 130,
    prompt: "A driving acid techno loop with a squelchy bass line and offbeat stabs.",
    code: `Clock.bpm = 130
k1 >> play("x...x...x...x...", sample=3, dur=1/4, hpf=40, amp=1)
h1 >> play("-.-u-.-.", sample=3, dur=1/4, hpf=3000, amp=[0.6, 0.25])
c1 >> play("..o.x.o.", sample=1, dur=1/4, hpf=400, amp=[0.4, 1])
b1 >> sawbass([0, 0, 7, 0, 2, 0, 4, 3], dur=1/4, oct=3, sus=0.15, lpf=linvar([300, 1400], [16, 16]), lpr=0.2, shape=0.2, amp=0.8, scale=Scale.minor)
s1 >> varsaw([(0, 2, 5)], dur=[rest(1/2), 1/2], sus=0.15, lpf=linvar([600, 2500], [32, 32]), lpr=0.3, room=0.3, mix=0.2, amp=1.1, scale=Scale.minor)`,
    audio: "/loops/acid.mp3",
    placeholder: false,
  },
  {
    style: "Deep",
    bpm: 122,
    prompt: "A deep late-night loop with a soft kick, a warm bass and minor pads.",
    code: `Clock.bpm = 122
k1 >> play("v", dur=1, lpf=500, amp=[1, 0.8, 0.9, 0.8])
b1 >> jbass([0, 0, 3, 2], dur=[1/2, 1, 1/2, 2], oct=3, sus=0.6, lpf=350, amp=0.8, scale=Scale.minor)
a1 >> star([(0, 2, 4), (0, 3, 5), (-1, 2, 4), (1, 3, 5)], dur=8, sus=8, oct=4, lpf=900, room=0.9, mix=0.6, amp=0.4, pan=[-0.8, 0.8], scale=Scale.minor)`,
    audio: "/loops/deep.mp3",
    placeholder: false,
  },
  {
    style: "Detroit",
    bpm: 124,
    prompt: "A soulful Detroit groove with dorian chords and strings.",
    code: `Clock.bpm = 124
k1 >> play("X", dur=1, sample=0, lpf=1300, amp=[1, 0.8, 0.9, 0.8])
h1 >> play("..=-", sample=3, dur=1/4, hpf=2000, amp=[0.5, 1], pan=[0.2, -0.2])
b1 >> dbass([0, 0, 2, 4], dur=[3/4, 3/4, 1/2, 2], oct=4, sus=0.5, lpf=700, amp=0.85, scale=Scale.dorian) + var([0, -2], 16)
a1 >> viola([(0, 2, 4, 6), (3, 5, 7, 9), (1, 3, 5, 7), (4, 6, 8, 10)], dur=8, sus=8, oct=5, vib=5, room=0.8, mix=0.4, amp=1, scale=Scale.dorian)`,
    audio: "/loops/detroit.mp3",
    placeholder: false,
  },
];
