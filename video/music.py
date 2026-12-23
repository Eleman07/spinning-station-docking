"""Original instrumental track, synthesized from scratch: no samples."""
import wave
import numpy as np

RATE = 48000
BEAT = 60 / 96                                       # 96 beats per minute
BAR = 4 * BEAT
CHORDS = [(57, 60, 64, 71), (53, 57, 60, 67), (48, 55, 60, 64), (55, 59, 62, 69)]
PATTERN = (0, 2, 1, 3, 2, 1, 3, 2)


def hertz(note):
    return 440 * 2 ** ((note - 69) / 12)


def pluck(note):
    t = np.arange(int(1.1 * RATE)) / RATE
    f = hertz(note)
    x = sum(np.sin(2 * np.pi * f * k * t) * np.exp(-t * (3 + 2.5 * k)) / k**1.4
            for k in range(1, 6))
    return x * np.clip(t / .004, 0, 1) * np.clip((1.1 - t) / .1, 0, 1)


def pad(chord, length, side):
    t = np.arange(int(length * RATE)) / RATE
    env = np.clip(t / 1.0, 0, 1) * np.clip((length - t) / 1.0, 0, 1)
    env = env * env * (3 - 2 * env)
    x = 0
    for n in chord:
        for k, a in ((1, 1), (2, .35), (3, .12)):
            x = x + a * np.sin(2 * np.pi * k * hertz(n) * (1 + side * .0018) * t
                               + n + side)
    return x * env


def kick():
    t = np.arange(int(.35 * RATE)) / RATE
    return np.sin(2 * np.pi * (48 * t + 5 * (1 - np.exp(-t * 28)))) * np.exp(-t * 11)


def hat(rng):
    t = np.arange(int(.07 * RATE)) / RATE
    return np.diff(rng.normal(size=len(t) + 1)) * np.exp(-t * 70)


def compose(total, path):
    """Write a stereo WAV that builds up, breathes and closes in `total` s."""
    rng = np.random.default_rng(68)
    n = int(total * RATE)
    out = np.zeros((2, n + 4 * RATE))

    def add(x, at, gain, pan=0.0):
        k = int(at * RATE)
        if k < n:
            for c, g in enumerate((1 - pan, 1 + pan)):
                out[c, k:k + len(x)] += gain * g * x[:out.shape[1] - k]

    drum, bars = kick(), int(np.ceil(total / BAR))
    for b in range(bars):
        chord, at = CHORDS[b % 4], b * BAR
        rest = b % 16 in (14, 15)                    # short pause every 40 s
        drums = b >= 4 and not rest and b < bars - 3
        for c, side in enumerate((-1, 1)):
            x = pad(chord, BAR + 1.0, side)
            k = int(at * RATE)
            out[c, k:k + len(x)] += .020 * x[:max(0, out.shape[1] - k)]
        t = np.arange(int(BAR * RATE)) / RATE        # bass
        f = hertz(chord[0] - 24 if chord[0] > 52 else chord[0] - 12)
        x = (np.sin(2 * np.pi * f * t) + .3 * np.sin(4 * np.pi * f * t))
        add(x * np.clip(t / .03, 0, 1) * np.clip((BAR - t) / .1, 0, 1), at,
            .10 if b >= 2 and not rest else .04)
        if b >= 1 and b < bars - 1:                  # arpeggio with echo
            level = (.07, .10, .13, .10)[b // 4 % 4]     # slow swell
            for s in range(8):
                note = chord[PATTERN[s]] + 12 * (1 + (b % 8 >= 4 and s % 4 == 3))
                x, when = pluck(note), at + s * BEAT / 2
                for e in range(3):
                    add(x, when + e * .75 * BEAT, level * .42**e,
                        (.35 if (s + e) % 2 else -.35))
        if drums:
            for s in range(4):
                add(drum, at + s * BEAT, .34 if s % 2 == 0 else .20)
                if b >= 8:
                    add(hat(rng), at + (s + .5) * BEAT, .020, .3)
    t = np.arange(n) / RATE
    out = out[:, :n] * np.clip(t / 1.0, 0, 1) * np.clip((total - t) / 3.0, 0, 1)
    out = np.tanh(.8 * out / np.abs(out).max())      # gentle on the peaks
    out *= .62 / np.abs(out).max()
    with wave.open(str(path), "wb") as w:
        w.setparams((2, 2, RATE, 0, "NONE", ""))
        w.writeframes((out.T * 32767).astype("<i2").tobytes())
