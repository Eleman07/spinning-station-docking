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


def boom():
    """Deep hit with a falling pitch and a soft air tail."""
    t = np.arange(int(3.2 * RATE)) / RATE
    x = np.sin(2 * np.pi * (34 * t + 9 * (1 - np.exp(-t * 7)))) * np.exp(-t * 1.5)
    air = np.random.default_rng(3).normal(size=len(t))
    air = np.convolve(air, np.ones(60) / 60, "same") * np.exp(-t * 3.5)
    return (x + 1.6 * air) * np.clip((3.2 - t) / .5, 0, 1)


def riser(length):
    """Noise and tone that climb into the next hit."""
    t = np.arange(int(length * RATE)) / RATE
    u = t / length
    x = np.random.default_rng(5).normal(size=len(t))
    low = np.convolve(x, np.ones(24) / 24, "same")
    x = low * (1 - u) + .35 * np.diff(x, prepend=0) * u
    tone = np.sin(2 * np.pi * (110 * t + 165 * t * t / length))
    return (x + .22 * tone) * u**2.5 * np.clip((length - t) / .02, 0, 1)


def tick():
    t = np.arange(int(.03 * RATE)) / RATE
    return np.sin(2 * np.pi * 2300 * t) * np.exp(-t * 220)


def compose(shots, path):
    """Score the film from its shot list: hits on chapters and on contact,
    silence before contact, ticks under the counting numbers."""
    rng = np.random.default_rng(68)
    starts = np.cumsum([0] + [s["bars"] * BAR for s in shots])
    total = starts[-1]
    n = int(round(total * RATE))
    out = np.zeros((2, n + 4 * RATE))
    contact = next(a + s["impact"] * BEAT for a, s in zip(starts, shots)
                   if "impact" in s)
    hits = [a for a, s in zip(starts, shots) if "chapter" in s]
    if not hits:                                     # the Short has no chapters
        hits = [a for a, s in zip(starts, shots)
                if any(x[0] in ("number", "verdict") for x in s["text"])]

    def add(x, at, gain, pan=0.0):
        k = int(at * RATE)
        if 0 <= k < n:
            for c, g in enumerate((1 - pan, 1 + pan)):
                out[c, k:k + len(x)] += gain * g * x[:out.shape[1] - k]

    drum, low, bars = kick(), boom(), int(np.ceil(total / BAR))
    calm = lambda t: contact - 2 * BAR <= t < contact        # tension
    for b in range(bars):
        chord, at = CHORDS[b % 4], b * BAR
        last = b >= bars - 3
        for c, side in enumerate((-1, 1)):
            x = pad(chord, BAR + 1.0, side)
            k = int(at * RATE)
            out[c, k:k + len(x)] += .024 * x[:max(0, out.shape[1] - k)]
        t = np.arange(int(BAR * RATE)) / RATE        # bass
        f = hertz(chord[0] - 24 if chord[0] > 52 else chord[0] - 12)
        x = (np.sin(2 * np.pi * f * t) + .3 * np.sin(4 * np.pi * f * t))
        add(x * np.clip(t / .03, 0, 1) * np.clip((BAR - t) / .1, 0, 1), at,
            .04 if b < 2 or calm(at) else .10)
        for s in range(8):                           # arpeggio with echo
            when = at + s * BEAT / 2
            if b < 1 or b == bars - 1 or calm(when):
                continue
            level = (.07, .10, .13, .10)[b // 4 % 4] * (.6 if last else 1)
            x = pluck(chord[PATTERN[s]] + 12 * (1 + (b % 8 >= 4 and s % 4 == 3)))
            for e in range(3):
                add(x, when + e * .75 * BEAT, level * .42**e,
                    (.35 if (s + e) % 2 else -.35))
        for s in range(4):
            when = at + s * BEAT
            if calm(when):                           # heartbeat
                if s % 2 == 0:
                    add(drum, when, .22)
                    add(drum, when + .19, .13)
            elif b >= 2 and not last:
                add(drum, when, .32 if s % 2 == 0 else .19)
                if b >= 6:
                    add(hat(rng), when + BEAT / 2, .020, .3)
    for h in hits:
        add(low, h, .42)
        if h > 2.5 and not calm(h - .1):
            add(riser(1.8), h - 1.8, .10)
    add(riser(2.5), contact - 2.5, .16)
    add(low, contact, .75)
    for a, s in zip(starts, shots):                  # ticks of the counters
        for x in s["text"]:
            if x[0] in ("number", "verdict"):
                for k in range(9):
                    add(tick(), a + x[1] * BEAT + 1.0 * (k / 9)**1.6, .035,
                        .2 * (-1)**k)
    t = np.arange(n) / RATE
    out = out[:, :n] * np.clip(t / .6, 0, 1) * np.clip((total - t) / 3.0, 0, 1)
    out = np.tanh(1.1 * out / np.abs(out).max())     # gentle on the peaks
    out *= .70 / np.abs(out).max()
    with wave.open(str(path), "wb") as w:
        w.setparams((2, 2, RATE, 0, "NONE", ""))
        w.writeframes((out.T * 32767).astype("<i2").tobytes())
