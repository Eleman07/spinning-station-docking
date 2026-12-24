"""Color grading, optical effects and typography, applied to rendered shots.
  python video/look.py full 3        finishes shot 3"""
import ast
import json
import keyword
import re
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from make_video import BEAT, BUILD, CANVAS, FPS, HERE, SIZE, ffmpeg

cv2.setNumThreads(3)
WHITE, SOFT = (246, 248, 250), (205, 213, 222)
ACCENT, GOOD, BAD, WARN = (112, 226, 255), (120, 240, 190), (255, 106, 92), (255, 196, 96)
TONES = {"good": GOOD, "bad": BAD, "warn": WARN}


# --------------------------------------------------------------------- picture
def ease(x):
    x = np.clip(x, 0, 1)
    return 1 - (1 - x)**3


@lru_cache
def tone_curve():
    """Split toning: cool shadows, warm highlights, gentle contrast."""
    x = np.arange(256) / 255
    s = x + .10 * np.sin(2 * np.pi * (x - .5)) * .55
    s = .012 + .985 * np.clip(s, 0, 1)
    lut = []
    for low, high in ((-.018, .030), (.002, .008), (.026, -.030)):
        y = s + low * (1 - x)**2 * np.minimum(x * 12, 1) + high * x**2
        lut.append(np.clip(y, 0, 1) * 255)
    return np.array(lut, np.float32).T           # 256 x RGB


@lru_cache
def optics(w, h):
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    u, v = (x - w / 2) / (w / 2), (y - h / 2) / (h / 2)
    r2 = (u * u * max(w / h, .8) + v * v) / (1 + max(w / h, .8))
    vignette = 1 - .42 * np.clip(r2, 0, 1.2)**1.3
    rng = np.random.default_rng(1)
    grain = [cv2.GaussianBlur(rng.normal(0, 1, (h + 64, w + 64)).astype(np.float32),
                              (0, 0), .75) for _ in range(6)]
    return vignette[..., None], grain


def grade(frame, k, dim=1.0):
    """frame: uint8 RGB. Bloom, streaks, lens dispersion, tones, grain."""
    h, w = frame.shape[:2]
    vignette, grain = optics(w, h)
    # slight color dispersion towards the edges
    z = 1.0016
    for c, m in ((0, z), (2, 1 / z)):
        A = np.float32([[m, 0, (1 - m) * w / 2], [0, m, (1 - m) * h / 2]])
        frame[..., c] = cv2.warpAffine(frame[..., c], A, (w, h),
                                       borderMode=cv2.BORDER_REPLICATE)
    small = cv2.resize(frame, (w // 4, h // 4), interpolation=cv2.INTER_AREA
                       ).astype(np.float32) / 255
    bright = small * np.clip((small.max(2, keepdims=True) - .72) / .28, 0, 1)**2
    glow = (.50 * cv2.GaussianBlur(bright, (0, 0), 3)
            + .34 * cv2.GaussianBlur(bright, (0, 0), 11)
            + .22 * cv2.GaussianBlur(bright, (0, 0), 32))
    spark = np.clip(bright - .55, 0, 1)          # anamorphic streaks
    streak = cv2.blur(cv2.blur(spark, (w // 9, 1)), (w // 14, 1))
    glow += streak * np.float32([.5, .9, 1.5]) * 1.1
    glow = cv2.resize(glow, (w, h), interpolation=cv2.INTER_LINEAR)
    lut = tone_curve()
    x = np.dstack([cv2.LUT(frame[..., c], lut[:, c]) for c in range(3)]) / 255
    x = 1 - (1 - x) * (1 - np.clip(.62 * glow, 0, 1))
    x *= vignette * dim
    n, a, b = grain[k % 6], (k * 37) % 64, (k * 53) % 64
    luma = x.mean(2, keepdims=True)
    x += n[a:a + h, b:b + w, None] * (.010 + .016 * np.sqrt(np.clip(luma, 0, 1)))
    return x.astype(np.float32)


# ------------------------------------------------------------------ typography
@lru_cache(maxsize=256)
def font(size, style):
    if style == "Code":
        return ImageFont.truetype("consola.ttf", size)
    f = ImageFont.truetype("bahnschrift.ttf", size)
    f.set_variation_by_name(style)
    return f


@lru_cache(maxsize=1024)
def mask(text, size, style="SemiBold", tracking=0.0):
    """Text as a float mask, with letter spacing in units of the size."""
    f = font(size, style)
    gap = tracking * size
    widths = [f.getlength(c) for c in text]
    if gap:
        total = sum(widths) + gap * (len(text) - 1)
    else:
        total = f.getlength(text)
    pad = 6
    im = Image.new("L", (int(total) + 2 * pad + 2, int(size * 1.35) + 2 * pad))
    d = ImageDraw.Draw(im)
    if gap:
        x = pad
        for c, w in zip(text, widths):
            d.text((x, pad), c, 255, font=f)
            x += w + gap
    else:
        d.text((pad, pad), text, 255, font=f)
    return np.asarray(im, np.float32) / 255


def width(text, size, style="SemiBold", tracking=0.0):
    return mask(text, size, style, tracking).shape[1] - 14


class Layer:
    """Collects text and lines, then blends them with a soft shadow."""

    def __init__(self, w, h):
        self.w, self.h = w, h
        self.rgb = np.zeros((h, w, 3), np.float32)
        self.a = np.zeros((h, w), np.float32)
        self.used = False

    def stamp(self, m, x, y, color, alpha):
        if alpha <= .003:
            return
        # sub-pixel position keeps slow movements smooth
        ix, iy = int(np.floor(x)), int(np.floor(y))
        A = np.float32([[1, 0, x - ix], [0, 1, y - iy]])
        m = cv2.warpAffine(m, A, (m.shape[1] + 1, m.shape[0] + 1)) * alpha
        x0, y0 = max(ix, 0), max(iy, 0)
        x1, y1 = min(ix + m.shape[1], self.w), min(iy + m.shape[0], self.h)
        if x1 <= x0 or y1 <= y0:
            return
        m = m[y0 - iy:y1 - iy, x0 - ix:x1 - ix]
        a = self.a[y0:y1, x0:x1]
        c = self.rgb[y0:y1, x0:x1]
        c *= (1 - m)[..., None]
        c += m[..., None] * (np.float32(color) / 255)
        a[:] = m + a * (1 - m)
        self.used = True

    def text(self, s, x, y, size, color=WHITE, alpha=1.0, style="SemiBold",
             tracking=0.0, anchor="left", blur=0.0):
        m = mask(s, int(size), style, round(float(tracking), 3))
        if blur > .3:
            m = cv2.GaussianBlur(cv2.copyMakeBorder(m, 0, 0, 0, 0, 0), (0, 0), blur)
        w = m.shape[1]
        x = x - {"left": 6, "center": w / 2, "right": w - 8}[anchor]
        self.stamp(m, x, y - 6, color, alpha)

    def line(self, x0, y0, x1, y1, color=WHITE, alpha=1.0):
        x0, x1, y0, y1 = int(x0), int(x1), int(y0), int(y1)
        if x1 > x0 and y1 > y0:
            self.stamp(np.ones((y1 - y0, x1 - x0), np.float32), x0, y0, color,
                       alpha)

    def blend(self, x, glow=.0):
        if not self.used:
            return x
        sm = cv2.resize(self.a, (self.w // 4, self.h // 4),
                        interpolation=cv2.INTER_AREA)
        shade = cv2.resize(cv2.GaussianBlur(sm, (0, 0), 7), (self.w, self.h))
        wide = cv2.resize(cv2.GaussianBlur(sm, (0, 0), 26), (self.w, self.h))
        x = x * (1 - np.clip(1.5 * shade + 1.9 * wide, 0, .74))[..., None]
        x = x * (1 - self.a[..., None]) + self.rgb
        halo = cv2.resize(cv2.GaussianBlur(cv2.resize(
            self.rgb, (self.w // 4, self.h // 4), interpolation=cv2.INTER_AREA),
            (0, 0), 6), (self.w, self.h))
        return x + .16 * halo


PLAIN, WORD, NUMBER = (222, 228, 236), (255, 122, 168), (255, 196, 120)
STRING, REMARK, CALL = (166, 226, 140), (128, 146, 164), (112, 200, 255)
TOKEN = re.compile(r"""(?P<remark>\#.*)|(?P<string>\"[^"]*"|'[^']*')|"""
                   r"""(?P<number>\b\d[\d.e-]*)|(?P<name>[A-Za-z_]\w*)""")


@lru_cache
def source(file, name):
    """Lines of a function of this project, exactly as they are in the file:
    first line number and, for each line, its colored pieces."""
    text = (HERE.parent / "gnc" / file).read_text(encoding="utf8")
    nodes = ast.parse(text).body
    for part in name.split("."):
        node = next(n for n in nodes if getattr(n, "name", "") == part)
        nodes = node.body
    lines = text.splitlines()[node.lineno - 1:node.end_lineno]
    lines = [x[node.col_offset:] for x in lines]
    out = []
    for line in lines:
        pieces, at = [], 0
        for m in TOKEN.finditer(line):
            if m.start() > at:
                pieces.append((at, line[at:m.start()], PLAIN))
            kind, word = m.lastgroup, m.group()
            color = dict(remark=REMARK, string=STRING, number=NUMBER).get(kind)
            if kind == "name":
                call = line[m.end():m.end() + 1] == "("
                color = (WORD if keyword.iskeyword(word) or word == "self"
                         else CALL if call else PLAIN)
            pieces.append((m.start(), word, color))
            at = m.end()
        if at < len(line):
            pieces.append((at, line[at:], PLAIN))
        out.append(pieces)
    return node.lineno, out


class Titles:
    def __init__(self, fmt, s):
        self.W, self.H = CANVAS[fmt]
        self.tall = fmt == "short"
        self.s = s
        self.bar = (self.H - SIZE[fmt][1]) // 2
        self.m = 80 if self.tall else 96         # side margin
        self.hud = None

    # every element gets: time since its start, time to its end
    def window(self, b, e, fade_in=.45, fade_out=.3):
        t, a, z = self.t, b * BEAT, e * BEAT
        end = self.s["bars"] * 4 * BEAT
        out = 1 if z >= end - .01 else np.clip((z - t) / fade_out, 0, 1)
        return t - a, ease((t - a) / fade_in) * out if a <= t < z else 0

    def caption(self, L, b, e, text):
        dt, _ = self.window(b, e)
        if not 0 <= dt < (e - b) * BEAT:
            return
        _, out = self.window(b, e, fade_in=.01)
        size = 62 if self.tall else 46
        words, on = [], False
        for w in text.split():                   # *stars* mark the accent
            start = w.startswith("*")
            on = on or start
            words.append((w.replace("*", ""), on))
            if w.rstrip(".,:?!").endswith("*"):
                on = False
        space, room = size * .27, self.W - 2 * self.m
        lines, row, used = [], [], 0
        for w in words:
            k = width(w[0], size, "SemiBold" if w[1] else "Regular")
            if used + k > room * (1 if self.tall else .72) and row:
                lines.append((row, used - space))
                row, used = [], 0
            row.append((*w, k))
            used += k + space
        lines.append((row, used - space))
        y = (self.H - 640 if self.tall else self.H - self.bar - 118
             - (len(lines) - 1) * size * 1.25)
        n = 0
        for row, total in lines:
            x = (self.W - total) / 2
            for w, hot, k in row:
                a = ease((dt - .055 * n) / .5)
                L.text(w, x, y + 20 * (1 - a), size, ACCENT if hot else WHITE,
                       a * out, "SemiBold" if hot else "Regular",
                       blur=5 * (1 - a) if a < .9 else 0)
                x += k + space
                n += 1
            y += size * 1.25

    def number(self, L, b, e, value, digits, unit, note):
        dt, a = self.window(b, e, .35)
        if not a:
            return
        size = 330 if self.tall else 250
        shown = value * ease(dt / 1.1)
        s = f"{shown:.{digits}f}"
        x, y = self.m, (1010 if self.tall else self.H - self.bar - 372)
        w = width(f"{value:.{digits}f}", size, "Bold Condensed")
        L.text(s, x, y, size, WHITE, a, "Bold Condensed")
        L.text(unit, x + w + size * .10, y + size * .60, size * .30, ACCENT, a,
               "SemiBold", .04)
        k = ease((dt - .25) / .8)
        y += size * 1.20
        L.line(x, y, x + k * (self.W - 2 * self.m if self.tall else 560), y + 3,
               ACCENT, .9 * a)
        L.text(note, x + 24 * (1 - k), y + 20, 40 if self.tall else 32, WHITE,
               a * k, "Regular", .01)

    def title(self, L, b, e, text, note):
        dt, a = self.window(b, e, .9, .5)
        if not a:
            return
        size = 92 if self.tall else 104
        track = .30 - .10 * ease(dt / 3.0)       # letters settle slowly
        lines = [text]
        if self.tall and len(text) > 12:
            w = text.split()
            h = (len(w) + 1) // 2
            lines = [" ".join(w[:h]), " ".join(w[h:])]
        while max(width(s, size, "SemiBold", .32) for s in lines) > self.W - 100:
            size -= 4
        y = (400 if self.tall else self.H / 2 - size * .75)      # dark sky
        for s in lines:
            L.text(s, self.W / 2, y, size, WHITE, a, "SemiBold", track, "center",
                   blur=9 * (1 - ease(dt / .7)))
            y += size * 1.3
        if note:
            k = ease((dt - .5) / .9)
            L.line(self.W / 2 - 170 * k, y + 12, self.W / 2 + 170 * k, y + 14,
                   ACCENT, a)
            n = 36 if self.tall else 30
            L.text(note, self.W / 2, y + 36, n, SOFT, a * k, "Regular", .06,
                   "center")

    def list(self, L, b, e, rows):
        step = (e - b) / (len(rows) + .6)
        for i, r in enumerate(rows):
            dt, a = self.window(b + i * step, e, .5)
            y = self.H / 2 - 168 + i * 88
            L.text(f"0{i + 1}", self.m + 40, y + 12, 26, ACCENT, a, "SemiBold", .08)
            L.text(r, self.m + 120 + 40 * (1 - ease(dt / .5)), y, 50, WHITE, a,
                   "Regular", blur=6 * (1 - ease(dt / .35)) if a else 0)

    def bars(self, L, b, e, title, rows):
        dt, a = self.window(b, e)
        if not a:
            return
        x, y = self.m, self.bar + 150
        L.text(title, x, y, 28, SOFT, a, "SemiBold", .14)
        top = max(r[1] for r in rows)
        for i, (name, v, unit) in enumerate(rows):
            k = ease((dt - .3 - .5 * i) / 1.0)
            y += 66
            c = BAD if i == 0 else GOOD
            L.line(x, y, x + max(4, 760 * v / top * k), y + 34, c, a * min(k * 4, 1))
            L.text(f"{v * k:.0f} {unit}", x + 760 * v / top * k + 18, y - 4, 34,
                   WHITE, a * min(k * 4, 1), "SemiBold")
            L.text(name, x, y + 40, 24, SOFT, a * k, "Regular", .04)
            y += 20

    def stamp(self, L, b, e, text):
        dt, a = self.window(b, e, .08)
        if not a:
            return
        size = 145 if self.tall else 180
        track = .12 + .10 * ease(dt / 2.5)
        L.text(text, self.W / 2, 1010 if self.tall else self.H / 2 - size * .7,
               size, WHITE, a, "Bold", track, "center")

    def verdict(self, L, b, e, topic, answer, value, digits, unit, note, tone):
        dt, a = self.window(b, e, .3)
        if not a:
            return
        c = TONES[tone]
        x = self.m
        y = 760 if self.tall else self.H / 2 - 205
        L.text(topic, x, y, 38 if self.tall else 34, SOFT, a, "SemiBold", .22)
        size = 150
        while width(answer, size, "Bold Condensed", .01) > self.W - 2 * self.m:
            size -= 4
        k = ease(dt / .5)
        L.text(answer, x - 60 * (1 - k), y + 58 + (150 - size) * .5, size, c, a,
               "Bold Condensed", .01, blur=10 * (1 - k))
        y += 258
        k = ease((dt - .3) / .7)
        L.line(x, y, x + k * (self.W - 2 * self.m if self.tall else 640), y + 3, c, a)
        s = f"{value * ease((dt - .2) / .9):.{digits}f} {unit}"
        L.text(s, x, y + 24, 84 if self.tall else 74, WHITE, a, "SemiBold Condensed")
        w = width(f"{value:.{digits}f} {unit}", 84 if self.tall else 74,
                  "SemiBold Condensed")
        if self.tall:
            L.text(note, x, y + 136, 40, SOFT, a * k, "Regular")
        else:
            L.text(note, x + w + 30, y + 58, 32, SOFT, a * k, "Regular")

    def chart(self, L, b, e, key):
        dt, a = self.window(b, e, .6)
        if not a:
            return
        from phase5_verdict import FILE, RPM_LIST, TILT_LIST
        xs = np.array(RPM_LIST if key == "rpm" else TILT_LIST, float)
        ys = 100 * np.load(FILE)[key + "_success"].reshape(len(xs), -1).mean(1)
        x0, x1 = self.m + 90, self.W - self.m - 60
        y0, y1 = self.H - self.bar - 190, self.bar + 190
        px = x0 + (xs - xs[0]) / (xs[-1] - xs[0]) * (x1 - x0)
        py = y0 - ys / 100 * (y0 - y1)
        head = "SUCCESSFUL DOCKINGS, %"
        L.text(head, x0, y1 - 58, 26, SOFT, a, "SemiBold", .14)
        for v in (0, 50, 100):
            y = y0 - v / 100 * (y0 - y1)
            L.line(x0, y, x1, y + 1, WHITE, .22 * a)
            L.text(str(v), x0 - 20, y - 18, 28, SOFT, a, "Regular", 0, "right")
        for v in ([5, 20, 40, 60, 80, 100] if key == "rpm" else [0, .1, .2, .3]):
            x = x0 + (v - xs[0]) / (xs[-1] - xs[0]) * (x1 - x0)
            L.text(f"{v:g}", x, y0 + 12, 28, SOFT, a, "Regular", 0, "center")
        unit = "STATION SPIN, RPM" if key == "rpm" else "TILT OF THE SPIN AXIS, DEG"
        L.text(unit, x1, y1 - 58, 26, SOFT, a, "SemiBold", .14, "right")
        if key == "rpm":
            x = np.interp(68, xs, px)
            k = ease((dt - 2.4) / .5)
            L.line(x, y1, x + 2, y0, WARN, .9 * k * a)
            L.text("68 RPM", x - 14, y0 - 60, 30, WARN, k * a, "SemiBold", .06,
                   "right")
        k = np.clip((dt - .4) / 3.6, 0, 1)
        k = k * k * (3 - 2 * k)
        tip = px[0] + k * (px[-1] - px[0])
        path = np.r_[px[px < tip], tip]
        pts = np.c_[path, np.interp(path, px, py)]
        m = np.zeros((self.H, self.W), np.uint8)
        cv2.polylines(m, [np.round(pts * 8).astype(np.int32)], False, 255, 6,
                      cv2.LINE_AA, 3)
        for p in pts[:-1]:
            cv2.circle(m, tuple(np.round(p * 8).astype(int)), 9 * 8, 255, -1,
                       cv2.LINE_AA, 3)
        cv2.circle(m, tuple(np.round(pts[-1] * 8).astype(int)), 13 * 8, 255, -1,
                   cv2.LINE_AA, 3)
        L.stamp(m.astype(np.float32) / 255, 0, 0, ACCENT, a)
        if k < 1:
            L.text(f"{np.interp(tip, px, ys):.0f}%", pts[-1][0] + 22,
                   pts[-1][1] - 56, 40, WHITE, a * ease((dt - .4) / .4), "SemiBold")
        else:
            L.text(f"{ys[-1]:.0f}%", px[-1] - 24,
                   py[-1] + (14 if key == "rpm" else -62), 40, WHITE, a,
                   "SemiBold", 0, "right")

    def code(self, L, b, e, file, name):
        """Real source code of the project, typed on the screen."""
        dt, a = self.window(b, e, .4)
        if not a:
            return
        first, lines = source(file, name)
        long = max(p[-1][0] + len(p[-1][1]) for p in lines if p)
        side = 40 if self.tall else self.m
        room = self.W - 2 * side - (56 if self.tall else 90)
        size = int(min(34 if len(lines) < 9 else 30, room / (long * .55)))
        step = size * (1.85 if self.tall else 1.42)
        x = side + (56 if self.tall else 90)
        y = (560 if self.tall else self.H / 2 - len(lines) * step / 2)
        head = 34 if self.tall else 26
        L.text("gnc/" + file, side, y - 2.3 * head, head, ACCENT, a, "SemiBold", .04)
        k = ease(dt / .8)
        L.line(side, y - .75 * head, side + k * (self.W - 2 * side),
               y - .75 * head + 2, ACCENT, .6 * a)
        cell = font(size, "Code").getlength("0")
        total = sum(p[-1][0] + len(p[-1][1]) for p in lines if p)
        typed = total * np.clip((dt - .3) / min(3.2, .55 * (e - b) * BEAT), 0, 1)
        for i, pieces in enumerate(lines):
            if typed <= 0:
                break
            L.text(str(first + i), x - (16 if self.tall else 24), y, size, REMARK, .7 * a, "Code", 0,
                   "right")
            end = pieces[-1][0] + len(pieces[-1][1]) if pieces else 0
            for at, word, color in pieces:
                word = word[:max(0, int(typed) - at)]
                if word.strip():
                    skip = len(word) - len(word.lstrip())
                    L.text(word.strip(), x + cell * (at + skip), y, size, color, a,
                           "Code")
            if typed < end:                          # cursor
                c = x + cell * int(typed)
                L.line(c, y + 2, c + cell, y + size * 1.1, ACCENT, .8 * a)
            typed -= end
            y += step

    def frame(self, L, a, left, right):
        """Plot area shared by the data charts."""
        x0, x1 = self.m + (70 if self.tall else 100), self.W - self.m
        y0, y1 = ((1180, 640) if self.tall else
                  (self.H - self.bar - 226, self.bar + 170))
        n = 30 if self.tall else 26
        L.text(left, x0, y1 - 62, n, SOFT, a, "SemiBold", .08)
        L.text(right, x1, y0 + 48, n, SOFT, a, "SemiBold", .08, "right")
        return x0, x1, y0, y1

    def curve(self, L, points, color, alpha, thick=6):
        m = np.zeros((self.H, self.W), np.uint8)
        cv2.polylines(m, [np.round(points * 8).astype(np.int32)], False, 255,
                      thick, cv2.LINE_AA, 3)
        cv2.circle(m, tuple(np.round(points[-1] * 8).astype(int)), 80, 255, -1,
                   cv2.LINE_AA, 3)
        L.stamp(m.astype(np.float32) / 255, 0, 0, color, alpha)

    def trace(self, L, b, e):
        """Recorded angle error of the two simulations, logarithmic scale."""
        dt, a = self.window(b, e, .5)
        if not a:
            return
        x0, x1, y0, y1 = self.frame(L, a, "ANGLE ERROR, DEG", "SIMULATED TIME, S")
        t0, t1, low, high = 85.0, 170.0, -3.0, 2.0
        up = lambda v: y0 + (np.log10(v) - low) / (high - low) * (y1 - y0)
        across = lambda t: x0 + (t - t0) / (t1 - t0) * (x1 - x0)
        for v in (.01, .1, 1, 10, 100):
            L.line(x0, up(v), x1, up(v) + 1, WHITE, .18 * a)
            L.text(f"{v:g}", x0 - 18, up(v) - 17, 26, SOFT, a, "Regular", 0, "right")
        for t in (90, 110, 130, 150, 170):
            L.text(str(t), across(t), y0 + 10, 26, SOFT, a, "Regular", 0, "center")
        for x in np.arange(x0, x1, 26):
            L.line(x, up(2), x + 14, up(2) + 2, WARN, .9 * a)
        L.text("limit 2 deg", x0 + .3 * (x1 - x0), up(2) + 6, 26, WARN, a, "SemiBold")
        k = np.clip((dt - .3) / min(3.0, .6 * (e - b) * BEAT), 0, 1)
        now = t0 + 1 + (t1 - t0 - 1) * k * k * (3 - 2 * k)
        for run, color, name in (("nopredict", BAD, "without prediction"),
                                 ("camera", GOOD, "with prediction")):
            r = np.load(BUILD / f"run_{run}.npz")
            t = np.linspace(t0, now, 500)
            v = np.degrees(np.interp(t, r["t"], r["angle"]))
            v = np.clip(v, 1e-3, 100)
            self.curve(L, np.c_[across(t), up(v)], color, a, 4)
            shown = a * ease((dt - 1.2) / .5)
            L.text(f"{name}: {np.median(v[-60:]):.2f} deg", x1, up(v[-1]) - 52 if
                   run == "nopredict" else up(.1) + 8, 32, color, shown,
                   "SemiBold", 0, "right")

    def scatter(self, L, b, e):
        """Every simulated docking of the Monte Carlo campaign is one dot."""
        dt, a = self.window(b, e, .5)
        if not a:
            return
        from phase5_verdict import FILE
        d = np.load(FILE)
        good = d["mc_success"]
        lateral, angle = 1000 * d["mc_lateral"], np.degrees(d["mc_angle"])
        x0, x1, y0, y1 = self.frame(L, a, "ANGLE ERROR AT CONTACT, DEG",
                                    "LATERAL ERROR AT CONTACT, MM")
        for v in (0, .5, 1, 1.5):
            y = y0 + v / 1.5 * (y1 - y0)
            L.line(x0, y, x1, y + 1, WHITE, .18 * a)
            L.text(f"{v:g}", x0 - 18, y - 17, 26, SOFT, a, "Regular", 0, "right")
        for v in (0, 10, 20, 30, 40, 50, 60):
            L.text(str(v), x0 + v / 60 * (x1 - x0), y0 + 10, 26, SOFT, a,
                   "Regular", 0, "center")
        shown = int(len(good) * ease((dt - .3) / min(3.0, .6 * (e - b) * BEAT)))
        for ok, color in ((True, GOOD), (False, BAD)):
            m = np.zeros((self.H, self.W), np.uint8)
            for i in np.flatnonzero(good[:shown] == ok):
                if np.isfinite(lateral[i]):
                    c = (x0 + lateral[i] / 60 * (x1 - x0),
                         y0 + angle[i] / 1.5 * (y1 - y0))
                    cv2.circle(m, (round(c[0] * 8), round(c[1] * 8)),
                               44 if ok else 76, 255, -1, cv2.LINE_AA, 3)
            L.stamp(m.astype(np.float32) / 255, 0, 0, color, .80 * a)
        done = int(good[:shown].sum())
        big = 84 if self.tall else 76
        L.text(f"{done} docked", x1, y1 + 4, big, GOOD, a, "SemiBold Condensed", 0,
               "right")
        L.text(f"{shown - done} failed or aborted", x1, y1 + 4 + big * 1.15,
               big * .5, BAD, a, "SemiBold", 0, "right")

    def panel(self, L, k):
        """Live numbers from the simulation."""
        kind = self.s.get("hud")
        if not kind:
            return
        h = {n: self.hud[n][k] for n in self.hud}
        if kind == "sync":
            rows = [("SHUTTLE", f"{h['spin'] * 9.5493:.1f}", "rpm", ACCENT),
                    ("STATION", "68.0", "rpm", WHITE)]
            if self.s["speed"] > 1:
                rows.append(("TIME", f"x{self.s['speed']}", "", SOFT))
        elif kind == "angle":
            ang = np.degrees(h["angle"])
            off = self.s.get("run") == "nopredict"
            rows = [("PREDICTION", "OFF" if off else "ON", "", BAD if off else GOOD),
                    ("ANGLE ERROR", f"{ang:.2f}", "deg", BAD if ang > 2 else GOOD),
                    ("LIMIT", "2.00", "deg", SOFT)]
        else:
            rows = [("GAP", f"{max(h['gap'], 0):.2f}", "m", WHITE),
                    ("LATERAL", f"{1000 * h['lateral']:.1f}", "mm", GOOD),
                    ("ANGLE", f"{np.degrees(h['angle']):.2f}", "deg", GOOD),
                    ("SPIN", f"{h['spin'] * 9.5493:.1f}", "rpm", WHITE)]
        a = ease(self.t / .5)
        big = 1.35 if self.tall else 1
        x1 = self.W - self.m
        y = 250 if self.tall else self.bar + 40
        for name, value, unit, c in rows:
            L.text(name, x1 - 350 * big, y + 10 * big, 21 * big, SOFT, a,
                   "SemiBold", .10)
            L.text(value, x1 - 52 * big, y, 35 * big, c, a, "SemiBold", 0, "right")
            L.text(unit, x1 - 42 * big, y + 10 * big, 21 * big, SOFT, a, "Regular")
            y += 46 * big
            L.line(x1 - 350 * big, y - 2, x1, y - 1, WHITE, .16 * a)
            y += 6 * big

    def chapter(self, L):
        if "chapter" not in self.s:
            return
        end = min(3.6, self.s["bars"] * 4 * BEAT)
        a = ease(self.t / .5) * np.clip((end - self.t) / .4, 0, 1)
        k = ease(self.t / .9)
        x, y = self.m, self.bar + 44
        L.text(f"{self.s['chapter_number']:02d}", x, y, 30, ACCENT, a, "SemiBold", .06)
        L.line(x + 52, y + 21, x + 52 + 70 * k, y + 23, WHITE, .8 * a)
        L.text(self.s["chapter"], x + 142 + 16 * (1 - k), y, 30, WHITE, a * k,
               "SemiBold", .22)

    def apply(self, x, k):
        self.t = k / FPS
        L = Layer(self.W, self.H)
        for kind, b, e, *args in self.s["text"]:
            getattr(self, kind)(L, b, e, *args)
        self.chapter(L)
        self.panel(L, k)
        x = L.blend(x)
        if "impact" in self.s:                   # flash of light at contact
            d = self.t - self.s["impact"] * BEAT
            if d >= 0:
                x = x + .55 * np.exp(-d * 7)
        end = self.s["bars"] * 4 * BEAT
        f = 1.0
        if "fade_in" in self.s:
            f *= np.clip(self.t / self.s["fade_in"], 0, 1)
        if "fade_out" in self.s:
            f *= np.clip((end - self.t) / self.s["fade_out"], 0, 1)
        return x * f**1.5


def load(fmt, i):
    s = json.loads((BUILD / f"{fmt}.json").read_text(encoding="utf8"))[i]
    titles = Titles(fmt, s)
    file = BUILD / f"{fmt}_{i}_hud.npz"
    if file.exists():
        titles.hud = dict(np.load(file))
    return s, titles


def compose(fmt, s, titles, raw, k):
    """One finished frame: graded picture, black bars, text."""
    W, H = CANVAS[fmt]
    x = np.zeros((H, W, 3), np.float32)
    bar = titles.bar
    x[bar:H - bar] = grade(raw, k, s.get("dim", 1.0))
    if s.get("dim", 1) < .5:                     # soft background behind data
        x[bar:H - bar] = cv2.GaussianBlur(x[bar:H - bar], (0, 0), 7)
    x = titles.apply(x, k)
    return (np.clip(x, 0, 1) * 255 + .5).astype(np.uint8)


def still(fmt, i, k):
    s, titles = load(fmt, i)
    raw = np.array(Image.open(BUILD / f"{fmt}_{i}_{k:04d}.png").convert("RGB"))
    Image.fromarray(compose(fmt, s, titles, raw, k)).save(
        BUILD / f"{fmt}_{i}_{k:04d}_final.png")


def main(fmt, i):
    s, titles = load(fmt, i)
    (w, h), (W, H) = SIZE[fmt], CANVAS[fmt]
    n = round(s["bars"] * 4 * BEAT * FPS)
    src = subprocess.Popen([ffmpeg(), "-loglevel", "error", "-i", str(
        BUILD / f"{fmt}_{i}_raw.mp4"), "-vf", f"scale={w}:{h}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        stdout=subprocess.PIPE)
    dst = subprocess.Popen(
        [ffmpeg(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt",
         "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-vf",
         "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", "-c:v",
         "libx264", "-preset", "medium", "-crf", "17", "-maxrate", "40M",
         "-bufsize", "60M", "-colorspace", "bt709", "-color_primaries", "bt709",
         "-color_trc", "bt709", "-threads", "6",
         str(BUILD / f"{fmt}_{i}_done.mp4")], stdin=subprocess.PIPE)
    for k in range(n):
        data = src.stdout.read(w * h * 3)
        if len(data) < w * h * 3:
            raise RuntimeError(f"shot {i} ends at frame {k} of {n}")
        raw = np.frombuffer(data, np.uint8).reshape(h, w, 3).copy()
        dst.stdin.write(compose(fmt, s, titles, raw, k).tobytes())
    dst.stdin.close()
    src.stdout.close()
    src.wait()
    if dst.wait():
        raise RuntimeError("ffmpeg failed")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
