"""Render the explainer videos from the simulation (Windows, for the voice).
  python video/make_video.py full       1920x1080, YouTube
  python video/make_video.py short      1080x1920, YouTube Short
Run gnc/phase5_verdict.py first: the numbers come from its results."""
import json
import subprocess
import sys
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "gnc")]
BUILD = HERE / "build"
BUILD.mkdir(exist_ok=True)
FPS, RATE = 60, 48000
SIZE = {"full": (1920, 1080), "short": (1080, 1920)}
PAUSE, TAIL = 0.35, 0.7                      # after sentences and scenes [s]
INK, DIM = (240, 244, 248), (150, 165, 180)
TEAL, RED, GOLD, BACK = (89, 227, 208), (255, 99, 92), (255, 200, 110), (8, 12, 20)


# ---------------------------------------------------------------- preparation
def record(name):
    """Simulate one docking and keep only what the pictures need."""
    from docking_sim import nominal, simulate
    file = BUILD / f"{name}.npz"
    if file.exists():
        return
    r = simulate(nominal(tilt=np.radians(0.05), ecc=0.005), record=True,
                 predict=name == "camera")
    L = r["log"]
    np.savez(file, contact=r["time"][0], t=L["t"],
             **{k: L[k][:, 0] for k in ("p", "q", "q_station", "gap",
                                        "lateral", "angle", "spin", "phase")})


def speak(fmt, scenes):
    """One WAV per sentence with the Windows voice."""
    import re
    jobs = []
    for i, scene in enumerate(scenes):
        for j, text in enumerate(scene["say"]):
            for a, b in (("rpm", "r p m"), ("kN", "kilonewtons"),
                         ("50 ms", "50 milliseconds"), ("MPC", "M P C"),
                         ("LQR", "L Q R"), ("%", " percent")):
                text = text.replace(a, b)
            text = re.sub(r"(\d) g\b", r"\1 gee", text)
            jobs.append((str(BUILD / f"{fmt}_{i}_{j}.wav"), text))
    listing = BUILD / f"{fmt}_say.json"
    listing.write_text(json.dumps(jobs), encoding="utf8")
    script = f"""
Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$s.SelectVoice('Microsoft Zira Desktop'); $s.Rate = 1
foreach ($j in (Get-Content -Raw -Encoding UTF8 '{listing}' | ConvertFrom-Json)) {{
  $s.SetOutputToWaveFile($j[0]); $s.Speak($j[1]) }}
$s.Dispose()"""
    subprocess.run(["powershell", "-NoProfile", "-Command", script], check=True)


def load_wav(path):
    with wave.open(str(path)) as w:
        x = np.frombuffer(w.readframes(w.getnframes()), np.int16) / 32768
        t = np.arange(int(len(x) / w.getframerate() * RATE)) / RATE
        return np.interp(t, np.arange(len(x)) / w.getframerate(), x)


def timeline(fmt, scenes):
    """Start and end of every sentence, and the length of every scene."""
    for i, s in enumerate(scenes):
        t, s["times"] = 0.3, []
        for j in range(len(s["say"])):
            d = len(load_wav(BUILD / f"{fmt}_{i}_{j}.wav")) / RATE
            s["times"].append((t, t + d))
            t += d + PAUSE
        s["length"] = round((t + TAIL + s.get("hold", 0)) * FPS) / FPS
    return scenes


def soundtrack(fmt, scenes):
    total = sum(s["length"] for s in scenes)
    t = np.arange(int(total * RATE)) / RATE
    voice, start = np.zeros(len(t)), 0.0
    for i, s in enumerate(scenes):
        for j, (a, _) in enumerate(s["times"]):
            x = load_wav(BUILD / f"{fmt}_{i}_{j}.wav")
            k = int((start + a) * RATE)
            voice[k:k + len(x)] += x[:len(voice) - k]
        start += s["length"]
    # original background: slow synthetic chords
    pad = np.zeros(len(t))
    chords = [(110, 164.81, 220, 261.63), (87.31, 130.81, 174.61, 261.63),
              (98, 146.83, 196, 293.66), (82.41, 123.47, 164.81, 246.94)]
    for c, notes in enumerate(chords):
        phase = (t / 8 - c) % 4
        env = np.clip(phase, 0, 1) * np.clip(2 - phase, 0, 1)
        env = env**2 * (3 - 2 * env)
        for f in notes:
            pad += env * (np.sin(2 * np.pi * f * t)
                          + .5 * np.sin(2 * np.pi * f * 1.004 * t))
    fade = np.clip(t / 2, 0, 1) * np.clip((total - t) / 2.5, 0, 1)
    mix = 0.85 * voice / np.abs(voice).max() + 0.075 * fade * pad / np.abs(pad).max()
    with wave.open(str(BUILD / f"{fmt}.wav"), "wb") as w:
        w.setparams((1, 2, RATE, 0, "NONE", ""))
        w.writeframes((np.clip(mix, -1, 1) * 32767).astype(np.int16).tobytes())


# ------------------------------------------------------------------- pictures
def font(size, bold=False):
    from PIL import ImageFont
    return ImageFont.truetype("segoeuib.ttf" if bold else "segoeui.ttf", size)


def wrap(draw, text, f, width):
    lines, line = [], ""
    for word in text.split():
        if draw.textlength(line + " " + word, font=f) > width and line:
            lines.append(line)
            line = word
        else:
            line = (line + " " + word).strip()
    return lines + [line]


class Overlay:
    """Title, captions and live numbers on top of the picture."""

    def __init__(self, fmt, scene):
        self.W, self.H = SIZE[fmt]
        self.scene, self.tall = scene, fmt == "short"
        self.cache = {}

    def caption(self, text):
        from PIL import Image, ImageDraw
        if text not in self.cache:
            f = font(54 if self.tall else 42, True)
            im = Image.new("RGBA", (self.W, 330), (0, 0, 0, 0))
            d = ImageDraw.Draw(im)
            lines = wrap(d, text, f, self.W * (.84 if self.tall else .74))
            step = f.size * 1.28
            y = 330 - step * len(lines) - 14
            w = max(d.textlength(s, font=f) for s in lines)
            d.rounded_rectangle((self.W/2 - w/2 - 28, y - 10,
                                 self.W/2 + w/2 + 28, 328), 18, (6, 9, 16, 205))
            for s in lines:
                d.text((self.W / 2, y), s, INK, font=f, anchor="ma")
                y += step
            self.cache[text] = im
        return self.cache[text]

    def apply(self, frame, t, numbers):
        from PIL import Image, ImageDraw
        im = Image.fromarray(frame) if isinstance(frame, np.ndarray) else frame
        d = ImageDraw.Draw(im, "RGBA")
        for text, (a, b) in zip(self.scene["say"], self.scene["times"]):
            if a - .05 <= t < b + PAUSE - .05:
                c = self.caption(text)
                im.paste(c, (0, self.H - (760 if self.tall else 370)), c)
        x, y = (70, 210) if self.tall else (70, 52)
        title = self.scene.get("title")
        if title:
            f = font(74 if self.tall else 58, True)
            for line in wrap(d, title, f, self.W - 2 * x):
                d.text((x, y), line, INK, font=f)
                y += f.size * 1.2
            d.rectangle((x, y + 10, x + 110, y + 16), TEAL)
            y += 44
        if numbers:
            step = 48 if self.tall else 40
            d.rounded_rectangle((x - 22, y - 12, x + (640 if self.tall else 500),
                                 y + step * len(numbers) + 10), 16, (6, 9, 16, 170))
        for label, value, color in numbers:
            d.text((x, y), label, DIM, font=font(34 if self.tall else 28))
            d.text((x + (300 if self.tall else 250), y), value, color,
                   font=font(34 if self.tall else 28, True))
            y += 48 if self.tall else 40
        fade = min(1, t / .3, (self.scene["length"] - t) / .3)
        if fade < 1:
            im = Image.blend(Image.new("RGB", im.size, BACK),
                             im.convert("RGB"), max(fade, 0))
        return np.asarray(im.convert("RGB"))


class Stage:
    """The 3D world. kind: replay of a recorded run, or the free wobble."""

    def __init__(self, fmt, scene):
        import pyvista as pv
        import phase1_view3d as view
        from shuttle_model import build_shuttle
        from station_model import MATERIALS, box, build
        view.VIDEO = True
        self.s, self.fmt = scene, fmt
        self.pose = view.pose
        pl = self.pl = view.make_scene("video")
        pl.window_size = SIZE[fmt]
        pl.add_light(pv.Light(position=(60, -90, -70), color="#dfe8ff",
                              intensity=1.5))
        self.wheel = view.add_body(pl, build(), MATERIALS)
        self.tug = []
        if scene["view"] != "wobble":
            self.tug = view.add_body(pl, build_shuttle(), MATERIALS)
        if scene.get("arrows"):
            def arrow(z, color):
                m = box((0, 5.5, z), (.22, 7, .1)).merge(
                    pv.Cone(center=(0, 9.7, z), direction=(0, 1, 0),
                            height=1.4, radius=.5))
                return pl.add_mesh(m, color=color, lighting=False)
            self.wheel.append(arrow(6.0, "#59e3d0"))
            self.tug.append(arrow(1.9, "#ff635c"))
        self.log = {}

    def data(self, name):
        if name not in self.log:
            self.log[name] = dict(np.load(BUILD / f"{name}.npz"))
        return self.log[name]

    def sample(self, name, t):
        import quaternions as qt
        L = self.data(name)
        x = np.clip(t / .02, 0, len(L["t"]) - 1.001)
        i, f = int(x), x % 1
        out = {k: (1 - f) * L[k][i] + f * L[k][i + 1]
               for k in ("p", "gap", "lateral", "angle", "spin")}
        for k in ("q", "q_station"):
            step = qt.to_rotvec(qt.multiply(qt.conjugate(L[k][i]), L[k][i + 1]))
            out[k] = qt.multiply(L[k][i], qt.from_rotvec(f * step))
        out["phase"] = int(L["phase"][i])
        if out["phase"] == 5:                 # keep the values at contact
            j = np.flatnonzero(L["phase"] == 5)[0] - 1
            out["lateral"], out["angle"] = L["lateral"][j], L["angle"][j]
        return out

    def clock(self, t):
        """Simulated time shown at video time t, and the recorded run."""
        s = self.s
        run = "camera"
        if "switch" in s:                     # wrong autopilot, then right
            run = "nopredict" if t < s["times"][s["switch"]][0] else "camera"
        if "contact_at" in s:                 # contact when a sentence starts
            a = s["times"][s["contact_at"]][0]
            return run, float(self.data(run)["contact"]) + t - a
        return run, s["start"] + t * s.get("speed", 1)

    def frame(self, t):
        import pyvista as pv
        import quaternions as qt
        s, pl = self.s, self.pl
        u = t / s["length"]
        numbers = []
        if s["view"] == "wobble":
            from guidance import Station
            if not hasattr(self, "free"):
                self.free = Station(np.radians(1.0))
                path = np.array([qt.rotate(self.free.attitude(a)[0],
                                           np.array([0, 0, 6.06]))
                                 for a in np.linspace(0, .4414, 200)])
                self.width = 99 * np.linalg.norm(
                    path[:, None] - path[None], axis=2).max()
                pl.add_mesh(pv.lines_from_points(path, close=True).tube(.006),
                            color="#ff635c", lighting=False)
                self.dot = pl.add_mesh(pv.Sphere(radius=.016), color="#ffc86e",
                                       lighting=False)
            q_station = self.free.attitude(t)[0]
            tip = qt.rotate(q_station, np.array([0, 0, 6.06]))
            self.dot.position = tip
            numbers = [("Axis tilt", "1.0 deg", INK),
                       ("Port circle", f"{self.width:.1f} cm wide", GOLD),
                       ("Circle rate", "136 rpm", RED)]
            up = np.array([0, 1.0, 0])
        else:
            run, now = self.clock(t)
            x = self.sample(run, now)
            q_station = x["q_station"]
            M = self.pose(x["q"], x["p"])
            for a in self.tug:
                a.user_matrix = M
            if s.get("hud") == "sync":
                numbers = [("Tug spin", f"{x['spin']*9.5493:.1f} rpm", TEAL),
                           ("Station spin", "68.0 rpm", INK),
                           ("Video speed", f"{s['speed']}x", DIM)]
            elif s.get("hud") == "angle":
                bad = np.degrees(x["angle"]) > 2
                numbers = [("Prediction", "OFF" if run == "nopredict" else "ON",
                            RED if run == "nopredict" else TEAL),
                           ("Angle error", f"{np.degrees(x['angle']):.1f} deg",
                            RED if bad else TEAL), ("Limit", "2 deg", INK)]
            elif s.get("hud") == "dock":
                numbers = [("Gap", f"{max(x['gap'], 0):.2f} m", INK),
                           ("Lateral error", f"{1000*x['lateral']:.1f} mm", TEAL),
                           ("Angle error", f"{np.degrees(x['angle']):.2f} deg",
                            TEAL),
                           ("Spin", f"{x['spin']*9.5493:.1f} rpm", INK)]
                if x["phase"] == 5:
                    numbers.append(("Status", "DOCKED", GOLD))
            up = np.array([0, 0, 1.0])
        M = self.pose(q_station)
        for a in self.wheel:
            a.user_matrix = M

        (e0, e1), focus = s["eye"], np.array(s["focus"], float)
        w = u * u * (3 - 2 * u)
        eye = (1 - w) * np.array(e0, float) + w * np.array(e1, float)
        if self.fmt == "short":
            eye = focus + (eye - focus) * s.get("tall", 1.5)
        turn = np.array([1.0, 0, 0, 0])
        if s.get("chase"):                    # camera turns with the station
            ex = qt.rotate(q_station, np.array([1.0, 0, 0]))
            a = np.arctan2(ex[1], ex[0])
            turn = np.array([np.cos(a / 2), 0, 0, np.sin(a / 2)])
        pl.camera_position = [qt.rotate(turn, eye), qt.rotate(turn, focus),
                              qt.rotate(turn, up)]
        pl.camera.clipping_range = (.3, 3000)
        pl.render()                           # screenshot() alone reuses the old one
        return pl.screenshot(return_img=True), numbers


# ---------------------------------------------------------------------- cards
def ease(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def draw_cards(fmt, scene, t):
    """Cards that appear with the sentence they belong to."""
    from PIL import Image, ImageDraw
    W, H = SIZE[fmt]
    im = Image.new("RGB", (W, H), BACK)
    d = ImageDraw.Draw(im, "RGBA")
    cards, tall = scene["cards"], fmt == "short"
    cw, ch = (W - 140, 200) if tall else ((W - 180) // 2, 275)
    for i, (head, value, note, color, when) in enumerate(cards):
        a = ease((t - scene["times"][when][0]) / .4)
        if a <= 0:
            continue
        x = 70 if tall else 70 + (i % 2) * (cw + 40)
        y = 385 + i * (ch + 18) if tall else 185 + (i // 2) * (ch + 30)
        if tall and len(cards) > 4:
            raise ValueError("too many cards")
        y += (1 - a) * 30
        def fade(c):
            return tuple(int(b + (k - b) * a) for k, b in zip(c, BACK))
        d.rounded_rectangle((x, y, x + cw, y + ch), 22, fade((22, 31, 45)))
        d.rounded_rectangle((x, y, x + 10, y + ch), 5, fade(color))
        d.text((x + 40, y + 22), head, fade(DIM), font=font(34, True))
        d.text((x + 40, y + 66), value, fade(color),
               font=font(56 if tall else 62, True))
        d.text((x + 40, y + ch - 66), note, fade(INK), font=font(32))
    return im


_charts = {}


def draw_chart(fmt, scene, t):
    """A results chart that is revealed from left to right."""
    from PIL import Image
    W, H = SIZE[fmt]
    key = scene["chart"]
    if key not in _charts:
        import matplotlib
        matplotlib.use("agg")
        import matplotlib.pyplot as plt
        from phase5_verdict import FILE, RPM_LIST, TILT_LIST
        data = np.load(FILE)
        x = RPM_LIST if key == "rpm" else TILT_LIST
        y = 100 * data[key + "_success"].reshape(len(x), -1).mean(1)
        cw, ch = (W - 100, 900) if fmt == "short" else (W - 160, 610)
        pictures = []
        for show in (False, True):
            plt.rcParams.update({"font.size": 24 if fmt == "short" else 21,
                                 "font.family": "Segoe UI"})
            fig, ax = plt.subplots(figsize=(cw / 100, ch / 100), dpi=100)
            fig.patch.set_facecolor(np.array(BACK) / 255)
            ax.set_facecolor(np.array(BACK) / 255)
            ax.tick_params(colors="#c8d2dc")
            for sp in ax.spines.values():
                sp.set_color("#3a4757")
            ax.grid(color="#26313f")
            ax.set(xlim=(x[0], x[-1]), ylim=(-4, 104))
            ax.set_ylabel("Successful dockings [%]", color="#c8d2dc")
            ax.set_xlabel("Station spin [rpm]" if key == "rpm" else
                          "Tilt of the spin axis [deg]", color="#c8d2dc")
            if show:
                ax.plot(x, y, "o-", color="#59e3d0", lw=5, ms=13, clip_on=False)
                if key == "rpm":
                    ax.axvline(68, color="#ffc86e", ls="--", lw=3)
                    ax.text(67, 8, "68 rpm", color="#ffc86e", ha="right")
            fig.subplots_adjust(.13 if fmt == "short" else .07, .15, .97, .96)
            fig.canvas.draw()
            pictures.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
            plt.close(fig)
        _charts[key] = pictures
    base, full = _charts[key]
    out = np.full((H, W, 3), BACK, np.uint8)
    pic = base.copy()
    k = int(pic.shape[1] * ease((t - .5) / 3.5))
    pic[:, :k] = full[:, :k]
    y0 = 380 if fmt == "short" else 150
    x0 = (W - pic.shape[1]) // 2
    out[y0:y0 + pic.shape[0], x0:x0 + pic.shape[1]] = pic
    return Image.fromarray(out)


# --------------------------------------------------------------------- output
def ffmpeg():
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def render(fmt, i, only=None):
    """Render scene i to a silent file, or one picture at time `only`."""
    scenes = json.loads((BUILD / f"{fmt}.json").read_text(encoding="utf8"))
    scene = scenes[i]
    over = Overlay(fmt, scene)
    stage = Stage(fmt, scene) if "view" in scene else None

    def picture(t):
        if stage:
            return over.apply(*(lambda a: (a[0], t, a[1]))(stage.frame(t)))
        make = draw_cards if "cards" in scene else draw_chart
        return over.apply(make(fmt, scene, t), t, [])
    if only is not None:
        from PIL import Image
        Image.fromarray(picture(only * scene["length"])).save(
            BUILD / f"{fmt}_{i}_{int(100*only):02d}.png")
        return
    W, H = SIZE[fmt]
    pipe = subprocess.Popen(
        [ffmpeg(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt",
         "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v",
         "libx264", "-preset", "fast", "-crf", "17", "-pix_fmt", "yuv420p",
         "-threads", "4", str(BUILD / f"{fmt}_{i}.mp4")], stdin=subprocess.PIPE)
    for k in range(round(scene["length"] * FPS)):
        pipe.stdin.write(picture(k / FPS).tobytes())
    pipe.stdin.close()
    if pipe.wait():
        raise RuntimeError("ffmpeg failed")


def prepare(fmt):
    from storyboard import storyboard
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(lambda n: subprocess.run(
            [sys.executable, __file__, "record", n], check=True),
            ("camera", "nopredict")))
    scenes = storyboard(fmt)
    speak(fmt, scenes)
    timeline(fmt, scenes)
    (BUILD / f"{fmt}.json").write_text(json.dumps(scenes), encoding="utf8")
    soundtrack(fmt, scenes)
    print(fmt, "length", round(sum(s["length"] for s in scenes), 1), "s")
    return scenes


def main(fmt, preview=False):
    scenes = prepare(fmt)
    jobs = [[sys.executable, "-W", "ignore", __file__, "scene", fmt, str(i)]
            for i in range(len(scenes))]
    if preview:
        jobs = [j + [x] for j in jobs for x in ("0.45", "0.9")]
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(lambda j: subprocess.run(j, check=True), jobs))
    if preview:
        return
    listing = BUILD / f"{fmt}.txt"
    listing.write_text("".join(f"file '{fmt}_{i}.mp4'\n"
                               for i in range(len(scenes))))
    out = HERE / f"spinning_station_docking_{fmt}.mp4"
    subprocess.run([ffmpeg(), "-y", "-loglevel", "error", "-f", "concat",
                    "-i", str(listing), "-i", str(BUILD / f"{fmt}.wav"),
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                    "-movflags", "+faststart", "-shortest", str(out)],
                   check=True)
    print("written", out)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "record":
        record(a[1])
    elif a[0] == "scene":
        render(a[1], int(a[2]), float(a[3]) if len(a) > 3 else None)
    else:
        main(a[0], "--preview" in a)
