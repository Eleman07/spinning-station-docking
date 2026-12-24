"""Cinematic films of the simulated docking, 60 frames per second.
  python video/make_video.py full            1920x1080, YouTube
  python video/make_video.py short           1080x1920, YouTube Short
  python video/make_video.py full --stills   two pictures per shot
  python video/make_video.py full --keep     reuse the shots already rendered
  python video/make_video.py full --music FILE   your music, not the generated one
Needs Blender 5 or newer and an NVIDIA GPU. If Blender is not found, set the
BLENDER variable to its path. Run gnc/phase5_verdict.py first."""
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "gnc")]
BUILD = HERE / "build"
BUILD.mkdir(exist_ok=True)
FPS, BEAT = 60, 0.625
PARALLEL = 3                                 # shots rendered at once
SIZE = {"full": (1920, 804), "short": (1080, 1920)}       # rendered picture
CANVAS = {"full": (1920, 1080), "short": (1080, 1920)}    # with black bars


def blender():
    found = os.environ.get("BLENDER") or shutil.which("blender")
    if not found:
        found = sorted(Path("C:/Program Files/Blender Foundation").glob(
            "Blender */blender.exe"))[-1]
    return str(found)


def ffmpeg():
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def record(name):
    """Simulate one docking and keep what the pictures need."""
    from docking_sim import nominal, simulate
    r = simulate(nominal(tilt=np.radians(0.05), ecc=0.005), record=True,
                 predict=name == "camera")
    L = r["log"]
    np.savez(BUILD / f"run_{name}.npz", contact=r["time"][0], t=L["t"],
             **{k: L[k][:, 0] for k in (
                 "p", "q", "q_station", "gap", "lateral", "angle", "spin",
                 "phase", "force", "torque")})


def export_models():
    from shuttle_model import build_shuttle
    from station_model import build
    data = {}
    for prefix, meshes in (("station", build()), ("tug", build_shuttle())):
        for name, m in meshes.items():
            m = m.triangulate()
            data[f"{prefix}|{name}|v"] = np.asarray(m.points, np.float32)
            data[f"{prefix}|{name}|f"] = m.faces.reshape(-1, 4)[:, 1:]
            data[f"{prefix}|{name}|n"] = np.asarray(m.point_normals, np.float32)
    np.savez(BUILD / "models.npz", **data)


# ------------------------------------------------------------------ animation
def look_at(eye, focus, up):
    from scipy.spatial.transform import Rotation
    f = focus - eye
    f /= np.linalg.norm(f, axis=1, keepdims=True)
    r = np.cross(f, up)
    r /= np.linalg.norm(r, axis=1, keepdims=True)
    u = np.cross(r, f)
    q = Rotation.from_matrix(np.stack([r, u, -f], axis=2)).as_quat()
    return smooth_sign(np.roll(q, 1, axis=1))


def smooth_sign(q):
    flip = np.cumprod(np.r_[1, np.where((q[1:] * q[:-1]).sum(1) < 0, -1, 1)])
    return q * flip[:, None]


def sample(run, t):
    """Interpolate a recorded run at the times t."""
    import quaternions as qt
    L = np.load(BUILD / f"run_{run}.npz")
    L = {k: L[k] for k in L.files}
    end = L["t"][-1] - .1                       # docked: keep turning afterwards
    late = np.maximum(t - end, 0)
    x = np.clip(np.minimum(t, end) / .02, 0, len(L["t"]) - 1.001)
    i, f = x.astype(int), (x % 1)[:, None]
    out = {}
    for k in ("p", "force", "torque"):
        out[k] = (1 - f) * L[k][i] + f * L[k][i + 1]
    for k in ("gap", "lateral", "angle", "spin"):
        out[k] = (1 - f[:, 0]) * L[k][i] + f[:, 0] * L[k][i + 1]
    first = np.flatnonzero(L["phase"] == 5)
    out["docked"] = L["phase"][i] == 5
    if len(first):                              # keep the values at contact
        for k in ("lateral", "angle"):
            out[k][out["docked"]] = L[k][first[0] - 1]
        out["force"][out["docked"]] = out["torque"][out["docked"]] = 0
    for k in ("q", "q_station"):
        a, b = L[k][i], L[k][i + 1]
        out[k] = qt.multiply(a, qt.from_rotvec(f * qt.to_rotvec(
            qt.multiply(qt.conjugate(a), b))))
    if late.any():
        spin = qt.from_axis_angle(np.array([0, 0, 1.0]), 68 * np.pi / 30 * late)
        for k in ("q", "q_station"):
            out[k] = qt.multiply(spin, out[k])
        out["p"] = qt.rotate(spin, out["p"])
    return out


def plumes(force, torque):
    """Share the simulated force and torque among the thruster blocks."""
    from scipy.ndimage import gaussian_filter1d
    from scipy.spatial.transform import Rotation
    from params import F_MAX, TAU_MAX
    from shuttle_model import THRUSTERS
    where, turn, level = [], [], []
    for c in THRUSTERS:
        s = np.sign(c[1])
        for d in np.array([(1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1),
                           (0, s, 0)], float):
            exit_ = c + d * (.43 if d[1] == 0 else .37)
            arm = np.cross(exit_, -d)
            use = np.maximum(force @ -d / F_MAX, 0)
            use += np.maximum(torque @ arm / (np.linalg.norm(arm) * TAU_MAX), 0)
            side = np.array([0, 1.0, 0]) if d[1] == 0 else np.array([1.0, 0, 0])
            z = Rotation.align_vectors([d], [[0, 0, 1]])[0].as_quat()
            for e in (-.09, .09):
                where.append(exit_ + e * side)
                turn.append(np.roll(z, 1))
                level.append(np.clip(gaussian_filter1d(1.6 * use, 1.5), 0, 1))
    return np.array(where), np.array(turn), np.array(level).T


def animate(fmt, i, s):
    """All matrices of one shot, one row per frame."""
    import quaternions as qt
    from guidance import Station
    n = round(s["bars"] * 4 * BEAT * FPS) + 1
    v = np.arange(n) / FPS                      # video time
    wobble = s.get("kind") == "wobble"
    run = s.get("run", "camera")
    if wobble:
        station = Station(np.radians(1.0))
        t = v + sum(x["bars"] for x in s["before"]) * 4 * BEAT
        x = dict(q_station=np.array([station.attitude(a)[0] for a in t]))
        trail = np.array([qt.rotate(station.attitude(a)[0], np.array([0, 0, 6.03]))
                          for a in np.linspace(0, .4414, 240)])
    else:
        contact = float(np.load(BUILD / f"run_{run}.npz")["contact"])
        t = (contact + v - s["contact"] * BEAT if "contact" in s
             else s["at"] + v * s["speed"])
        x, trail = sample(run, t), np.zeros((0, 3))
    # camera
    u = (np.linspace(0, 1, n))[:, None]
    u = .6 * u + .4 * u * u * (3 - 2 * u)
    eye = (1 - u) * np.array(s["eye"][0]) + u * np.array(s["eye"][1])
    focus = (1 - u) * np.array(s["focus"][0]) + u * np.array(s["focus"][1])
    far = np.linalg.norm(eye - focus, axis=1, keepdims=True)
    shake = sum(np.sin(v[:, None] * w + np.array([0, 2.1, 4.2]) * k) / k for k, w in
                ((1, 1.7), (2, 3.9), (3, 7.3))) * .0016
    if "impact" in s:
        dt = v - s["impact"] * BEAT
        hit = np.where(dt >= 0, np.exp(-np.maximum(dt, 0) * 5), 0)[:, None]
        shake = shake + .010 * hit * np.sin(v[:, None] * np.array([71, 83, 97]))
    focus = focus + shake * far
    up = np.tile([0, 0, 1.0], (n, 1))
    if s["axes"] == "station":
        ex = qt.rotate(x["q_station"], np.tile([1.0, 0, 0], (n, 1)))
        a = np.arctan2(ex[:, 1], ex[:, 0]) / 2
        turn = np.c_[np.cos(a), 0 * a, 0 * a, np.sin(a)]
        eye, focus, up = (qt.rotate(turn, w) for w in (eye, focus, up))
    elif s["axes"] == "tug":
        eye, focus = (x["p"] + qt.rotate(x["q"], w) for w in (eye, focus))
        up = qt.rotate(x["q"], up)
    sun = np.array(s["sun"], float)
    sun_q = look_at(sun[None] / np.linalg.norm(sun), np.zeros((1, 3)),
                    np.array([[0, 0, 1.0]]))[0]
    away = focus[n // 2] - eye[n // 2]           # rim light: behind the subject
    away[2] = 0
    away = away / np.linalg.norm(away) + np.array([0, 0, .55])
    rim_q = look_at(away[None], np.zeros((1, 3)), np.array([[0, 0, 1.0]]))[0]
    debris = np.zeros((0, 7))
    if "debris" in s:                            # a cloud around the view line
        rng = np.random.default_rng(i + 40)
        m = s["debris"]
        depth = rng.uniform(.10, .75, m)[:, None]
        place = eye[n // 2] + depth * (focus[n // 2] - eye[n // 2])
        place = place + rng.normal(size=(m, 3)) * depth * far.mean() * .30
        speed = rng.normal(size=(m, 3)) * .012 * far.mean() * depth
        size = rng.uniform(.25, 1, m)**2 * s.get("debris_size", 1.0)
        debris = np.c_[place - speed * v[-1] / 2, speed, size]
    zero = np.zeros((n, 3))
    where, turn, level = plumes(x.get("force", zero), x.get("torque", zero))
    file = BUILD / f"{fmt}_{i}.npz"
    np.savez(file, models=str(BUILD / "models.npz"), size=SIZE[fmt],
             station_q=smooth_sign(x["q_station"]), show_tug=not wobble,
             tug_p=x.get("p", zero), tug_q=smooth_sign(x.get("q", x["q_station"])),
             plume_p=where, plume_q=turn, plume_level=level,
             arrows=np.array([s.get("arrows", False)]), trail=trail,
             sun=sun, sun_q=sun_q, rim=s.get("rim", 1.6), rim_q=rim_q,
             debris=debris, alarm=s.get("alarm", False), fill=.085, soft=s.get("dim", 1) < .5, lens=s["lens"], cam_p=eye,
             cam_q=look_at(eye, focus, up), exposure=s.get("exposure", 0.25),
             fstop=0.0, focus_distance=float(far.mean()))
    if not wobble:
        np.savez(BUILD / f"{fmt}_{i}_hud.npz", **{k: x[k] for k in (
            "gap", "lateral", "angle", "spin", "docked")})
    return file


# --------------------------------------------------------------------- output
def run_blender(file, out, *frames):
    p = subprocess.run([blender(), "-b", "--factory-startup", "-P",
                        str(HERE / "blender_scene.py"), "--", str(file), str(out),
                        *map(str, frames)], capture_output=True, text=True,
                       encoding="utf8", errors="replace")
    if "Traceback" in p.stdout + p.stderr or p.returncode:
        raise RuntimeError((p.stdout + p.stderr)[-3000:])


def prepare(fmt):
    from storyboard import storyboard
    todo = [n for n in ("camera", "nopredict")
            if not (BUILD / f"run_{n}.npz").exists()]
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(lambda n: subprocess.run(
            [sys.executable, __file__, "record", n], check=True), todo))
    export_models()
    shots = storyboard(fmt)
    chapter = 0
    for i, s in enumerate(shots):
        s["before"] = []
        if s.get("kind") == "wobble" and i and shots[i-1].get("kind") == "wobble":
            s["before"] = [x for x in shots[:i] if x.get("kind") == "wobble"]
        animate(fmt, i, s)
        s.pop("before")
        chapter += "chapter" in s
        s["chapter_number"] = chapter
    (BUILD / f"{fmt}.json").write_text(json.dumps(shots), encoding="utf8")
    return shots


def finish(fmt, i):
    """Color grading and text on one rendered shot."""
    subprocess.run([sys.executable, "-W", "ignore", str(HERE / "look.py"), fmt,
                    str(i)], check=True)


def main(fmt, *options):
    music = options[options.index("--music") + 1] if "--music" in options else None
    options = [o for o in options if o != music]
    shots = prepare(fmt)
    pick = [int(o) for o in options if o.isdigit()] or range(len(shots))
    if "--stills" in options:
        from look import still
        def two(i):
            n = round(shots[i]["bars"] * 4 * BEAT * FPS)
            frames = [int(n * .4), int(n * .85)]
            run_blender(BUILD / f"{fmt}_{i}.npz", BUILD / f"{fmt}_{i}", *frames)
            for k in frames:
                still(fmt, i, k)
        with ThreadPoolExecutor(PARALLEL) as pool:
            list(pool.map(two, pick))
        return

    def one(i):
        raw = BUILD / f"{fmt}_{i}_raw.mp4"
        part = BUILD / f"{fmt}_{i}_part.mp4"
        if "--keep" not in options or not raw.exists():
            run_blender(BUILD / f"{fmt}_{i}.npz", part)
            part.replace(raw)
        finish(fmt, i)
        print(f"{fmt}: shot {i + 1}/{len(shots)} ready", flush=True)
    with ThreadPoolExecutor(PARALLEL) as pool:
        list(pool.map(one, pick))
    assemble(fmt, shots, music)


def level_music(file, out, chain="[0:a]anull"):
    """Bring a track to -15 LUFS (YouTube plays at -14) without clipping."""
    def run(extra, *target):
        return subprocess.run([ffmpeg(), "-y", "-hide_banner", "-i", str(file),
                               "-filter_complex", chain + extra, *target],
                              capture_output=True, text=True, errors="replace",
                              check=True).stderr
    level = run(",ebur128", "-f", "null", "-")
    level = float(level.rsplit("I:", 1)[1].split("LUFS")[0])
    run(f",volume={-15 - level}dB,alimiter=limit=0.84:level=0:release=120,"
        "aresample=48000", "-ac", "2", str(out))


def fit_music(file, fmt, total, out):
    """Cut a music file on the cues of the storyboard, level it and fade it."""
    from storyboard import MUSIC_CUES
    cues = MUSIC_CUES[fmt]
    cross, parts, names = 1.6, [], []
    for k, (at, source) in enumerate(cues):
        end = cues[k + 1][0] + cross if k + 1 < len(cues) else total
        parts.append(f"[0:a]atrim={source}:{source + end - at},"
                     f"asetpts=PTS-STARTPTS[p{k}]")
        names.append(f"[p{k}]")
    chain, last = ";".join(parts), names[0]
    for k in range(1, len(names)):
        chain += f";{last}{names[k]}acrossfade=d={cross}:c1=tri:c2=tri[x{k}]"
        last = f"[x{k}]"
    chain += (f";{last}aresample=48000,afade=t=in:d=0.8,"
              f"afade=t=out:st={total - 4}:d=4")

    level_music(file, out, chain)


def assemble(fmt, shots, music=None):
    wav, total = BUILD / f"{fmt}.wav", sum(s["bars"] for s in shots) * 4 * BEAT
    if music:
        fit_music(music, fmt, total, wav)
    else:
        from music import compose
        raw = BUILD / f"{fmt}_raw.wav"
        compose(shots, raw)
        level_music(raw, wav)
    listing = BUILD / f"{fmt}.txt"
    listing.write_text("".join(f"file '{fmt}_{i}_done.mp4'\n"
                               for i in range(len(shots))))
    out = HERE / f"spinning_station_docking_{fmt}.mp4"
    subprocess.run([ffmpeg(), "-y", "-loglevel", "error", "-f", "concat",
                    "-i", str(listing), "-i", str(wav),
                    "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac",
                    "-b:a", "256k", "-movflags", "+faststart", "-shortest",
                    str(out)], check=True)
    print("written", out)


if __name__ == "__main__":
    if sys.argv[1] == "record":
        record(sys.argv[2])
    else:
        main(*sys.argv[1:])
