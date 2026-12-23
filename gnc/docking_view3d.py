"""Phases 3-6 in 3D: complete docking replay.
  python docking_view3d.py                    real-time window
  python docking_view3d.py --case abort       ideal | camera | nopredict | abort
  add --chase for rotating axes, --video for an MP4 file, --from 80 to skip"""
import argparse
import time
import numpy as np
import pyvista as pv
import quaternions as qt
from docking_sim import PHASES, nominal, simulate
from params import DT_CTRL, RESULTS
from phase1_view3d import add_body, make_scene, pose
from shuttle_model import build_shuttle
from station_model import MATERIALS, build

FPS = 60
CASES = {
    "ideal": dict(nav="true"),
    "camera": dict(),
    "nopredict": dict(predict=False),
    "abort": dict(tilt=0.3),
}


def replay(name):
    """Run one case and return a function state(t) for the animation."""
    options = dict(CASES[name])
    tilt = np.radians(options.pop("tilt", 0.05))
    r = simulate(nominal(tilt=tilt, ecc=0.005), record=True, **options)
    L = r["log"]
    last = len(L["t"]) - 2

    def state(t):
        i = int(np.clip(t / DT_CTRL, 0, last))
        f = np.clip(t / DT_CTRL - i, 0, 1)
        p = (1 - f) * L["p"][i, 0] + f * L["p"][i + 1, 0]
        q0, q1 = L["q"][i, 0], L["q"][i + 1, 0]
        q = qt.multiply(q0, qt.from_rotvec(f * qt.to_rotvec(
            qt.multiply(qt.conjugate(q0), q1))))
        return i, p, q, r["station"].attitude(t)[0]
    return r, L, state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", choices=CASES, default="camera")
    ap.add_argument("--chase", action="store_true")
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--from", dest="start", type=float, default=0.0)
    a = ap.parse_args()
    print("simulating...")
    r, L, state = replay(a.case)
    end = L["t"][-1]
    print("result:", r["cause"][0])
    pl = make_scene("Docking")
    pl.add_light(pv.Light(position=(60, -90, -70), color="#dfe8ff",
                          intensity=1.5))
    wheel = add_body(pl, build(), MATERIALS)
    tug = add_body(pl, build_shuttle(), MATERIALS)
    text = pl.add_text("", position="upper_left", font_size=14, color="white")
    eye, focus = np.array([30.0, -36, 34]), np.array([0, 0, 10.0])

    def draw(t):
        i, p, q, q_station = state(t)
        for actor in wheel:
            actor.user_matrix = pose(q_station)
        for actor in tug:
            actor.user_matrix = pose(q, p)
        m = r["station"].mean_attitude(t)[0] if a.chase else np.eye(4)[0]
        pl.camera_position = [qt.rotate(m, eye), qt.rotate(m, focus),
                              qt.rotate(m, np.array([0, 0, 1.0]))]
        pl.camera.clipping_range = (1, 3000)
        text.set_text("upper_left",
                      f"{PHASES[L['phase'][i, 0]]}   t = {t:5.1f} s\n"
                      f"gap = {max(L['gap'][i, 0], 0):5.2f} m\n"
                      f"lateral = {100*L['lateral'][i, 0]:7.2f} cm\n"
                      f"angle = {np.degrees(L['angle'][i, 0]):6.2f} deg\n"
                      f"tug spin = {L['spin'][i, 0]*60/(2*np.pi):5.1f} rpm")

    if a.video:
        name = f"docking_{a.case}{'_chase' if a.chase else ''}.mp4"
        pl.open_movie(RESULTS / name, framerate=FPS, quality=8,
                      macro_block_size=1)
        for k in range(round((end - a.start) * FPS)):
            draw(a.start + k / FPS)
            pl.write_frame()
        pl.close()
        return
    is_open = [True]
    pl.show(interactive_update=True, auto_close=False)
    pl.iren.add_observer("ExitEvent", lambda *_: is_open.clear())
    start = time.perf_counter()
    while is_open:
        draw(a.start + (time.perf_counter() - start) % (end - a.start))
        pl.update()
    pl.close()


if __name__ == "__main__":
    main()
