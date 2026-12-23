"""Phase 2 in 3D: the shuttle spins up until the station looks still.
  python phase2_view3d.py            real-time window
  python phase2_view3d.py --video    MP4 file
  add --chase to put the camera on the rotating axes"""
import sys
import time
import numpy as np
import pyvista as pv
import quaternions as qt
from attitude_sim import simulate
from params import DT_CTRL, H_HATCH, H_PORT, RESULTS
from phase1_view3d import VIDEO, add_body, make_scene, pose
from shuttle_model import build_shuttle
from station_model import MATERIALS, build

CHASE = "--chase" in sys.argv
GAP = 10.0                                           # between the ports [m]
START, END, FPS = 45.0, 70.0, 60
TILT = np.radians(1.0)


def main():
    print("simulating...")
    r = simulate(TILT, duration=END + 1)
    station = r["station"]
    axis = station.axis[0]
    center = axis * (H_PORT + GAP + H_HATCH)

    pl = make_scene("Phase 2 - Synchronization")
    pl.add_light(pv.Light(position=(60, -90, -70), color="#dfe8ff",
                          intensity=1.5))            # lights the port side
    station_actors = add_body(pl, build(), MATERIALS)
    shuttle_actors = add_body(pl, build_shuttle(), MATERIALS)
    eye, focus = np.array([26.0, -30.0, 33.0]), np.array([0, 0, 9.0])
    pl.camera_position = [eye, focus, (0, 0, 1)]
    text = pl.add_text("", position="upper_left", font_size=14, color="white")

    def draw(t):
        i = min(int(t / DT_CTRL), len(r["t"]) - 2)
        # interpolate the shuttle between two saved samples
        q0, q1 = r["q"][i, 0], r["q"][i + 1, 0]
        step = qt.to_rotvec(qt.multiply(qt.conjugate(q0), q1))
        q = qt.multiply(q0, qt.from_rotvec(step * (t / DT_CTRL - i)))
        for actors, M in ((station_actors, pose(station.attitude(t)[0])),
                          (shuttle_actors, pose(q, center))):
            for a in actors:
                a.user_matrix = M
        if CHASE:
            m = station.mean_attitude(t)[0]
            pl.camera_position = [qt.rotate(m, eye), qt.rotate(m, focus),
                                  qt.rotate(m, np.array([0, 0, 1.0]))]
        pl.camera.clipping_range = (1, 3000)
        text.set_text("upper_left",
                      f"t = {t:5.2f} s\n"
                      f"relative rate = {np.degrees(r['rate'][i, 0])/6:6.2f}"
                      f" rpm\nattitude error = "
                      f"{np.degrees(r['angle'][i, 0]):6.2f} deg")

    if VIDEO:
        name = "phase2_chase.mp4" if CHASE else "phase2.mp4"
        pl.open_movie(RESULTS / name, framerate=FPS, quality=8,
                      macro_block_size=1)
        for k in range(round((END - START) * FPS)):
            draw(START + k / FPS)
            pl.write_frame()
        pl.close()
        return

    is_open = [True]
    pl.show(interactive_update=True, auto_close=False)
    pl.iren.add_observer("ExitEvent", lambda *_: is_open.clear())
    start = time.perf_counter()
    while is_open:                                   # repeats in a loop
        draw(START + (time.perf_counter() - start) % (END - START))
        pl.update()
    pl.close()


if __name__ == "__main__":
    main()