"""Phase 1 in 3D.  python phase1_view3d.py          real-time window
                  python phase1_view3d.py --video  MP4 file"""
import sys
import time
import numpy as np
import pyvista as pv
import quaternions as qt
import rigid_body as rb
from params import J_STATION, OMEGA, RESULTS
from station_model import MATERIALS, build

VIDEO = "--video" in sys.argv
TILT = np.radians(1.0)
DURATION, FPS = 10.0, 60
SUBSTEPS = 2                                         # RK4 steps per frame


def add_body(pl, meshes, materials):
    actors = []
    for name, mesh in meshes.items():
        color, metallic, roughness, lit = materials[name]
        actors.append(pl.add_mesh(
            mesh, color=color, pbr=not lit, metallic=metallic,
            roughness=roughness, lighting=not lit, smooth_shading=False))
    return actors


def pose(q, p=(0, 0, 0)):
    M = np.eye(4)
    M[:3, :3] = np.stack([qt.rotate(q, e) for e in np.eye(3)], axis=1)
    M[:3, 3] = p
    return M


def make_scene(title):
    pl = pv.Plotter(off_screen=VIDEO, window_size=(1920, 1080),
                    lighting="none", title=title)
    pl.set_background("#020308")
    rng = np.random.default_rng(1)                   # stars
    s = rng.normal(size=(3000, 3))
    s *= 900 / np.linalg.norm(s, axis=1, keepdims=True)
    for block, size in ((s[:2600], 1.5), (s[2600:], 3)):
        pl.add_points(block, color="white", point_size=size, lighting=False)
    for pos, col, power in (((120, -160, 140), "#fff3e0", 4.0),
                            ((-150, 60, 40), "#7fa8ff", 1.0),
                            ((0, 0, 200), "#ffffff", 0.7)):
        pl.add_light(pv.Light(position=pos, color=col, intensity=power))
    pl.enable_anti_aliasing("ssaa")
    return pl


def main():
    pl = make_scene("Phase 1 - Free station")
    actors = add_body(pl, build(), MATERIALS)
    pl.camera_position = [(62, -78, 62), (0, 0, 0), (0, 0, 1)]
    pl.camera.clipping_range = (1, 3000)
    text = pl.add_text("", position="upper_left", font_size=14, color="white")

    x = rb.initial_state(OMEGA, TILT)
    dt = 1 / FPS / SUBSTEPS

    def draw(k):
        M = pose(x[:4])
        for a in actors:
            a.user_matrix = M
        t = k / FPS
        text.set_text("upper_left",
                      f"t = {t:5.2f} s\nturns = {t*OMEGA/(2*np.pi):5.2f}\n"
                      f"68 rpm, 1 deg tilt")

    if VIDEO:
        pl.open_movie(RESULTS / "phase1.mp4", framerate=FPS, quality=8,
                      macro_block_size=1)
        for k in range(round(DURATION * FPS)):
            draw(k)
            pl.write_frame()
            for _ in range(SUBSTEPS):
                x = rb.rk4_step(x, J_STATION, dt)
        pl.close()
        return

    is_open = [True]
    pl.show(interactive_update=True, auto_close=False)
    pl.iren.add_observer("ExitEvent", lambda *_: is_open.clear())
    start, k = time.perf_counter(), 0
    while is_open:
        target = int((time.perf_counter() - start) * FPS)
        while k < target:                            # stay in real time
            for _ in range(SUBSTEPS):
                x = rb.rk4_step(x, J_STATION, dt)
            k += 1
        draw(k)
        pl.update()
    pl.close()


if __name__ == "__main__":
    main()