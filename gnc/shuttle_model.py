"""Kestrel, an original exploration shuttle shaped as a lifting body: flat belly,
rounded back, blunt nose and two canted fins that carry thruster pods. The
docking port is in the belly. Graphite with electric blue.
x = nose, z = docking axis, hatch on -z. Panels are separate solids with gaps,
so that light shows the seams."""
import numpy as np
import pyvista as pv
from scipy.interpolate import PchipInterpolator
from params import H_HATCH
from station_model import MATERIALS, assemble, box, cylinder, ring, sphere

X, Y, Z = np.eye(3)


def frame(axis):
    """Two directions that complete a right-handed frame with axis."""
    w = np.asarray(axis, float) / np.linalg.norm(axis)
    u = np.cross(Y if abs(w[1]) < .9 else X, w)
    u /= np.linalg.norm(u)
    return u, np.cross(w, u), w


def lathe(profile, axis=(1, 0, 0), origin=(0, 0, 0), sides=72):
    """Surface of revolution through the (position, radius) points."""
    p = np.array(profile, float)
    a = np.linspace(0, 2 * np.pi, sides + 1)
    u, v, w = frame(axis)
    around = np.cos(a)[None, :, None] * u + np.sin(a)[None, :, None] * v
    pts = p[:, 1, None, None] * around + p[:, 0, None, None] * w
    pts = pts + np.asarray(origin, float)
    return pv.StructuredGrid(pts[..., 0][..., None], pts[..., 1][..., None],
                             pts[..., 2][..., None])


def tube(points, radius, sides=10):
    pts = np.array(points, float)
    line = pv.lines_from_points(pts)
    return line.tube(radius=radius, n_sides=sides, capping=True)


NOSE, TAIL = 4.75, -4.1
# hull half width, height above and depth below the axis, over sqrt(t):
# t runs from the nose (0) to the tail (1)
WIDE = PchipInterpolator([0, .12, .3, .6, 1], [2.45, 2.45, 2.32, 2.24, 2.30])
HIGH = PchipInterpolator([0, .1, .25, .45, .7, 1], [1.8, 1.9, 2.2, 2.25, 1.78, 1.2])
DEEP = PchipInterpolator([0, .1, .25, .5, 1], [1.7, 1.65, 1.55, 1.32, .95])


def lift(x):
    """The nose bends slightly upwards."""
    return .20 * np.clip((np.asarray(x, float) - 1) / 3.75, 0, 1)**2


def hull(x, a):
    """Distance of the skin from the hull line; the angle a starts from +z."""
    x, a = np.broadcast_arrays(np.asarray(x, float), np.asarray(a, float))
    t = np.clip((NOSE - x) / (NOSE - TAIL), 0, 1)
    up = np.cos(a) > 0
    n = np.where(up, 2.1, 4.0)                       # round back, flat belly
    tall = np.where(up, HIGH(t), DEEP(t))
    r = (np.abs(np.sin(a) / WIDE(t))**n + np.abs(np.cos(a) / tall)**n)**(-1 / n)
    return np.sqrt(t) * r


def on_hull(x, a, h=0.0):
    """Point at the height h above the skin."""
    r = hull(x, a) + h
    x = np.broadcast_to(x, r.shape)
    return np.stack([x, r * np.sin(a), r * np.cos(a) + lift(x)], axis=-1)


def panel(x0, x1, a0, a1, low, high, nx=0):
    """Curved plate on the hull, between two heights above it."""
    nx = nx or max(3, int((x1 - x0) / .07))
    na = max(4, int(abs(a1 - a0) / .07) + 1)
    x, a = np.meshgrid(np.linspace(x0, x1, nx), np.linspace(a0, a1, na),
                       indexing="ij")
    pts = np.stack([on_hull(x, a, h) for h in (low, high)], axis=2)
    return pv.StructuredGrid(pts[..., 0], pts[..., 1], pts[..., 2])


def label(text, x, a, h, height, side=1):
    """Letters wrapped on the hull around x, readable from outside."""
    m = pv.Text3D(text, depth=.01).triangulate().subdivide(1)
    p = m.points - np.array(m.center)
    p *= height / (m.bounds[3] - m.bounds[2])
    m.points = on_hull(x - side * p[:, 0], a - side * p[:, 1] / 1.6,
                       h + p[:, 2] * .2)
    return m


FIN_ROOT, FIN_TIP = np.array([-3.05, 2.0, .12]), np.array([-4.15, 3.62, 1.62])
# centers of the four thruster blocks: beside the nose and on the fin tips
THRUSTERS = [np.array([x, y * s, z]) for s in (-1, 1) for x, y, z in (
    (2.35, float(hull(2.35, np.pi / 2)) + .05, .05), FIN_TIP)]


def wing(s, chord0, chord1, thick, start=0.0, stop=1.0, nose=0.0):
    """Tapered fin from FIN_ROOT to FIN_TIP. start and stop choose a part of the
    chord, counted from the leading edge."""
    u = np.linspace(0, 1, 28)
    c = start + (stop - start) * (1 - np.cos(np.pi * u)) / 2
    t = 2.6 * (.2969 * np.sqrt(c) - .126 * c - .3516 * c**2 + .2843 * c**3
               - .1036 * c**4) + nose
    out = (FIN_TIP - FIN_ROOT) * [0, 1, 1]
    normal = np.cross(X, out / np.linalg.norm(out))
    rows = []
    for k in np.linspace(0, 1, 7):
        o = FIN_ROOT + (FIN_TIP - FIN_ROOT) * k
        chord = chord0 + (chord1 - chord0) * k
        line = o + (chord * (.5 - c))[:, None] * X
        off = (thick * (1 - .45 * k) * t)[:, None] * normal
        rows.append(np.stack([line - off, line + off], axis=1))
    p = np.stack(rows) * [1, s, 1]
    return pv.StructuredGrid(p[..., 0], p[..., 1], p[..., 2])


def build_shuttle():
    parts = {m: [] for m in MATERIALS}
    rng = np.random.default_rng(5)

    def add(mat, *meshes):
        for mesh in meshes:
            s = mesh.extract_surface(algorithm=None).triangulate().clean()
            s = s.compute_normals(split_vertices=False, consistent_normals=True,
                                  auto_orient_normals=True)
            s.clear_data()
            parts[mat].append(s)

    # --------------------------------------------------------------- hull skin
    u = np.linspace(0, 1, 100)                       # dense near the nose
    x = NOSE - (NOSE - TAIL) * u**2
    xx, aa = np.meshgrid(x, np.linspace(0, 2 * np.pi, 145), indexing="ij")
    p = on_hull(xx, aa, -.012)
    add("carbon", pv.StructuredGrid(*(p[..., k][..., None] for k in range(3))))
    w0, w1, wide = 2.62, 3.72, np.radians(66)        # windshield
    cuts = [-4.08, -3.72, -2.9, -2.05, -1.2, -.35, .5, 1.3, 1.62, 2.50, 3.84,
            4.30]
    edges = np.radians([0, 22, 44, 66, 84, 97, 122, 140, 160, 180])
    for i, (x0, x1) in enumerate(zip(cuts, cuts[1:])):
        for k, (b0, b1) in enumerate(zip(edges, edges[1:])):
            for s in (-1, 1):
                a0, a1 = sorted((s * b0, s * b1))
                if i == 9 and k < 3:
                    continue                         # windshield
                h = .028 + .004 * rng.integers(0, 3)
                mat = "graphite" if k < 5 else "dark"
                if i in (0, 7) and k < 5 or k == 4:
                    mat = "blue"                     # bands and chine line
                plate = panel(x0 + .008, x1 - .008, a0 + .006, a1 - .006, 0, h)
                add(mat, plate)
                if i in (1, 2, 3, 4) and k < 2:      # solar cells on the back
                    add("cells", panel(x0 + .05, x1 - .05, a0 + .03, a1 - .03,
                                       h - .01, h + .012))
    add("dark", panel(4.31, 4.735, 0, 2 * np.pi, 0, .03, 14))   # nose cap

    # -------------------------------------------------------------- windshield
    add("carbon", panel(2.51, 3.83, -wide, wide, 0, .02, 20))
    pane = wide / 2.5
    for k in range(-2, 3):
        c = pane * k
        add("metal", panel(w0, w1, c - pane / 2 + .018, c + pane / 2 - .018,
                           0, .040, 18))
        add("glass", panel(w0 + .05, w1 - .05, c - pane / 2 + .055,
                           c + pane / 2 - .055, .03, .050, 18))
    add("graphite", panel(2.51, w0 - .01, -wide, wide, 0, .06),
        panel(w1 + .01, 3.83, -wide, wide, 0, .06))
    for s in (-1, 1):
        for x0 in (1.72, 2.12):                      # cockpit side windows
            a = s * np.radians(58)
            add("metal", panel(x0, x0 + .34, a - .17, a + .17, .02, .055))
            add("glass", panel(x0 + .04, x0 + .30, a - .13, a + .13, .05, .064))
        for x0 in (-.95, -.15):                      # cabin windows
            a = s * np.radians(58)
            add("metal", panel(x0, x0 + .42, a - .10, a + .10, .02, .055))
            add("glass", panel(x0 + .05, x0 + .37, a - .07, a + .07, .05, .064))
        add("white", label("KESTREL", .42, s * np.radians(74), .042, .25, side=s))
        a = s * np.radians(50)                       # handrail
        add("metal", tube([on_hull(np.array(x), np.array(a), h) for x, h in
                           ((.55, .02), (.59, .12), (1.18, .12), (1.22, .02))],
                          .016))
        for x0, b in ((3.55, 128), (3.1, 134)):      # lights under the nose
            c = on_hull(np.array(x0), np.array(s * np.radians(b)), .02)
            add("metal", cylinder(c, X, .09, .22, 28))
            add("lamp", cylinder(c + .11 * X, X, .07, .03, 28))
        c = on_hull(np.array(1.45), np.array(s * .25), 0)
        add("metal", tube([c, c + [-.18, .08 * s, .55]], .010))
        for x0 in (4.02, 4.16):                      # flush sensors
            a = s * np.radians(80)
            add("carbon", panel(x0, x0 + .08, a - .10, a + .10, .02, .036))
    for x0, r in ((.9, .19), (-3.85, .15)):          # blisters on the back
        c = on_hull(np.array(x0), np.array(0.0), .01)
        add("carbon", sphere(c, r, (1.7, 1, .45)))

    # -------------------------------------------------------------------- fins
    for s in (-1, 1):
        add("graphite", wing(s, 2.35, 1.05, .20, .12, .74))
        add("blue", wing(s, 2.35, 1.05, .20, 0, .115))
        add("dark", wing(s, 2.35, 1.05, .20, .75, 1.0, .02))     # elevon
        add("metal", tube([FIN_ROOT * [1, s, 1] + [-.62, 0, 0],
                           FIN_TIP * [1, s, 1] + [-.28, 0, 0]], .035))
        c = FIN_ROOT * [1, s, 1]
        add("graphite", sphere(c + [.05, -.05 * s, 0], .30, (4.2, .8, .8)))
        o = FIN_TIP * [1, s, 1]                      # pod on the tip
        add("graphite", lathe([(-.75, 0), (-.70, .10), (-.35, .19), (.2, .20),
                               (.62, .13), (.80, 0)], X, o, 40))
        add("lamp", sphere(o + .80 * X, .04))

    # ------------------------------------------------------- tail and engines
    a = np.linspace(0, 2 * np.pi, 145)
    rim = [on_hull(np.full(145, TAIL), a, h) for h in (.03, -.09, -.11)]
    rim[2] = rim[2] + .20 * X
    rim.append(np.tile([TAIL + .20, 0, 0], (145, 1)))
    p = np.stack(rim)
    add("carbon", pv.StructuredGrid(*(p[..., k][..., None] for k in range(3))))
    for z in np.linspace(-.78, .98, 15):             # radiator slats
        side = float(hull(TAIL, np.arctan2(1.9, z)) * np.sin(np.arctan2(1.9, z)))
        add("metal", box((TAIL + .17, 0, z), (.04, 2 * side - .32, .03)))
    add("graphite", box((TAIL + .10, 0, .10), (.16, .74, 1.10)))
    add("blue", box((TAIL + .02, 0, .60), (.03, .60, .05)))
    add("metal", box((TAIL + .02, .24, .08), (.05, .05, .30)))
    for y in (-1.08, 1.08):
        o = np.array([TAIL + .02, y, .05])
        t = np.linspace(0, 1, 18)
        out = [(-.30 - .98 * q, .18 + .40 * q**.6) for q in t]
        add("nozzle", lathe(out + [(x, r - .022) for x, r in out[::-1]], X, o, 64))
        add("metal", lathe([(-.30, .18), (-.20, .22), (-.05, .40), (.12, .46)],
                           X, o, 48))
        for q in (.15, .4, .68, .98):
            x, r = -.30 - .98 * q, .18 + .40 * q**.6
            add("metal", lathe([(x - .014, r), (x - .014, r + .02),
                                (x + .014, r + .02), (x + .014, r)], X, o, 64))
        for b in np.radians((45, 135, 225, 315)):
            d = np.array([0, np.sin(b), np.cos(b)])
            add("silver", tube([o + .10 * X + .56 * d, o - .52 * X + .36 * d], .024))

    # ---------------------------------------------------------- docking module
    # tunnel and docking ring; the contact face is at z = -H_HATCH
    down = -Z
    add("white", lathe([(.7, 1.40), (1.60, 1.40), (1.70, 1.30)], down))
    add("metal", lathe([(1.66, 1.2), (1.66, 1.52), (1.76, 1.56), (1.86, 1.56),
                        (1.90, 1.50), (1.90, 1.2)], down))
    add("carbon", lathe([(1.88, 1.42), (2.06, 1.42), (2.08, 1.36)], down))
    add("silver", ring(-H_HATCH, 1.05, 1.40, .15))
    add("carbon", cylinder((0, 0, -1.93), Z, 1.06, .08))
    add("metal", cylinder((0, 0, -1.98), Z, .62, .04), cylinder(
        (0, 0, -2.01), Z, .12, .05, 24))
    for i in range(12):                              # hooks and struts
        a = 2 * np.pi * i / 12
        d = np.array([np.cos(a), np.sin(a), 0])
        add("metal", cylinder(1.47 * d - 2.03 * Z, Z, .05, .22, 14))
        add("carbon", cylinder(1.23 * d - 2.19 * Z, Z, .035, .03, 12))
    for i in range(3):                               # guide petals
        a = 2 * np.pi * i / 3 + .5
        t = np.linspace(a - .30, a + .30, 9)
        z = np.array([-1.96, -2.2, -2.40])
        shrink = np.array([1, .8, .35])
        rad = np.array([.93, .90, .80])
        pts = np.array([[[(r + o) * np.cos(a + (q - a) * k),
                          (r + o) * np.sin(a + (q - a) * k), h]
                         for o in (0, .03)] for q in t
                        for r, h, k in zip(rad, z, shrink)])
        pts = pts.reshape(9, 3, 2, 3)
        add("silver", pv.StructuredGrid(pts[..., 0], pts[..., 1], pts[..., 2]))
    for a in np.radians((45, 135, 225, 315)):        # lamps and range sensors
        c = np.array([1.62 * np.cos(a), 1.62 * np.sin(a), -1.62])
        add("metal", cylinder(c, Z, .12, .24, 24))
        add("lamp", cylinder(c - .13 * Z, Z, .09, .03, 24))
    add("red", box((0, 1.60, -2.02), (.30, .16, .12)))

    # -------------------------------------------------------- thruster blocks
    for o in THRUSTERS:
        s = np.sign(o[1])
        add("carbon", sphere(o - [0, .08 * s, 0], .30, (1.45, .75, .92)))
        add("blue", cylinder(o + .17 * s * Y, Y, .17, .06, 28))
        for d in (X, -X, Z, -Z, s * Y):
            far = .29 if abs(d[1]) < .5 else .23
            for e in (-.09, .09):
                side = e * (Y if abs(d[1]) < .5 else X)
                add("nozzle", lathe([(0, .025), (.05, .045), (.14, .075),
                                     (.14, .066), (.02, .02)], d,
                                    o + side + far * d, 24))
    return assemble(parts, 32)
