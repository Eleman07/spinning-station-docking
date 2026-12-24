"""Helianthus Station: an original design, a wheel shaped like a sunflower.
A continuous copper-and-ivory tube, three spokes, a spherical hub and sixteen
solar petals. Returns {material: mesh}; z axis = port axis, meters."""
import numpy as np
import pyvista as pv
from params import H_PORT, R_STATION as R

PETALS = 16
# color, metallic, roughness, self-lit
MATERIALS = {
    "ivory":  ("#efe6d2", 0.05, 0.50, False),
    "teal":   ("#1f6f78", 0.25, 0.40, False),
    "copper": ("#c8713a", 0.35, 0.35, False),
    "dark":   ("#24303a", 0.30, 0.50, False),
    "solar":  ("#2747a6", 0.35, 0.25, False),
    "red":    ("#e5383b", 0.05, 0.50, False),
    "window": ("#ffe3a3", 0.00, 0.40, True),
    "glow":   ("#59e3d0", 0.00, 0.40, True),
    # used by the shuttle
    "white":  ("#e4e6e6", 0.00, 0.60, False),
    "graphite": ("#565d66", 0.25, 0.42, False),
    "blue": ("#1a63ff", 0.10, 0.40, False),
    "metal":  ("#8b9096", 0.80, 0.38, False),
    "carbon": ("#1b1d20", 0.10, 0.60, False),
    "foil":   ("#c99a45", 0.90, 0.30, False),
    "silver": ("#c2c6ca", 0.90, 0.28, False),
    "nozzle": ("#5a4a42", 0.85, 0.35, False),
    "glass":  ("#0b1420", 0.30, 0.08, False),
    "cells":  ("#15224d", 0.40, 0.22, False),
    "lamp":   ("#fff4dc", 0.00, 0.40, True),
}


def box(center, size):
    c, d = np.array(center, float), np.array(size, float) / 2
    return pv.Box(np.column_stack([c - d, c + d]).ravel())


def cylinder(center, axis, radius, length, sides=48):
    return pv.Cylinder(center=center, direction=axis, radius=radius,
                       height=length, resolution=sides)


def sphere(center, radius, scale=(1, 1, 1)):
    s = pv.Sphere(radius=radius, theta_resolution=64, phi_resolution=48)
    return s.scale(scale, inplace=False).translate(center, inplace=False)


def ring(z, r_in, r_out, h, sides=96):
    d = pv.Disc(center=(0, 0, z), inner=r_in, outer=r_out, c_res=sides)
    return d.triangulate().extrude((0, 0, h), capping=True)


def torus(radius, tube, squash=1.0, start=0.0, stop=360.0):
    """Tube around z, optionally only an arc of it (degrees)."""
    a = np.radians(np.linspace(start, stop, max(8, int((stop-start)/2)) + 1))
    b = np.linspace(0, 2 * np.pi, 37)
    A, B = np.meshgrid(a, b, indexing="ij")
    r = radius + tube * np.cos(B)
    return pv.StructuredGrid(r * np.cos(A), r * np.sin(A),
                             tube * squash * np.sin(B))


def petal():
    """One solar petal along +y, starting outside the wheel."""
    y = np.linspace(0, 1, 15)
    half = 3.6 * np.sin(np.pi * (0.12 + 0.80 * y))**0.8
    pts, faces = [], []
    for yi, h in zip(y, half):
        for z in (-.06, .06):
            pts += [(-h, 14 * yi, z), (h, 14 * yi, z)]
    for i in range(len(y) - 1):
        a, b = 4 * i, 4 * i + 4
        faces += [4, a+2, a+3, b+3, b+2, 4, a+1, a, b, b+1,
                  4, a, a+2, b+2, b, 4, a+3, a+1, b+1, b+3]
    faces += [4, 0, 1, 3, 2]
    n = 4 * len(y)
    faces += [4, n-4, n-2, n-1, n-3]
    return pv.PolyData(np.array(pts), faces), y, half


def assemble(parts, angle=30):
    meshes = {}
    for mat, pieces in parts.items():
        if not pieces:
            continue
        m = pieces[0].append_polydata(*pieces[1:]) if pieces[1:] else pieces[0]
        meshes[mat] = m.compute_normals(split_vertices=True,
                                        feature_angle=angle,
                                        auto_orient_normals=False)
    return meshes


def build(marker=True):
    parts = {m: [] for m in MATERIALS}

    def add(mat, mesh, turn=0.0):
        s = mesh.extract_surface(algorithm=None).triangulate()
        s.clear_data()
        parts[mat].append(s.rotate_z(turn, inplace=False))

    # wheel: smooth tube with copper ribs, a teal belt and a line of windows
    add("ivory", torus(R, 3.0, 0.9))
    for i in range(48):
        add("copper" if i % 3 == 0 else "teal",
            torus(R, 3.08, 0.9, 7.5 * i - .35, 7.5 * i + .35))
    for z in (-2.45, 2.45):
        add("teal", ring(z - .2, R - 1.3, R + 1.3, .4, 160))
    for i in range(96):
        if i % 8 != 0:
            add("window", box((0, R - 2.98, .35), (.95, .14, .5)), 3.75 * i)
            add("window", box((0, R + 2.98, .35), (.95, .14, .5)), 3.75 * i)

    # solar petals
    shape, y, half = petal()
    for i in range(PETALS):
        g = 360 / PETALS * i
        first = marker and i == 0
        add("red" if first else "solar", shape.translate((0, R + 4.2, 0)), g)
        add("copper", cylinder((0, R + 3.6, 0), (0, 1, 0), .35, 2.2, 20), g)
        add("copper", box((0, R + 11.2, 0), (.22, 14, .3)), g)
        for yi in (.2, .4, .6, .8):
            h = np.interp(yi, y, half)
            add("ivory", box((0, R + 4.2 + 14 * yi, 0), (2 * h, .12, .2)), g)

    # three spokes, each made of a slender tunnel and two cables
    for g in (0, 120, 240):
        add("ivory", cylinder((0, 17.2, 0), (0, 1, 0), 1.15, 25), g)
        for yy in np.arange(8, 28, 4):
            add("teal", cylinder((0, yy, 0), (0, 1, 0), 1.35, .5), g)
        for s in (-1, 1):
            add("copper", pv.Tube(pointa=(0, 3.5, 2.6 * s),
                                  pointb=(0, 29.5, 1.2 * s),
                                  radius=.09, n_sides=10), g)

    # hub: sphere with an equatorial belt
    add("ivory", sphere((0, 0, 0), 5.0, (1, 1, .86)))
    add("copper", ring(-.45, 4.8, 5.25, .9))
    for i in range(18):
        add("window", box((0, 4.72, 1.35), (.7, .25, .45)), 20 * i + 10)
    add("teal", cylinder((0, 0, -4.7), (0, 0, 1), 1.6, 1.4))
    add("copper", pv.Tube(pointa=(0, 0, -5), pointb=(0, 0, -11), radius=.12))
    add("glow", sphere((0, 0, -11), .3))

    # docking port: the contact face is at z = H_PORT
    add("teal", cylinder((0, 0, 4.7), (0, 0, 1), 1.75, 2.1, 64))
    add("dark", ring(H_PORT - .32, .9, 1.95, .17))
    add("copper", ring(H_PORT - .15, 1.05, 1.4, .15))
    add("dark", cylinder((0, 0, H_PORT - .3), (0, 0, 1), .95, .1))
    for i in range(12):
        add("glow", box((0, 1.72, H_PORT - .13), (.22, .12, .06)), 30 * i)
    add("red", box((0, 2.05, H_PORT - .22), (.35, .3, .16)))
    return assemble(parts)
