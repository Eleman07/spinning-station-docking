"""Kestrel, an original orbital tug: a central cabin with round ends, two side
tanks, an open frame and a docking tunnel in the middle.
x = nose, z = docking axis. The hatch is on the -z side."""
import numpy as np
import pyvista as pv
from params import H_HATCH
from station_model import MATERIALS, assemble, box, cylinder, ring, sphere


def capsule(center, radius, length, scale=0.7):
    x, y, z = center
    end = length / 2
    return [cylinder(center, (1, 0, 0), radius, length, 64),
            sphere((x + end, y, z), radius, (scale, 1, 1)),
            sphere((x - end, y, z), radius, (scale, 1, 1))]


def build_shuttle():
    parts = {m: [] for m in MATERIALS}

    def add(mat, mesh):
        s = mesh.extract_surface(algorithm=None).triangulate()
        s.clear_data()
        parts[mat].append(s)

    # cabin
    for m in capsule((0.2, 0, 0), 1.45, 7.2):
        add("ivory", m)
    for x in (-3.2, -1.9, 1.9, 3.2):
        add("teal", cylinder((x, 0, 0), (1, 0, 0), 1.50, .28, 64))
    for a in np.radians((-70, -35, 0, 35, 70)):      # panoramic windows
        d = np.array([.75 * np.cos(a) + .1, np.sin(a), -.25])
        d /= np.linalg.norm(d)
        c = np.array([3.8, 0, 0]) + d * np.array([1.015, 1.45, 1.45])
        add("window", cylinder(c, d, .24, .12, 24))
        add("copper", cylinder(c - .03 * d, d, .31, .10, 24))
    for s in (-1, 1):
        for x in (-2.6, 2.55):
            add("window", cylinder((x, 1.40 * s, -.25), (0, 1, 0), .24, .14, 24))

    # side tanks and frame
    for s in (-1, 1):
        for m in capsule((-.6, 2.75 * s, .1), 1.0, 4.6, .8):
            add("copper", m)
        for x in (-2.4, -.6, 1.2):
            add("dark", cylinder((x, 2.75 * s, .1), (1, 0, 0), 1.04, .16, 48))
            for z in (-.55, .65):
                add("teal", pv.Tube(pointa=(x, 1.1 * s, z),
                                    pointb=(x, 2.1 * s, z * .9), radius=.12))
        # thruster clusters on short booms
        for x in (-3.9, 2.9):
            add("dark", pv.Tube(pointa=(x * .75, 2.6 * s, .1),
                                pointb=(x, 3.5 * s, .1), radius=.1))
            add("teal", sphere((x, 3.55 * s, .1), .34))
            for d in ((1, 0, 0), (-1, 0, 0), (0, s, 0), (0, 0, 1), (0, 0, -1)):
                c = np.array([x, 3.55 * s, .1]) + .42 * np.array(d)
                add("dark", pv.Cone(center=c, direction=-np.array(d),
                                    height=.3, radius=.15, resolution=24))
    # main engines
    add("dark", cylinder((-4.3, 0, 0), (1, 0, 0), 1.0, .6))
    for y in (-.55, .55):
        add("copper", pv.Cone(center=(-5.0, y, 0), direction=(1, 0, 0),
                              height=1.2, radius=.5, resolution=40,
                              capping=False))
    # radiators and antenna on the far side
    for s in (-1, 1):
        add("solar", box((-.6, 1.55 * s, 1.55), (3.6, 1.7, .08)))
    add("ivory", cylinder((2.3, 0, 1.75), (0, 0, 1), .7, .1))
    add("copper", cylinder((2.3, 0, 1.55), (0, 0, 1), .1, .5, 16))

    # docking tunnel, contact face at z = -H_HATCH
    add("teal", cylinder((0, 0, -1.55), (0, 0, 1), 1.5, .9, 64))
    add("dark", ring(-H_HATCH + .15, .9, 1.85, .17))
    add("copper", ring(-H_HATCH, 1.05, 1.4, .15))
    add("dark", cylinder((0, 0, -H_HATCH + .25), (0, 0, 1), .95, .1))
    add("red", box((0, 1.95, -H_HATCH + .24), (.35, .3, .16)))
    return assemble(parts, 25)
