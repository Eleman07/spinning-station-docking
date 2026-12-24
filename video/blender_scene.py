"""Runs inside Blender: builds the scene of one shot and renders it.
Called by make_video.py:  blender -b -P blender_scene.py -- shot.npz out [frames]"""
import sys
import bpy
import numpy as np

shot_file, out, *stills = sys.argv[sys.argv.index("--") + 1:]
S = np.load(shot_file)
M = np.load(str(S["models"]))
FPS = 60
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene


# ------------------------------------------------------------------ materials
class Nodes:
    """Small helper to write shader graphs as expressions."""

    def __init__(self, name):
        self.mat = bpy.data.materials.new(name)
        self.mat.use_nodes = True
        self.t = self.mat.node_tree
        self.t.nodes.clear()
        self.out = self.t.nodes.new("ShaderNodeOutputMaterial")

    def __call__(self, kind, output=0, set=None, **inputs):
        n = self.t.nodes.new("ShaderNode" + kind)
        for k, v in (set or {}).items():
            setattr(n, k, v)
        for k, v in inputs.items():
            k = int(k[1:]) if k[0] == "i" and k[1:].isdigit() else k.replace("_", " ")
            if isinstance(v, bpy.types.NodeSocket):
                self.t.links.new(v, n.inputs[k])
            else:
                n.inputs[k].default_value = v
        self.last = n
        return n.outputs[output]

    def math(self, op, a, b=0.0, c=0.0):
        return self("Math", set={"operation": op}, i0=a, i1=b, i2=c)

    def ramp(self, x, *stops):
        y = self("ValToRGB", i0=x)
        r = self.last.color_ramp
        while len(r.elements) < len(stops):
            r.elements.new(.5)
        for e, (p, c) in zip(r.elements, stops):
            e.position = p
            e.color = (*c, 1) if isinstance(c, tuple) else (c, c, c, 1)
        return y

    def mix(self, f, a, b):
        self("Mix", set={"data_type": "RGBA"}, i0=f)
        n = self.last
        for k, v in ((6, a), (7, b)):
            if isinstance(v, bpy.types.NodeSocket):
                self.t.links.new(v, n.inputs[k])
            else:
                n.inputs[k].default_value = v
        return n.outputs[2]

    def surface(self, shader):
        self.t.links.new(shader, self.out.inputs[0])
        return self.mat


def rgb(h):
    c = np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)]) / 255
    return (*np.where(c < .04045, c / 12.92, ((c + .055) / 1.055)**2.4), 1)


def painted(name, color, rough=.55, metal=0.0, polar=False, dirt=.18, panels=0):
    """Painted or metal surface: slight dirt, roughness changes, seams."""
    n = Nodes(name)
    p = n("TexCoord", 3)
    big = n("TexNoise", Vector=p, Scale=.9, Detail=4.0, Roughness=.65)
    fine = n("TexNoise", Vector=p, Scale=14.0, Detail=2.0)
    dark = n.ramp(big, (.30, 1 - dirt * 1.6), (.62, 1.0))
    base = n.mix(1.0, rgb(color), dark)
    n.last.blend_type = "MULTIPLY"
    height = n.math("MULTIPLY", fine, .15)
    if panels:
        xyz = p
        if polar:                               # seams that follow the wheel
            n("SeparateXYZ", Vector=p)
            x, y, z = n.last.outputs
            r = n.math("SQRT", n.math("ADD", n.math("MULTIPLY", x, x),
                                      n.math("MULTIPLY", y, y)))
            u = n.math("MULTIPLY", n.math("ARCTAN2", y, x), 32.0)
            v = n.math("MULTIPLY", n.math("ARCTAN2", z, n.math(
                "SUBTRACT", r, 32.0)), 3.0)
            xyz = n("CombineXYZ", X=u, Y=v, Z=0.0)
        tone = n("TexBrick", set={"offset": .5}, Vector=xyz, Scale=1.0,
                 Color1=(1, 1, 1, 1), Color2=(.80, .82, .84, 1),
                 Mortar=(.16, .17, .18, 1), Mortar_Size=.014, Mortar_Smooth=.1,
                 Brick_Width=panels, Row_Height=panels * .52)
        seam = n.last.outputs[1]
        base = n.mix(1.0, base, tone)
        n.last.blend_type = "MULTIPLY"
        height = n.math("SUBTRACT", height, seam)
    bump = n("Bump", Strength=.25, Distance=.02, Height=height)
    ro = n.math("ADD", rough - .12, n.math("MULTIPLY", big, .24))
    return n.surface(n("BsdfPrincipled", Base_Color=base, Roughness=ro,
                       Metallic=metal, Normal=bump))


def foil(name, color):
    """Multilayer insulation: crinkled metal film."""
    n = Nodes(name)
    p = n("TexCoord", 3)
    a = n("TexVoronoi", set={"feature": "F1"}, Vector=n.mix(
        .12, p, n("TexNoise", 1, Vector=p, Scale=5.0)), Scale=8.0)
    b = n("TexNoise", Vector=p, Scale=22.0, Detail=2.0)
    bump = n("Bump", Strength=.75, Distance=.05,
             Height=n.math("ADD", a, n.math("MULTIPLY", b, .4)))
    return n.surface(n("BsdfPrincipled", Base_Color=rgb(color), Metallic=1.0,
                       Roughness=.24, Normal=bump))


def cells(name, polar):
    n = Nodes(name)
    p = n("TexCoord", 3)
    if polar:
        n("SeparateXYZ", Vector=p)
        x, y, _ = n.last.outputs
        r = n.math("SQRT", n.math("ADD", n.math("MULTIPLY", x, x),
                                  n.math("MULTIPLY", y, y)))
        p = n("CombineXYZ", X=n.math("MULTIPLY", n.math("ARCTAN2", y, x), 40.0),
              Y=r, Z=0.0)
    w = .8 if polar else .12
    c = n("TexBrick", set={"offset": 0.0}, Vector=p, Scale=1.0,
          Color1=rgb("#0c1838"), Color2=rgb("#16264f"), Mortar=rgb("#8d97a6"),
          Mortar_Size=w * .035, Brick_Width=w, Row_Height=w)
    return n.surface(n("BsdfPrincipled", Base_Color=c, Roughness=.22,
                       Metallic=.35, Coat_Weight=.6, Coat_Roughness=.05))


def light(name, color, power):
    n = Nodes(name)
    return n.surface(n("Emission", Color=rgb(color), Strength=power))


def glass(name):
    n = Nodes(name)
    return n.surface(n("BsdfPrincipled", Base_Color=rgb("#0a1420"),
                       Roughness=.04, Coat_Weight=1.0, Coat_Roughness=.02,
                       Emission_Color=rgb("#ffcf8a"), Emission_Strength=.012))


STATION = {
    "ivory": lambda: painted("ivory", "#cfd0cc", .5, polar=True, panels=2.4),
    "teal": lambda: painted("teal", "#2b4147", .45, .3),
    "copper": lambda: painted("copper", "#8f6a4c", .38, .8),
    "dark": lambda: painted("dark", "#26292d", .45, .5),
    "solar": lambda: cells("solar", True),
    "red": lambda: painted("red", "#b3261e", .45),
    "window": lambda: light("window", "#ffd9a0", 5.0),
    "glow": lambda: light("glow", "#8ff5e6", 9.0),
}
TUG = {
    "white": lambda: painted("white", "#d9dad8", .62, dirt=.22),
    "graphite": lambda: painted("graphite", "#626a73", .40, .35, dirt=.28),
    "blue": lambda: painted("blue", "#0f5cff", .38, dirt=.22),
    "dark": lambda: painted("dark2", "#2a2d32", .62, .1, dirt=.25),
    "metal": lambda: painted("metal", "#8a8d90", .36, .95),
    "carbon": lambda: painted("carbon", "#1d1f22", .55, .15),
    "foil": lambda: foil("foil", "#d9a24a"),
    "silver": lambda: foil("silver", "#c9ccd0"),
    "nozzle": lambda: painted("nozzle", "#8d7461", .32, .95),
    "glass": lambda: glass("glass"),
    "cells": lambda: cells("cells", False),
    "lamp": lambda: light("lamp", "#fff1d6", 30.0),
    "red": lambda: painted("red2", "#b3261e", .45),
}


# ------------------------------------------------------------------- geometry
def link(ob, parent=None):
    scene.collection.objects.link(ob)
    ob.parent = parent
    return ob


def mesh(name, verts, faces, normals=None, mat=None, parent=None):
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(verts))
    me.vertices.foreach_set("co", np.asarray(verts, np.float32).ravel())
    k = faces.shape[1]
    me.loops.add(faces.size)
    me.loops.foreach_set("vertex_index", faces.astype(np.int32).ravel())
    me.polygons.add(len(faces))
    me.polygons.foreach_set("loop_start", np.arange(0, faces.size, k, np.int32))
    me.update(calc_edges=True)
    me.polygons.foreach_set("use_smooth", np.ones(len(faces), bool))
    if normals is not None:
        me.normals_split_custom_set_from_vertices(normals)
    if mat:
        me.materials.append(mat)
    return link(bpy.data.objects.new(name, me), parent)


def body(prefix, materials):
    root = link(bpy.data.objects.new(prefix, None))
    for key in M.files:
        kind, name, what = key.split("|")
        if kind == prefix and what == "v" and name in materials:
            mesh(key, M[key], M[f"{kind}|{name}|f"], M[f"{kind}|{name}|n"],
                 materials[name](), root)
    return root


def animate(ob, loc=None, quat=None, scale=None):
    """Write one key per frame directly into the curves."""
    ob.rotation_mode = "QUATERNION"
    act = bpy.data.actions.new(ob.name)
    ob.animation_data_create().action = act
    for path, data in (("location", loc), ("rotation_quaternion", quat),
                       ("scale", scale)):
        if data is None:
            continue
        for i in range(data.shape[1]):
            c = act.fcurve_ensure_for_datablock(ob, path, index=i)
            c.keyframe_points.add(len(data))
            c.keyframe_points.foreach_set("co", np.c_[
                np.arange(len(data)), data[:, i]].ravel())
            c.keyframe_points.foreach_set("interpolation",
                                          np.ones(len(data), np.int32))
            c.update()


station = body("station", STATION)
animate(station, quat=S["station_q"])
if S["show_tug"]:
    tug = body("tug", TUG)
    animate(tug, S["tug_p"], S["tug_q"])

    # thruster plumes, driven by the simulated force and torque
    n = Nodes("plume")
    n("SeparateXYZ", Vector=n("TexCoord", 3))
    z = n.last.outputs[2]
    core = n.math("POWER", n.math("SUBTRACT", 1.0, n("LayerWeight", 1, Blend=.5)), 2.0)
    fall = n.math("POWER", n.math("SUBTRACT", 1.0, n.math("MINIMUM", z, 1.0)), 2.0)
    n.surface(n("AddShader", i0=n("BsdfTransparent"), i1=n(
        "Emission", Color=rgb("#a9cdff"),
        Strength=n.math("MULTIPLY", n.math("MULTIPLY", core, fall), 1.6))))
    a = np.linspace(0, 2 * np.pi, 13)[:-1]
    ringv = lambda r, h: np.c_[r * np.cos(a), r * np.sin(a), 0 * a + h]
    cone = np.vstack([ringv(.05, 0), ringv(.35, 1.0), [[0, 0, 0], [0, 0, 1]]])
    i = np.arange(12)
    j = (i + 1) % 12
    tri = np.vstack([np.c_[i, j, j + 12], np.c_[i, j + 12, i + 12],
                     np.c_[j, i, 0 * i + 24], np.c_[i + 12, j + 12, 0 * i + 25]])
    for k in range(len(S["plume_p"])):
        level = S["plume_level"][:, k]
        if level.max() < .02:
            continue
        ob = mesh(f"plume{k}", cone, tri, mat=n.mat, parent=tug)
        ob.location = S["plume_p"][k]
        size = np.where(level < .02, 0, .35 + 1.5 * level)
        animate(ob, quat=np.repeat(S["plume_q"][k][None], len(level), 0),
                scale=np.c_[size * .7, size * .7, size])

if S["arrows"].any():                           # port and tug directions
    for parent, color, z in ((station, "#59e3d0", 6.0), (tug, "#ff5a4d", 2.75)):
        v = np.array([[s * .07, y, z + h] for y in (2.4, 13.0)
                      for s in (-1, 1) for h in (-.02, .02)])
        f = np.array([[0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5],
                      [0, 2, 3, 1], [4, 5, 7, 6]])
        mesh("arrow" + color, v, f, mat=light("a" + color, color, 6.0),
             parent=parent)
if len(S["debris"]):                            # drifting fragments
    kinds = [painted("chip", "#b9bab6", .5, .3), foil("scrap", "#c9973f"),
             painted("strut", "#3a3d42", .4, .6)]
    chaos = np.random.default_rng(12)
    end = len(S["cam_p"]) - 1
    for k, (px, py, pz, vx, vy, vz, size) in enumerate(S["debris"]):
        kind = k % 3
        if kind == 2:                           # bent strut
            grid = chaos.normal(size=(8, 3)) * .12 + np.array(
                [[a, b, c * 7] for a in (-.12, .12) for b in (-.12, .12)
                 for c in (-.12, .12)])
        else:                                   # torn plate
            grid = chaos.normal(size=(8, 3)) * .16 + np.array(
                [[a, b, c] for a in (-.6, .6) for b in (-.45, .45)
                 for c in (-.025, .025)])
        quad = np.array([[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6],
                         [0, 2, 6, 4], [1, 5, 7, 3]])
        ob = mesh(f"debris{k}", grid * size, quad, mat=kinds[kind])
        ob.data.polygons.foreach_set("use_smooth", np.zeros(6, bool))
        t = np.arange(end + 1)[:, None] / FPS
        axis = chaos.normal(size=3)
        axis /= np.linalg.norm(axis)
        turn = chaos.uniform(.3, 1.6) * t / 2 + chaos.uniform(0, 6)
        animate(ob, np.array([px, py, pz]) + t * np.array([vx, vy, vz]),
                np.c_[np.cos(turn), np.sin(turn) * axis])
if S["alarm"]:                                  # red beacons on the wheel
    pulse = np.exp(-4.5 * (np.arange(len(S["cam_p"])) / FPS / .625 % 1))
    red = Nodes("beacon")
    red.surface(red("Emission", Color=rgb("#ff1f12"), Strength=1.0))
    node = red.last
    assert node.type == "EMISSION"
    bulbs = []
    for k in range(6):
        a = np.pi / 3 * k + .3
        for z in (-3.1, 3.1):
            bpy.ops.mesh.primitive_uv_sphere_add(radius=.35, location=(
                32 * np.cos(a), 32 * np.sin(a), z))
            bpy.context.object.data.materials.append(red.mat)
            bpy.context.object.parent = station
        data = bpy.data.lights.new("alarm", "POINT")
        data.color, data.shadow_soft_size = (1, .06, .03), .4
        ob = link(bpy.data.objects.new("alarm", data), station)
        ob.location = (28.0 * np.cos(a), 28.0 * np.sin(a), 4.2)
        bulbs.append(data)
    for f in range(len(pulse)):
        node.inputs["Strength"].default_value = 60 * pulse[f]
        node.inputs["Strength"].keyframe_insert("default_value", frame=f)
        for data in bulbs:
            data.energy = 16000 * pulse[f]
            data.keyframe_insert("energy", frame=f)
if len(S["trail"]):                             # wobble circle of the port
    p = S["trail"]
    curve = bpy.data.curves.new("trail", "CURVE")
    curve.dimensions, curve.bevel_depth = "3D", .0035
    sp = curve.splines.new("POLY")
    sp.points.add(len(p) - 1)
    sp.points.foreach_set("co", np.c_[p, np.ones(len(p))].ravel())
    sp.use_cyclic_u = True
    curve.materials.append(light("trail", "#ff5a4d", 14.0))
    link(bpy.data.objects.new("trail", curve))
    bpy.ops.mesh.primitive_uv_sphere_add(radius=.011, location=(0, 0, 6.03))
    dot = bpy.context.object
    dot.data.materials.append(light("dot", "#ffd27a", 30.0))
    dot.parent = station


# ---------------------------------------------------------- planet, sky, light
sun_dir = S["sun"] / np.linalg.norm(S["sun"])
R, H = 6371.0, 420.0


def globe(name, radius, mat):
    a, b = np.meshgrid(np.linspace(0, np.pi, 257), np.arange(512) * np.pi / 256,
                       indexing="ij")
    v = radius * np.stack([np.sin(a) * np.cos(b), np.sin(a) * np.sin(b),
                           np.cos(a)], -1).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(256), np.arange(512), indexing="ij")
    k = (j + 1) % 512
    f = np.stack([i * 512 + j, i * 512 + 512 + j, i * 512 + 512 + k,
                  i * 512 + k], -1).reshape(-1, 4)
    ob = mesh(name, v, f, v / radius, mat)
    ob.location = (0, 0, -(R + H))
    ob.rotation_mode = "XYZ"
    return ob


n = Nodes("planet")
p = n("VectorMath", set={"operation": "SCALE"}, i0=n("TexCoord", 3), Scale=1 / R)
warp = n("TexNoise", 1, Vector=p, Scale=5.0, Detail=5.0)
q = n("VectorMath", set={"operation": "ADD"}, i0=p, i1=n(
    "VectorMath", set={"operation": "SCALE"}, i0=warp, Scale=.10))
land = n("TexNoise", Vector=q, Scale=4.5, Detail=8.0, Roughness=.62)
soil = n("TexNoise", Vector=p, Scale=38.0, Detail=5.0, Roughness=.65)
ground = n.ramp(soil, (.32, (.030, .048, .022)), (.52, (.105, .085, .050)),
                (.72, (.23, .18, .12)))
is_land = n.ramp(land, (.525, 0.0), (.535, 1.0))
sea = n.ramp(land, (.40, (.0035, .012, .035)), (.53, (.008, .045, .065)))
c1 = n("TexNoise", Vector=n("VectorMath", set={"operation": "ADD"}, i0=p, i1=n(
    "VectorMath", set={"operation": "SCALE"}, i0=n(
        "TexNoise", 1, Vector=p, Scale=9.0, Detail=6.0), Scale=.075)),
    Scale=13.0, Detail=8.0, Roughness=.66)
c2 = n("TexNoise", Vector=p, Scale=3.2, Detail=4.0)
cloud = n.ramp(n.math("ADD", n.math("MULTIPLY", c1, .72),
                      n.math("MULTIPLY", c2, .42)), (.555, 0.0), (.72, 1.0))
col = n.mix(cloud, n.mix(is_land, sea, ground), (.78, .80, .83, 1))
rough = n.math("MAXIMUM", n.math("MAXIMUM", cloud, is_land), .32)
globe("planet", R, n.surface(n("BsdfPrincipled", Base_Color=col, Roughness=rough,
      Normal=n("Bump", Strength=.55, Distance=9.0, Height=cloud))))

n = Nodes("air")
facing = n.math("SUBTRACT", 1.0, n("LayerWeight", 1, Blend=.5))
geo = n("NewGeometry", 1)
lit = n("VectorMath", 1, set={"operation": "DOT_PRODUCT"}, i0=geo,
        i1=tuple(sun_dir))
lit = n.ramp(n.math("ADD", n.math("MULTIPLY", lit, .5), .5), (.42, 0.0), (.68, 1.0))
haze = n.ramp(facing, (0.0, 0.0), (.10, .55), (.17, 1.0), (.26, .24), (.60, .05),
              (1.0, .025))
haze = n.math("MULTIPLY", n.math("MULTIPLY", haze, lit),
              n.math("SUBTRACT", 1.0, n("NewGeometry", 6)))
em = n("Emission", Color=(.16, .42, 1.0, 1), Strength=n.math("MULTIPLY", haze, 1.9))
air = globe("air", R + 95, n.surface(n("AddShader", i0=em, i1=n("BsdfTransparent"))))
air.visible_shadow = air.visible_diffuse = air.visible_glossy = False

rng = np.random.default_rng(4)                  # stars
c = rng.normal(size=(5000, 3))
c *= 19000 / np.linalg.norm(c, axis=1, keepdims=True)
size = 4.0 + 13 * rng.random(5000)[:, None, None]**9
octa = np.vstack([np.eye(3), -np.eye(3)])
f = np.array([[0, 1, 2], [1, 3, 2], [3, 4, 2], [4, 0, 2], [1, 0, 5], [3, 1, 5],
              [4, 3, 5], [0, 4, 5]])
mesh("stars", (c[:, None] + size * octa).reshape(-1, 3),
     (np.arange(5000)[:, None, None] * 6 + f).reshape(-1, 3),
     mat=light("star", "#e8efff", 4.5))

lamp = bpy.data.lights.new("sun", "SUN")
lamp.energy, lamp.angle, lamp.color = 5.2, np.radians(.53), (1.0, .95, .88)
key = link(bpy.data.objects.new("sun", lamp))
key.rotation_mode = "QUATERNION"
key.rotation_quaternion = S["sun_q"]
if S["rim"] > 0 and S["show_tug"]:               # cool light on the shuttle only
    back = bpy.data.lights.new("rim", "SUN")
    back.energy, back.angle, back.color = float(S["rim"]), .05, (.62, .80, 1.0)
    back = link(bpy.data.objects.new("rim", back))
    back.rotation_mode = "QUATERNION"
    back.rotation_quaternion = S["rim_q"]
    lit_only = bpy.data.collections.new("shuttle")
    for ob in tug.children:
        if not ob.name.startswith("plume"):
            lit_only.objects.link(ob)
    back.light_linking.receiver_collection = lit_only
world = bpy.data.worlds.new("space")
scene.world = world
world.use_nodes = True
bg = next(x for x in world.node_tree.nodes if x.type == "BACKGROUND")
bg.inputs[0].default_value = (.20, .32, .55, 1)
wt = world.node_tree                            # weak blue fill in the shadows
path = wt.nodes.new("ShaderNodeLightPath")      # that the camera does not see
hide = wt.nodes.new("ShaderNodeMath")
hide.operation = "MULTIPLY_ADD"
hide.inputs[1].default_value = -.97 * float(S["fill"])
hide.inputs[2].default_value = float(S["fill"])
wt.links.new(path.outputs[0], hide.inputs[0])
wt.links.new(hide.outputs[0], bg.inputs[1])

cam_data = bpy.data.cameras.new("cam")
cam_data.lens, cam_data.clip_start, cam_data.clip_end = float(S["lens"]), .05, 60000
cam_data.sensor_fit = "HORIZONTAL" if S["size"][0] > S["size"][1] else "VERTICAL"
cam = link(bpy.data.objects.new("cam", cam_data))
animate(cam, S["cam_p"], S["cam_q"])
if S["fstop"] > 0:
    cam_data.dof.use_dof = True
    cam_data.dof.aperture_fstop = float(S["fstop"])
    cam_data.dof.focus_distance = float(S["focus_distance"])
scene.camera = cam

# --------------------------------------------------------------------- output
bpy.ops.preferences.addon_enable(module="cycles")
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "OPTIX"
prefs.get_devices()
for d in prefs.devices:
    d.use = d.type == "OPTIX"
r = scene.render
r.engine = "CYCLES"
cy = scene.cycles
cy.device = "GPU"
cy.samples = 32 if stills else 8 if S["soft"] else 16
cy.use_adaptive_sampling = False
cy.use_denoising, cy.denoiser = True, "OPTIX"
cy.max_bounces, cy.diffuse_bounces, cy.glossy_bounces = 4, 2, 3
cy.transparent_max_bounces, cy.volume_bounces = 12, 0
cy.caustics_reflective = cy.caustics_refractive = False
cy.sample_clamp_indirect = 4
r.use_persistent_data = True
r.use_motion_blur, r.motion_blur_shutter = True, .5
r.resolution_x, r.resolution_y = (int(x) for x in S["size"])
r.fps = FPS
r.resolution_percentage = 50 if S["soft"] and not stills else 100
scene.view_settings.view_transform = "AgX"
try:
    scene.view_settings.look = "AgX - Medium High Contrast"
except TypeError:
    pass
scene.view_settings.exposure = float(S["exposure"])
scene.frame_start, scene.frame_end = 0, len(S["cam_p"]) - 2
if stills:
    for k in stills:
        scene.frame_set(int(k))
        r.filepath = f"{out}_{int(k):04d}.png"
        bpy.ops.render.render(write_still=True)
else:
    im = r.image_settings
    im.media_type = "VIDEO"
    im.file_format = "FFMPEG"
    r.ffmpeg.format, r.ffmpeg.codec = "MPEG4", "H264"
    r.ffmpeg.constant_rate_factor = "PERC_LOSSLESS"
    r.ffmpeg.ffmpeg_preset = "GOOD"
    r.use_file_extension = False
    r.filepath = out
    bpy.ops.render.render(animation=True)
