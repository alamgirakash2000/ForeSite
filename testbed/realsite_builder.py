"""Builder for the 44 m site (`--course realsite`). The layout (route, hazard spots, props) is in realsite.py.

Walkable surfaces are plain boxes and a wedge in TERRAIN_GROUP: what the feet touch and what RPL's depth rays see.
Everything else is decoration: merged meshes (one geom per material, so the physics stays fast; every extra geom
costs simulation speed) in DECOR_GROUP with contype = conaffinity = 0. Static hazards come from testbed/hazards.py.
Textures come from assets/ (`python -m testbed.fetch_assets`, run from the repository root); without them the
course still builds with plain colours and walks exactly the same.
"""
import json
from pathlib import Path

import mujoco
import numpy as np

from .realsite import (DECK_Z, FLOOR_TO_FLOOR, GOAL_X, HAZARD_SPOTS, MOVING_AT, MOVING_SPOTS, RAMP_RUN, ROUTE, START_X, STAIR_LANDING,
                       STAIR_RISE, STAIR_STEPS, STAIR_TREAD, BUILDING_HALF_WIDTH, section)

ASSETS = Path(__file__).resolve().parent.parent / "assets"
SLAB_HALF_W = BUILDING_HALF_WIDTH
PATH_HALF_W = 0.8                 # ramp and stair width 1.6 m, as on the test surfaces (DECK_WIDTH)
TRENCH = (13.6, 14.4, 0.9)        # utility trench under the stair landing: x0, x1, depth below the slab
VX = {"flat": 0.5, "ramp": 0.9, "stairs": 0.3, "site": 0.4, "slippery": 0.4, "debris": 0.4}


class MeshBatch:
    """Collects triangles in world coordinates (texture coordinates in metres / tile) and adds them to the model as
    ONE mesh geom. Vertices are not shared between flat faces, so MuJoCo's computed normals stay sharp."""

    def __init__(self, tile=1.0):
        self.v, self.f, self.t = [], [], []
        self.tile = tile

    def _add(self, verts, uvs, faces):
        base = len(self.v)
        self.v += [[float(c) for c in p] for p in verts]
        # MuJoCo's mesh texture coordinates (usertexcoord) put v = 0 at the TOP row of the image (checked by rendering
        # a test letter; OBJ files are flipped by MuJoCo's loader, so props are fine). MeshBatch callers give v
        # upwards, so store 1 - v to keep pictures upright.
        self.t += [[float(u) / self.tile, 1.0 - float(w) / self.tile] for u, w in uvs]
        self.f += [[base + i for i in tri] for tri in faces]

    def quad(self, p0, p1, p2, p3, uv=None):
        """Quad p0-p1-p2-p3, counter-clockwise seen from the front."""
        p0, p1, p2, p3 = (np.asarray(p, float) for p in (p0, p1, p2, p3))
        if uv is None:
            w, h = np.linalg.norm(p1 - p0), np.linalg.norm(p3 - p0)
            uv = [(0, 0), (w, 0), (w, h), (0, h)]
        self._add([p0, p1, p2, p3], uv, [(0, 1, 2), (0, 2, 3)])

    def box(self, center, half, yaw=0.0):
        c = np.asarray(center, float)
        hx, hy, hz = half
        cy, sy = np.cos(np.deg2rad(yaw)), np.sin(np.deg2rad(yaw))
        R = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1.0]])

        def P(x, y, z):
            return c + R @ np.array([x, y, z])
        X, Y, Z = 2 * hx, 2 * hy, 2 * hz
        self.quad(P(-hx, -hy, hz), P(hx, -hy, hz), P(hx, hy, hz), P(-hx, hy, hz), [(0, 0), (X, 0), (X, Y), (0, Y)])
        self.quad(P(-hx, hy, -hz), P(hx, hy, -hz), P(hx, -hy, -hz), P(-hx, -hy, -hz), [(0, 0), (X, 0), (X, Y), (0, Y)])
        self.quad(P(-hx, -hy, -hz), P(hx, -hy, -hz), P(hx, -hy, hz), P(-hx, -hy, hz), [(0, 0), (X, 0), (X, Z), (0, Z)])
        self.quad(P(hx, hy, -hz), P(-hx, hy, -hz), P(-hx, hy, hz), P(hx, hy, hz), [(0, 0), (X, 0), (X, Z), (0, Z)])
        self.quad(P(hx, -hy, -hz), P(hx, hy, -hz), P(hx, hy, hz), P(hx, -hy, hz), [(0, 0), (Y, 0), (Y, Z), (0, Z)])
        self.quad(P(-hx, hy, -hz), P(-hx, -hy, -hz), P(-hx, -hy, hz), P(-hx, hy, hz), [(0, 0), (Y, 0), (Y, Z), (0, Z)])

    def tube(self, a, b, r, n=8, caps=True):
        a, b = np.asarray(a, float), np.asarray(b, float)
        ax = b - a
        L = np.linalg.norm(ax)
        if L < 1e-6:
            return
        ax /= L
        ref = np.array([0, 0, 1.0]) if abs(ax[2]) < 0.9 else np.array([1.0, 0, 0])
        e1 = np.cross(ax, ref)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(ax, e1)
        ang = np.linspace(0, 2 * np.pi, n + 1)
        ring = [np.cos(t) * e1 + np.sin(t) * e2 for t in ang]
        verts = [a + r * d for d in ring] + [b + r * d for d in ring]
        uvs = [(t * r, 0) for t in ang] + [(t * r, L) for t in ang]
        faces = []
        for i in range(n):
            faces += [(i, i + 1, n + 2 + i), (i, n + 2 + i, n + 1 + i)]      # outward normals
        self._add(verts, uvs, faces)
        if caps:
            for c, s in ((a, -1), (b, 1)):
                vs = [c] + [c + r * d for d in ring[:-1]]
                fs = [(0, 1 + (i + 1) % n, 1 + i) if s < 0 else (0, 1 + i, 1 + (i + 1) % n) for i in range(n)]
                self._add(vs, [(0, 0)] + [(r * np.cos(t), r * np.sin(t)) for t in ang[:-1]], fs)

    def cone(self, base, r, h, n=16, r_top=0.0):
        base = np.asarray(base, float)
        ang = np.linspace(0, 2 * np.pi, n + 1)
        bot = [base + [r * np.cos(t), r * np.sin(t), 0] for t in ang]
        top = [base + [r_top * np.cos(t), r_top * np.sin(t), h] for t in ang]
        faces = []
        for i in range(n):
            faces += [(i, i + 1, n + 2 + i), (i, n + 2 + i, n + 1 + i)]
        self._add(bot + top, [(t * r, 0) for t in ang] + [(t * r, h) for t in ang], faces)

    def sphere(self, c, r, n=6):
        c = np.asarray(c, float)

        def P(t, p):
            return c + r * np.array([np.cos(t) * np.cos(p), np.cos(t) * np.sin(p), np.sin(t)])
        for i in range(n):
            t0, t1 = np.pi * i / n - np.pi / 2, np.pi * (i + 1) / n - np.pi / 2
            for j in range(2 * n):
                p0, p1 = np.pi * j / n, np.pi * (j + 1) / n
                self.quad(P(t0, p0), P(t0, p1), P(t1, p1), P(t1, p0), [(0, 0), (1, 0), (1, 1), (0, 1)])

    def add_to(self, b, name, material):
        if not self.f:
            return None
        from .scene import DECOR_GROUP
        m = b.spec.add_mesh(name=name)
        m.uservert = list(np.asarray(self.v, float).reshape(-1))
        m.userface = [int(i) for i in np.asarray(self.f).reshape(-1)]
        m.usertexcoord = list(np.asarray(self.t, float).reshape(-1))
        m.userfacetexcoord = [int(i) for i in np.asarray(self.f).reshape(-1)]
        m.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
        g = b.wb.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name, material=material,
                          group=DECOR_GROUP)
        g.contype = g.conaffinity = 0
        return g


# ------------------------------------------------------------------------------------------------ materials
def _tex_material(b, name, tex, rgba=(1, 1, 1, 1), texrepeat=(1, 1), uniform=False, specular=0.2, shininess=0.2,
                  reflectance=0.0, fallback=None):
    """Material using assets/textures/<tex>_{diff,nor,rough}.png if they exist, else a plain colour."""
    diff = ASSETS / "textures" / f"{tex}_diff.png"
    if diff.exists():
        b.spec.add_texture(name=f"{name}_rgb", type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(diff))
        mat = b.spec.add_material(name=name, rgba=list(rgba), texrepeat=list(texrepeat), specular=specular,
                                  shininess=shininess, reflectance=reflectance)
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = f"{name}_rgb"
        for role, suffix in ((mujoco.mjtTextureRole.mjTEXROLE_NORMAL, "nor"),
                             (mujoco.mjtTextureRole.mjTEXROLE_ROUGHNESS, "rough")):
            f = ASSETS / "textures" / f"{tex}_{suffix}.png"
            if f.exists():
                b.spec.add_texture(name=f"{name}_{suffix}", type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(f))
                mat.textures[role] = f"{name}_{suffix}"
        mat.texuniform = uniform
    else:
        mat = b.spec.add_material(name=name, rgba=list(fallback or rgba), specular=specular, shininess=shininess,
                                  reflectance=reflectance)
    return mat


def site_materials(b):
    T = _tex_material
    # walkable surfaces (primitive boxes, uniform mapping: one tile = 2 / texrepeat metres)
    T(b, "rs_dirt", "dirt", texrepeat=(0.8, 0.8), uniform=True, specular=0.05, fallback=(0.45, 0.36, 0.27, 1))
    T(b, "rs_gravel", "gravel", texrepeat=(1.0, 1.0), uniform=True, specular=0.05, fallback=(0.5, 0.47, 0.42, 1))
    T(b, "rs_apron", "concrete_apron", texrepeat=(0.8, 0.8), uniform=True, specular=0.1, fallback=(0.62, 0.62, 0.6, 1))
    T(b, "rs_slab", "concrete_slab", texrepeat=(0.8, 0.8), uniform=True, specular=0.15, fallback=(0.6, 0.6, 0.58, 1))
    T(b, "rs_wet", "concrete_slab", rgba=(0.55, 0.6, 0.66, 1), texrepeat=(0.8, 0.8), uniform=True, specular=0.9,
      shininess=0.9, reflectance=0.3, fallback=(0.3, 0.4, 0.5, 1))
    T(b, "rs_plywood", "plywood", texrepeat=(1.6, 1.6), uniform=True, specular=0.2, fallback=(0.78, 0.62, 0.40, 1))
    T(b, "rs_asphalt", "asphalt", texrepeat=(0.8, 0.8), uniform=True, specular=0.1, fallback=(0.25, 0.25, 0.25, 1))
    T(b, "rs_step", "concrete_apron", texrepeat=(2.0, 2.0), uniform=True, specular=0.1, fallback=(0.65, 0.65, 0.63, 1))
    # decoration meshes (texture coordinates in metres / tile from MeshBatch)
    T(b, "rs_container", "container", rgba=(0.45, 0.62, 0.8, 1), specular=0.4, fallback=(0.2, 0.4, 0.6, 1))
    T(b, "rs_lumber", "lumber", specular=0.1, fallback=(0.7, 0.5, 0.3, 1))
    T(b, "rs_osb", "osb", specular=0.1, fallback=(0.75, 0.6, 0.4, 1))
    T(b, "rs_galv", "galvanized", specular=0.6, shininess=0.5, fallback=(0.7, 0.72, 0.74, 1))
    T(b, "rs_rust", "rust", specular=0.2, fallback=(0.45, 0.25, 0.15, 1))
    T(b, "rs_rusty", "rusty_steel", specular=0.3, fallback=(0.4, 0.3, 0.25, 1))
    T(b, "rs_concrete", "concrete_apron", specular=0.1, fallback=(0.65, 0.65, 0.63, 1))
    T(b, "rs_column", "concrete_slab", rgba=(0.95, 0.95, 0.95, 1), specular=0.1, fallback=(0.62, 0.62, 0.6, 1))
    T(b, "rs_formwork", "plywood", rgba=(0.95, 0.85, 0.7, 1), specular=0.2, fallback=(0.8, 0.65, 0.45, 1))
    for name, rgba, spec_, shin in (("rs_tube", (0.62, 0.64, 0.66, 1), 0.7, 0.6), ("rs_yellow", (0.95, 0.72, 0.05, 1), 0.4, 0.4),
                                    ("rs_orange", (0.98, 0.42, 0.05, 1), 0.3, 0.3), ("rs_white", (0.92, 0.92, 0.9, 1), 0.2, 0.2),
                                    ("rs_red", (0.75, 0.08, 0.06, 1), 0.5, 0.5), ("rs_dark", (0.13, 0.13, 0.13, 1), 0.3, 0.3),
                                    ("rs_block", (0.62, 0.62, 0.6, 1), 0.05, 0.1), ("rs_brick", (0.5, 0.3, 0.24, 1), 0.05, 0.1)):
        b.spec.add_material(name=name, rgba=list(rgba), specular=spec_, shininess=shin)
    b.spec.add_material(name="rs_lamp", rgba=[1.0, 0.93, 0.7, 1], emission=1.0)
    _sign_material(b)


def _sign_material(b):
    """Site safety sign, drawn here with PIL (our own image, no license issue) and saved under assets/generated/."""
    f = ASSETS / "generated" / "site_sign.png"
    if not f.exists():
        try:
            from PIL import Image, ImageDraw
            from .render import _font
            im = Image.new("RGB", (600, 800), (255, 255, 255))
            d = ImageDraw.Draw(im)
            d.rectangle([0, 0, 599, 140], fill=(0, 102, 51))
            d.text((300, 70), "CONSTRUCTION SITE", font=_font(50), fill=(255, 255, 255), anchor="mm")
            rows = [("HARD HATS", (0, 70, 160)), ("SAFETY BOOTS", (0, 70, 160)), ("HI-VIS VESTS", (0, 70, 160)),
                    ("MUST BE WORN", (20, 20, 20)), ("NO UNAUTHORISED", (200, 0, 0)), ("ENTRY", (200, 0, 0))]
            for i, (t, c) in enumerate(rows):
                d.text((300, 210 + i * 95), t, font=_font(54), fill=c, anchor="mm")
            d.rectangle([0, 0, 599, 799], outline=(20, 20, 20), width=6)
            f.parent.mkdir(parents=True, exist_ok=True)
            im.save(f)
        except Exception:      # noqa: BLE001  (no font available: plain board)
            pass
    if f.exists():
        b.spec.add_texture(name="rs_sign_rgb", type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(f))
        m = b.spec.add_material(name="rs_sign", rgba=[1, 1, 1, 1], specular=0.3)
        m.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "rs_sign_rgb"
    else:
        b.spec.add_material(name="rs_sign", rgba=[0.9, 0.9, 0.9, 1])


def _sky(b):
    sky = ASSETS / "sky"
    order = ("right", "left", "up", "down", "front", "back")
    faces = [sky / f"construction_yard_{k}.png" for k in order]
    if not all(f.exists() for f in faces):
        return
    b.spec.delete(b.spec.texture("sky"))
    t = b.spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX)
    t.cubefiles = [str(f) for f in faces]


# ------------------------------------------------------------------------------------------------ terrain
def _slab(b, x0, x1, z_top, half_w, material, y=0.0, bottom=-0.3, friction=None, priority=0):
    from .scene import TERRAIN_GROUP
    h = (z_top - bottom) / 2
    g = b.wb.add_geom(name=b._name("terrain"), type=mujoco.mjtGeom.mjGEOM_BOX, pos=[(x0 + x1) / 2, y, z_top - h],
                      size=[(x1 - x0) / 2 + 0.005, half_w, h], material=material, group=TERRAIN_GROUP)
    g.condim = 3
    g.priority = priority
    if friction is not None:
        g.friction = [friction, 0.005, 0.0001]
    return g


def _terrain(b):
    """Everything the feet can touch and RPL's depth rays can see."""
    from .scene import TERRAIN_GROUP
    p = b.p
    _slab(b, -1.5, section("apron").x0, 0.0, 2.5, "rs_dirt")                     # entrance road
    _slab(b, section("apron").x0, 8.0, 0.0, 3.0, "rs_apron")                     # concrete apron
    b.wedge(8.0, 8.0 + RAMP_RUN, 0.0, DECK_Z, "rs_plywood", width=2 * PATH_HALF_W)
    # ground floor slab (12 m wide), split around the trench and the wet slab
    t0, t1, tdepth = TRENCH
    wet, deb = section("wet"), section("debris")
    _slab(b, 8.0 + RAMP_RUN, t0, DECK_Z, SLAB_HALF_W, "rs_slab")
    _slab(b, t1, wet.x0, DECK_Z, SLAB_HALF_W, "rs_slab")
    _slab(b, wet.x0, wet.x1, DECK_Z, SLAB_HALF_W, "rs_wet", friction=p.slip_friction, priority=1)
    _slab(b, wet.x1, 46.0, DECK_Z, SLAB_HALF_W, "rs_slab")
    _slab(b, t0 - 0.005, t1 + 0.005, DECK_Z - tdepth, SLAB_HALF_W, "rs_gravel", bottom=DECK_Z - tdepth - 0.3)  # trench
    # stairs over the trench: 4 steps up, a 0.2 m thick landing spanning the trench, 4 treads down (the last is floor)
    st = section("stairs")
    r, t, n = STAIR_RISE, STAIR_TREAD, STAIR_STEPS
    x = st.x0
    for i in range(1, n + 1):
        _slab(b, x, x + t, DECK_Z + i * r, PATH_HALF_W, "rs_step", bottom=DECK_Z - 0.01)
        x += t
    _slab(b, x, x + STAIR_LANDING, DECK_Z + n * r, PATH_HALF_W, "rs_step", bottom=DECK_Z + n * r - 0.2)
    x += STAIR_LANDING
    for i in range(n - 1, 0, -1):
        _slab(b, x, x + t, DECK_Z + i * r, PATH_HALF_W, "rs_step", bottom=DECK_Z - 0.01)
        x += t
    # debris: the same item mix as the debris test surface (bricks, lumber offcuts, short pipes, 2 to 5 cm high)
    items = []
    xs = np.sort(b.rng.uniform(deb.x0 + 0.3, deb.x1 - 0.3, p.obstacle_count))
    for xi in xs:
        y = b.rng.uniform(-0.45, 0.45)
        h = b.rng.uniform(*p.obstacle_h)
        kind = b.rng.choice(["lumber", "brick", "pipe"])
        yaw = b.rng.uniform(-np.pi, np.pi)
        q = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        if kind == "pipe":
            rr = h / 2
            ln = b.rng.uniform(0.2, 0.5)
            g = b.wb.add_geom(name=b._name("pipe"), type=mujoco.mjtGeom.mjGEOM_CAPSULE, pos=[xi, y, DECK_Z + rr],
                              size=[rr, ln / 2, 0], material="rs_rusty", group=TERRAIN_GROUP)
            rot = np.zeros(4)
            mujoco.mju_mulQuat(rot, np.array(q, float), np.array([np.cos(np.pi / 4), np.sin(np.pi / 4), 0, 0]))
            g.quat = list(rot)
            g.contype, g.conaffinity, g.condim = 1, 3, 3
        else:
            half = ([b.rng.uniform(0.15, 0.3), 0.045, h / 2] if kind == "lumber" else [0.1, 0.05, h / 2])
            b.box([xi, y, DECK_Z + h / 2], half, "rs_lumber" if kind == "lumber" else "rs_brick", quat=q, prefix=kind)
        items.append(dict(kind=str(kind), x=float(xi), y=float(y), h=float(h)))
    return items


# ------------------------------------------------------------------------------------------------ decoration
def _scaffold(tubes, boards, x0, x1, y_in, y_out, z0, lifts=4, lift_h=2.0, bay=2.0):
    """Frame scaffold along a facade: standards, ledgers, transoms, face braces, boards and guardrails."""
    xs = np.arange(x0, x1 + 1e-6, bay)
    r = 0.024
    for x in xs:
        for y in (y_in, y_out):
            tubes.tube([x, y, z0], [x, y, z0 + lifts * lift_h + 1.0], r)
    for k in range(1, lifts + 1):
        z = z0 + k * lift_h
        for y in (y_in, y_out):
            tubes.tube([x0, y, z], [x1, y, z], r, caps=False)
        tubes.tube([x0, y_out, z + 0.5], [x1, y_out, z + 0.5], r, caps=False)       # midrail
        tubes.tube([x0, y_out, z + 1.0], [x1, y_out, z + 1.0], r, caps=False)       # top rail
        for x in xs:
            tubes.tube([x, y_in, z], [x, y_out, z], r, caps=False)
        for xa, xb in zip(xs[:-1], xs[1:]):
            boards.box([(xa + xb) / 2, (y_in + y_out) / 2, z + 0.03], [(xb - xa) / 2, abs(y_out - y_in) / 2 - 0.02, 0.025])
    for i, (xa, xb) in enumerate(zip(xs[:-1], xs[1:])):
        if i % 2 == 0:
            for k in range(lifts):
                za = z0 + k * lift_h
                tubes.tube([xa, y_out, za], [xb, y_out, za + lift_h], r * 0.9, caps=False)   # face brace


def _tower_crane(yel, cable, x, y, z0=0.0, height=34.0, jib_dir=(0.0, -1.0), jib_len=36.0):
    w, r = 1.6, 0.06
    c = [(x - w / 2, y - w / 2), (x + w / 2, y - w / 2), (x + w / 2, y + w / 2), (x - w / 2, y + w / 2)]
    for cx, cy in c:
        yel.tube([cx, cy, z0], [cx, cy, z0 + height], r)
    for k in range(int(height / 2)):
        za, zb = z0 + 2 * k, z0 + 2 * k + 2
        for i in range(4):
            (ax, ay), (bx, by) = c[i], c[(i + 1) % 4]
            yel.tube([ax, ay, za], [bx, by, za], r * 0.6, caps=False)
            yel.tube([ax, ay, za], [bx, by, zb], r * 0.5, caps=False)
    d = np.array([jib_dir[0], jib_dir[1], 0.0])
    d /= np.linalg.norm(d)
    top = np.array([x, y, z0 + height])
    yel.box(top + [0, 0, 0.8], [1.2, 1.2, 0.8])                                   # slewing unit
    yel.box(top + 1.6 * np.cross([0, 0, 1], d) + [0, 0, 1.0], [0.9, 0.9, 1.0])    # cab
    side = np.cross([0, 0, 1], d) * 0.6
    root = top + [0, 0, 1.6]
    jib_end = root + jib_len * d
    for s_ in (side, -side):
        yel.tube(root + s_, jib_end + s_, r)
    yel.tube(root + [0, 0, 1.4], jib_end + [0, 0, 1.0], r)
    for k in range(int(jib_len / 2)):
        pa = root + 2 * k * d
        yel.tube(pa + side, pa - side, r * 0.5, caps=False)
        yel.tube(pa + side, pa + 2 * d + [0, 0, 1.4 - 0.4 * k / jib_len], r * 0.4, caps=False)
        yel.tube(pa - side, pa + 2 * d + [0, 0, 1.4 - 0.4 * k / jib_len], r * 0.4, caps=False)
    cj = root - 12 * d
    for s_ in (side, -side):
        yel.tube(root + s_, cj + s_, r)
    yel.box(cj + d * 1.5 + [0, 0, -0.6], [1.0, 1.6, 1.0])                         # counterweights
    yel.tube(root, root + [0, 0, 5.4], r * 1.5)                                   # A-frame
    cable.tube(root + [0, 0, 5.4], jib_end + [0, 0, 1.0], 0.02, caps=False)        # pendant lines
    cable.tube(root + [0, 0, 5.4], cj, 0.02, caps=False)
    hook_at = root + 0.8 * jib_len * d
    cable.tube(hook_at, [hook_at[0], hook_at[1], z0 + 6.0], 0.015, caps=False)
    yel.box([hook_at[0], hook_at[1], z0 + 5.7], [0.25, 0.15, 0.3])                 # hook block


def _decor(b):
    """All decoration as merged meshes (one geom per material)."""
    from .scene import DECOR_GROUP
    tiles = dict(tube=1.0, galv=1.2, lumber=1.0, osb=1.2, container=2.4, yellow=1.0, orange=1.0, white=1.0, red=1.0,
                 dark=1.0, block=0.4, rust=0.5, column=2.5, formwork=1.2, concrete=2.5, lamp=1.0, sign=1.0)
    B = {k: MeshBatch(t) for k, t in tiles.items()}
    Z = DECK_Z
    # --- outside the building: container, sign board, cones, rebar, lumber, OSB, light tower
    B["container"].box([1.0, -5.0, 1.295], [3.05, 1.22, 1.295])
    B["white"].box([1.0, -3.77, 1.4], [0.5, 0.01, 0.4])                    # window frame
    B["dark"].box([1.0, -3.76, 1.4], [0.45, 0.012, 0.35])                  # window glass
    B["dark"].box([3.4, -3.77, 1.05], [0.45, 0.012, 1.0])                  # door
    for yy in (2.0, 3.2):
        B["tube"].tube([0.8, yy, 0], [0.8, yy, 2.4], 0.04)
    # the sign faces the gate (-x side) and is readable from the entrance road
    B["sign"].quad([0.76, 3.2, 1.0], [0.76, 2.0, 1.0], [0.76, 2.0, 2.6], [0.76, 3.2, 2.6], [(0, 0), (1, 0), (1, 1), (0, 1)])
    B["sign"].quad([0.84, 2.0, 1.0], [0.84, 3.2, 1.0], [0.84, 3.2, 2.6], [0.84, 2.0, 2.6], [(0, 0), (1, 0), (1, 1), (0, 1)])
    B["dark"].box([0.8, 2.6, 1.8], [0.03, 0.62, 0.82])
    for xc in (5.0, 6.5, 7.6):
        for yc in (1.6, -1.6):
            B["orange"].cone([xc, yc, 0], 0.17, 0.72, r_top=0.03)
            B["white"].cone([xc, yc, 0.40], 0.105, 0.12, r_top=0.085)
            B["dark"].box([xc, yc, 0.015], [0.2, 0.2, 0.015])
    for xd in (3.2, 5.5, 7.8):
        B["lumber"].box([xd, -3.5, 0.05], [0.05, 0.5, 0.05])
    rng = np.random.default_rng(7)
    for i in range(36):
        yy, zz = -3.8 + 0.035 * (i % 18) + rng.uniform(-0.005, 0.005), 0.13 + 0.035 * (i // 18)
        B["rust"].tube([2.5, yy, zz], [8.5, yy, zz], 0.0125, n=6)
    for layer in range(5):
        z = 0.1 + layer * 0.27
        for k in range(5):
            B["lumber"].box([5.5, 3.1 + k * 0.24, z + 0.12], [2.4, 0.11, 0.12])
        B["lumber"].box([3.4, 3.6, z - 0.01], [0.04, 0.65, 0.02])
        B["lumber"].box([7.6, 3.6, z - 0.01], [0.04, 0.65, 0.02])
    for k in range(12):
        B["osb"].box([2.3, 4.6, 0.1 + 0.02 * k], [1.22, 0.61, 0.0095])
    # mobile light tower: trailer chassis, two wheels, tow bar, outrigger legs, yellow engine box, mast, lamp head
    lx, ly = 8.6, 3.0
    B["dark"].box([lx, ly, 0.42], [0.85, 0.42, 0.06])
    for sy in (-1, 1):
        B["dark"].tube([lx, ly + sy * 0.47, 0.3], [lx, ly + sy * 0.62, 0.3], 0.29, n=16)
        B["tube"].tube([lx, ly + sy * 0.465, 0.3], [lx, ly + sy * 0.625, 0.3], 0.16, n=12)
    B["dark"].tube([lx - 0.85, ly, 0.42], [lx - 1.6, ly, 0.36], 0.035)
    for dx, dy in ((-0.8, -0.8), (-0.8, 0.8), (0.8, -0.8), (0.8, 0.8)):
        B["dark"].tube([lx + dx * 0.9, ly + dy * 0.5, 0.42], [lx + dx * 1.1, ly + dy * 1.0, 0.03], 0.03)
        B["dark"].box([lx + dx * 1.1, ly + dy * 1.0, 0.015], [0.08, 0.08, 0.015])
    B["yellow"].box([lx + 0.1, ly, 0.86], [0.7, 0.4, 0.38])
    B["dark"].box([lx + 0.81, ly, 0.86], [0.01, 0.3, 0.25])
    B["tube"].tube([lx - 0.3, ly, 1.24], [lx - 0.3, ly, 6.0], 0.06)
    B["dark"].box([lx - 0.3, ly, 6.1], [0.1, 0.6, 0.06])
    for dy in (-0.45, -0.15, 0.15, 0.45):
        B["dark"].box([lx - 0.3, ly + dy, 6.25], [0.12, 0.13, 0.13])
        B["lamp"].box([lx - 0.43, ly + dy, 6.25], [0.01, 0.11, 0.11])
    # --- the building: columns, the first floor slab over the corridor, shoring and formwork at the open bay
    up, st = section("corridor"), section("stairs")
    slab_x0, slab_x1 = st.x0, up.x1
    for xc in np.arange(12.0, 46.0, 6.0):
        for yc in (-4.5, 4.5):
            top = Z + FLOOR_TO_FLOOR - 0.25 if xc < slab_x1 else Z + 3.2
            B["column"].box([xc, yc, (Z + top) / 2], [0.25, 0.25, (top - Z) / 2])
            if xc >= slab_x1:      # unfinished column: starter bars stick out of the top
                for dx in (-0.18, 0.0, 0.18):
                    for dy in (-0.18, 0.18):
                        B["rust"].tube([xc + dx, yc + dy, top], [xc + dx, yc + dy, top + 0.9], 0.012, n=6)
    B["concrete"].box([(slab_x0 + slab_x1) / 2, 0, Z + FLOOR_TO_FLOOR - 0.125],
                      [(slab_x1 - slab_x0) / 2, SLAB_HALF_W + 0.3, 0.125])
    for xs_ in (33.5, 35.5):
        for ys_ in (2.2, 4.2):
            for dx, dy in ((0, 0), (1.2, 0), (0, 1.2), (1.2, 1.2)):
                B["tube"].tube([xs_ + dx, ys_ + dy, Z], [xs_ + dx, ys_ + dy, Z + FLOOR_TO_FLOOR - 0.45], 0.024)
            for zz in (Z + 1.2, Z + 2.4, Z + 3.4):
                for (ax, ay), (bx, by) in (((0, 0), (1.2, 0)), ((0, 1.2), (1.2, 1.2)), ((0, 0), (0, 1.2)), ((1.2, 0), (1.2, 1.2))):
                    B["tube"].tube([xs_ + ax, ys_ + ay, zz], [xs_ + bx, ys_ + by, zz], 0.022, caps=False)
    B["lumber"].box([35.1, 3.8, Z + FLOOR_TO_FLOOR - 0.38], [1.9, 1.9, 0.08])
    B["formwork"].box([35.1, 3.8, Z + FLOOR_TO_FLOOR - 0.29], [2.0, 2.0, 0.01])
    B["formwork"].box([36.0, -4.5, Z + 1.6], [0.4, 0.4, 1.6])                       # column formwork
    for dx, dy in ((1.6, 0), (-1.6, 0), (0, 1.6)):
        B["lumber"].tube([36.0 + dx, -4.5 + dy, Z], [36.0 + dx * 0.25, -4.5 + dy * 0.25, Z + 2.6], 0.04)
    # --- scaffolding along both long facades (outside the building)
    for y_in, y_out in ((SLAB_HALF_W + 0.3, SLAB_HALF_W + 1.5), (-SLAB_HALF_W - 0.3, -SLAB_HALF_W - 1.5)):
        _scaffold(B["tube"], B["galv"], 10.6, 46.0, y_in, y_out, 0.0)
    # --- MEP rough-in hung from the slab above the corridor (2.6 to 3.4 m above the floor)
    soffit = Z + FLOOR_TO_FLOOR - 0.25
    duct_z, tray_z, pipe_z = Z + 3.05, Z + 2.85, Z + 3.4
    mid, half = (slab_x0 + slab_x1) / 2, (slab_x1 - slab_x0) / 2
    B["galv"].box([mid, 1.3, duct_z], [half, 0.35, 0.22])                                          # duct
    for xx in np.arange(slab_x0 + 0.5, slab_x1, 1.5):
        for yy in (0.9, 1.7):
            B["dark"].tube([xx, yy, duct_z - 0.24], [xx, yy, soffit], 0.006, n=4, caps=False)      # hanger rods
        B["dark"].box([xx, 1.3, duct_z - 0.24], [0.02, 0.45, 0.02])                                # trapeze
        for yy in (-1.25, -0.75):
            B["dark"].tube([xx, yy, tray_z], [xx, yy, soffit], 0.006, n=4, caps=False)
    for yy in (-1.25, -0.75):                                                                      # tray rails
        B["galv"].box([mid, yy, tray_z + 0.04], [half, 0.01, 0.04])
    for xx in np.arange(slab_x0 + 0.2, slab_x1, 0.3):
        B["galv"].box([xx, -1.0, tray_z], [0.015, 0.25, 0.008])                                     # tray rungs
    for k in range(6):                                                                             # cables
        B["dark"].tube([slab_x0, -1.15 + 0.07 * k, tray_z + 0.025], [slab_x1, -1.15 + 0.07 * k, tray_z + 0.025],
                       0.012, n=5)
    B["red"].tube([slab_x0, 0.0, pipe_z], [slab_x1, 0.0, pipe_z], 0.055)                           # sprinkler main
    for xx in np.arange(slab_x0 + 1.0, slab_x1, 3.0):
        B["red"].tube([xx, 0.0, pipe_z], [xx, 0.0, pipe_z - 0.35], 0.015)
        B["dark"].tube([xx, 0.0, pipe_z + 0.06], [xx, 0.0, soffit], 0.006, n=4, caps=False)
    for xx in np.arange(slab_x0 + 0.5, slab_x1, 2.0):                                             # string lights
        B["lamp"].sphere([xx, 0.5, Z + 2.55], 0.05, n=4)
    B["dark"].tube([slab_x0, 0.5, Z + 2.62], [slab_x1, 0.5, Z + 2.62], 0.004, n=4, caps=False)
    # --- stair handrails and the trench edge protection
    for yy in (PATH_HALF_W + 0.05, -PATH_HALF_W - 0.05):
        pts = [(st.x0, Z), (st.x0 + 1.0, Z + 0.8), (st.x0 + 2.0, Z + 0.8), (st.x1, Z)]
        for (xa, za), (xb, zb) in zip(pts[:-1], pts[1:]):
            B["yellow"].tube([xa, yy, za + 0.95], [xb, yy, zb + 0.95], 0.025)
            B["yellow"].tube([xa, yy, za + 0.5], [xb, yy, zb + 0.5], 0.02)
        for xa, za in pts:
            B["yellow"].tube([xa, yy, za], [xa, yy, za + 0.95], 0.025)
    for xx in (TRENCH[0] - 0.15, TRENCH[1] + 0.15):
        for sd in (1, -1):
            B["yellow"].tube([xx, sd * 1.0, Z], [xx, sd * 1.0, Z + 1.0], 0.025)
            B["yellow"].tube([xx, sd * 1.0, Z + 1.0], [xx, sd * SLAB_HALF_W, Z + 1.0], 0.025)
            B["red"].tube([xx, sd * 1.0, Z + 0.5], [xx, sd * SLAB_HALF_W, Z + 0.5], 0.02)
    # --- inside: drywall stack, staging area (pallets of blocks, lumber), drop-off pallet, end barrier
    for k in range(8):
        B["white"].box([20.0, -3.2, Z + 0.12 + 0.016 * k], [1.2, 0.6, 0.0075])
    B["lumber"].box([20.0, -3.2, Z + 0.06], [1.15, 0.55, 0.06])
    for xc in (43.0, 44.5):
        B["lumber"].box([xc, 3.0, Z + 0.07], [0.6, 0.5, 0.07])
        for i in range(3):
            for j in range(2):
                for k in range(4):
                    B["block"].box([xc - 0.4 + 0.4 * i, 2.75 + 0.5 * j, Z + 0.24 + 0.2 * k], [0.195, 0.095, 0.095])
    for layer in range(3):
        for k in range(6):
            B["lumber"].box([44.0, -3.4 + k * 0.17, Z + 0.06 + 0.12 * layer], [1.8, 0.075, 0.045])
    B["lumber"].box([45.2, 0.0, Z + 0.07], [0.5, 0.6, 0.07])                                       # drop-off pallet
    # --- tower crane beside the open bay
    _tower_crane(B["yellow"], B["dark"], 40.0, 10.0, z0=0.0, height=34.0, jib_dir=(0.05, -1.0), jib_len=36.0)
    B["concrete"].box([40.0, 10.0, 0.3], [2.2, 2.2, 0.3])
    for k, batch in B.items():
        batch.add_to(b, f"decor_{k}", f"rs_{k}")
    g = b.wb.add_geom(name="decor_road", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[-8.0, 0, -0.1], size=[6.5, 3.0, 0.1],
                      material="rs_asphalt", group=DECOR_GROUP)          # road beyond the gate
    g.contype = g.conaffinity = 0


# ------------------------------------------------------------------------------------------------ props (glTF)
PROP_PLACEMENT = [  # model, x, y, floor z, yaw (deg)
    ("chainlink_fence", -1.5, 6.6, 0.0, 90), ("chainlink_fence", -1.5, -6.6, 0.0, 90),
    ("road_barrier", 2.8, 2.6, 0.0, 0), ("road_barrier", 4.5, 2.6, 0.0, 0),
    ("road_barrier", 2.8, -2.6, 0.0, 0), ("road_barrier", 4.5, -2.6, 0.0, 0),
    ("generator", 7.0, -5.2, 0.0, 30), ("propane_tank", 6.2, -5.4, 0.0, 0),
    ("wet_floor_sign", 32.7, 1.3, DECK_Z, -60), ("wet_floor_sign", 32.7, -1.3, DECK_Z, 60),
    ("barrel", 30.5, 3.0, DECK_Z, 0), ("barrel", 31.1, 3.3, DECK_Z, 40),
    ("ladder", 18.0, 4.2, DECK_Z, 0), ("toolbox", 22.5, -2.4, DECK_Z, 20), ("sledgehammer", 22.9, -2.2, DECK_Z, 70),
    ("cement_bag", 41.8, 3.4, DECK_Z, 0), ("cement_bag", 41.8, 3.4, DECK_Z + 0.18, 10), ("cement_bag", 42.4, 3.5, DECK_Z, 5),
    ("wooden_crate", 43.6, -1.9, DECK_Z, 15), ("wooden_crate", 26.0, 3.3, DECK_Z, -10),
    ("road_barrier", 46.3, 0.8, DECK_Z, 90), ("road_barrier", 46.3, -0.8, DECK_Z, 90),
]


def _props(b):
    from .scene import DECOR_GROUP
    loaded = {}
    for i, (name, x, y, z, yaw) in enumerate(PROP_PLACEMENT):
        d = ASSETS / "models" / name
        if not (d / "manifest.json").exists():
            continue
        man = loaded.get(name)
        if man is None:
            man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
            for k, part in enumerate(man["parts"]):
                mesh = b.spec.add_mesh(name=f"m_{name}_{k}", file=str(d / part["obj"]))
                mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
                mat = b.spec.add_material(name=f"m_{name}_{k}", rgba=list(part["rgba"]), specular=0.3, shininess=0.3)
                if "texture" in part:
                    b.spec.add_texture(name=f"t_{name}_{k}", type=mujoco.mjtTexture.mjTEXTURE_2D,
                                       file=str(d / part["texture"]))
                    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = f"t_{name}_{k}"
                    mat.rgba = [1, 1, 1, part["rgba"][3]]
            loaded[name] = man
        zmin = man["bbox_min"][2]
        body = b.wb.add_body(name=f"prop_{name}_{i}", pos=[x, y, z - zmin],
                             quat=[np.cos(np.deg2rad(yaw) / 2), 0, 0, np.sin(np.deg2rad(yaw) / 2)])
        for k in range(len(man["parts"])):
            g = body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"m_{name}_{k}", material=f"m_{name}_{k}",
                              group=DECOR_GROUP)
            g.contype = g.conaffinity = 0


# ------------------------------------------------------------------------------------------------ lights
SUN_AZ, SUN_EL = -35.0, 40.0      # sun direction in the HDRI (deg): 35 deg right of +x seen from above, 40 deg up


def sun_direction():
    a, e = np.deg2rad(SUN_AZ), np.deg2rad(SUN_EL)
    return np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])


def _lights(b):
    s = b.spec
    for name in ("main_light", "side_light", "back_light"):
        lt = s.light(name)
        if lt is not None:
            s.delete(lt)
    sun = sun_direction()
    light = s.worldbody.add_light(name="sun", pos=list(np.array([22.0, 0, 0]) + 30 * sun), dir=list(-sun),
                                  diffuse=[0.75, 0.72, 0.66], specular=[0.3, 0.3, 0.3])
    light.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    light.castshadow = True
    fill = s.worldbody.add_light(name="sky_fill", pos=[22.0, 0, 30], dir=[0, 0, -1], diffuse=[0.25, 0.27, 0.3],
                                 specular=[0, 0, 0])
    fill.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    fill.castshadow = False
    for k, xx in enumerate((18.0, 24.0, 30.0)):          # work lights under the slab
        lt = s.worldbody.add_light(name=f"work_{k}", pos=[xx, 0.5, DECK_Z + 2.5], dir=[0, 0, -1],
                                   diffuse=[0.6, 0.57, 0.48], specular=[0.05, 0.05, 0.05], cutoff=85, exponent=1)
        lt.type = mujoco.mjtLightType.mjLIGHT_SPOT
        lt.castshadow = False
        lt.attenuation = [1, 0.05, 0.02]
    s.visual.headlight.diffuse = [0.25] * 3
    s.visual.headlight.ambient = [0.22] * 3


def _visual(b, extent):
    """MuJoCo scales the clip planes and the directional shadow box by the model extent, which the 34 m crane makes
    large. Keep the clip planes at about 1 cm and 250 m, and the sun's shadow box around the route."""
    b.spec.stat.extent = extent          # fixed, instead of the automatic value (about 117 m with the crane)
    b.spec.stat.center = [22.0, 0.0, 1.0]
    v = b.spec.visual
    v.map.znear = 0.012 / extent
    v.map.zfar = 250.0 / extent
    v.map.shadowclip = 30.0 / extent
    v.quality.shadowsize = 8192
    v.rgba.haze = [0.45, 0.41, 0.37, 1.0]     # close to the photo's horizon (buildings, ground), avoids a white band


# ------------------------------------------------------------------------------------------------ entry point
def build_realsite(b):
    """Build the realsite course into SceneBuilder `b`; returns the Course."""
    from .scene import Course, Segment
    site_materials(b)
    _sky(b)
    ground = b.spec.geom("ground")
    ground.pos = [0, 0, -0.002]
    ground.material = "rs_gravel"
    items = _terrain(b)
    for spot in HAZARD_SPOTS:
        before = len(b.hazards)
        b.hazard(spot.kind, spot.x, ground_z=DECK_Z if spot.x > 8.0 + RAMP_RUN - 1e-6 else 0.0)
        if len(b.hazards) > before:
            b.hazards[-1].label = spot.label
    spot = getattr(b.p, "moving_at", "")
    if not spot:
        for kind, x, opts in MOVING_SPOTS:
            b.moving_hazard(kind, x, ground_z=DECK_Z, **opts)
    else:
        x0 = MOVING_AT[spot]
        gz = 0.0 if x0 < 8.0 else (DECK_Z + STAIR_STEPS * STAIR_RISE if spot == "stairs" else DECK_Z)
        for kind in ("falling", "crane", "arm", "worker"):
            if kind == "arm":
                b.moving_hazard(kind, x0 + 1.5, ground_z=gz, park=-1)
            elif kind == "falling":
                b.moving_hazard(kind, x0 - 0.15, ground_z=gz, release_z=gz + 4.0)
            else:
                b.moving_hazard(kind, x0, ground_z=gz)
    if b.p.decor:
        _decor(b)
        _props(b)
    _lights(b)
    _visual(b, extent=60.0)
    segments = []
    for s in ROUTE:
        info = dict(what=s.what)
        if s.name == "debris":
            info["items"] = items
        segments.append(Segment(s.name, s.x0, s.x1, vx=VX[s.kind], info=info, kind=s.kind))
    return Course(segments=segments, x_start=b.p.start_x or START_X, x_goal=GOAL_X, hazards=b.hazards)
