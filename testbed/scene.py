"""Builds the MuJoCo scene: the G1 robot, the box it carries, the course and its hazards.

Layout: the walkway is a deck whose top is at z = 0; the ground plane is the pit
floor PIT_DEPTH below it, so trench gaps and the narrow beam have a real drop.
The robot walks along +x; every surface is a segment [x0, x1] of the course.
"""
from dataclasses import dataclass, field

import mujoco
import numpy as np

from . import rpl_policy

ROBOT = dict(xml=rpl_policy.RPL_XML, sim_dt=rpl_policy.SIM_DT, dof_names=rpl_policy.DOF_NAMES, stand=rpl_policy.STAND)
DISPLAY_GROUP = 4      # box and hazards: shown in the viewer and videos, hidden from RPL's depth cameras
DECOR_GROUP = 3        # decoration of the 44 m site (never collides): shown in the viewer and videos, hidden from RPL's depth

PIT_DEPTH = 0.5
DECK_WIDTH = 1.6
TERRAIN_GROUP = 2          # geom group used for terrain (and for height ray casts)
LEAD_IN = 2.5              # flat deck before the first surface
LEAD_OUT = 2.5
CONNECTOR = 1.0            # flat deck between surfaces on the combined course

# Carry poses: arm joint targets (shoulder pitch/roll/yaw, elbow; left then right) and where the
# box centre sits relative to the mid-point between the hands (torso frame).
#   forward: upper arms hanging, forearms horizontal -> box ~31 cm in front of the waist joint
#   hug:     upper arms slightly back, forearms raised -> box against the chest (~21 cm)
CARRY_POSES = {
    "forward": (np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), np.array([0.065, 0.0, 0.0])),
    "hug": (np.array([0.2, 0.0, 0.0, -0.25, 0.2, 0.0, 0.0, -0.25]), np.array([0.0, 0.0, 0.0])),
}


def arm_pose(carry):
    """Arm joint targets for the carry pose: shoulder pitch, roll, yaw and elbow per arm, wrists held at zero."""
    a = CARRY_POSES[carry][0]
    return np.concatenate([a[:4], [0.0, 0.0, 0.0], a[4:], [0.0, 0.0, 0.0]])
CARRY_POSE = CARRY_POSES["hug"][0]
BOX_SIZE = np.array([0.25, 0.25, 0.20])        # depth (x), width (y), height (z)

SURFACES = ["flat", "ramp", "slippery", "debris", "stairs", "site", "trench", "beam", "realsite"]
# "realsite" is the 44 m site, a whole course on its own (testbed/realsite.py); it cannot be combined with the
# test surfaces. COURSE_ORDER joins the test surfaces into one course (trench and beam left out), followed by
# a 15.5 m "site" stretch with overhead, hanging and side hazards.
COURSE_ORDER = ["flat", "ramp", "stairs", "slippery", "debris", "site"]
SITE_LAYOUT = [(1.2, "pipe"), (3.0, "hoist"), (4.8, "beam_left"), (6.6, "conduit"), (8.4, "load"),
               (10.2, "duct"), (12.0, "header"), (13.8, "brace")]


@dataclass
class SurfaceParams:
    ramp_deg: float = 10.0
    ramp_run: float = 2.5
    ramp_top: float = 1.0          # length of the flat landing at the top of the ramp
    slip_friction: float = 0.25
    obstacle_h: tuple = (0.02, 0.05)
    obstacle_count: int = 10
    trench_gap: tuple = (0.25, 0.45)
    trench_support: float = 0.14
    beam_width: float = 0.20
    beam_length: float = 3.0
    stair_rise: float = 0.20
    stair_tread: float = 0.25
    stair_steps: int = 4
    stair_landing: float = 1.0     # length of the flat landing at the top of the stairs
    decor: int = 1                 # realsite only: 0 = leave out all decoration (for tests and speed checks)
    start_x: float = 0.0           # realsite only: start further along the route (e.g. 27 = just before the open bay)
    moving_at: str = ""            # realsite only: put the moving hazards at this section instead of the open bay
                                   # (apron, ramp, stairs, wet, debris); "" = default spots


@dataclass
class Segment:
    name: str
    x0: float
    x1: float
    vx: float                         # walking command used on this segment
    info: dict = field(default_factory=dict)
    kind: str = ""                    # surface type for walking speeds and surface rules; "" = same as name

    @property
    def surface(self):
        return self.kind or self.name


@dataclass
class Course:
    segments: list
    x_start: float
    x_goal: float
    hazards: list = field(default_factory=list)


class SceneBuilder:
    def __init__(self, payload_kg: float = 4.1, seed: int = 0, params: SurfaceParams | None = None,
                 hazards: bool = False, static_hazards: bool = True, moving=(), contact: bool = False):
        self.with_hazards = hazards
        self.static_hazards = static_hazards     # static construction hazards (hazards.py)
        self.contact = contact                   # --contact: physical contact with hazards (contact.py)
        self.moving = tuple(moving) if hazards else ()   # moving hazard kinds to place (moving_hazards.py)
        self.hazards = []
        self.display_group = DISPLAY_GROUP
        self.payload_kg = payload_kg
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.p = params or SurfaceParams()
        self.spec = mujoco.MjSpec.from_file(str(ROBOT["xml"]))
        self.wb = self.spec.worldbody
        self._n = 0
        self._style()

    # ------------------------------------------------------------- appearance
    def _texture(self, name, rgb1, rgb2, builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT,
                 mark=mujoco.mjtMark.mjMARK_RANDOM, markrgb=(0, 0, 0), random=0.0, size=512):
        self.spec.add_texture(name=name, type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=builtin,
                              rgb1=list(rgb1), rgb2=list(rgb2), mark=mark, markrgb=list(markrgb),
                              random=random, width=size, height=size)

    def _material(self, name, texture=None, rgba=(1, 1, 1, 1), texrepeat=(1, 1), reflectance=0.0,
                  specular=0.3, shininess=0.3):
        mat = self.spec.add_material(name=name, rgba=list(rgba), texrepeat=list(texrepeat),
                                     reflectance=reflectance, specular=specular, shininess=shininess)
        mat.texuniform = True
        if texture:
            mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = texture
        return mat

    def _style(self):
        s = self.spec
        for key in list(s.keys):
            s.delete(key)
        s.visual.global_.offwidth = 1920
        s.visual.global_.offheight = 1080
        s.visual.quality.shadowsize = 8192
        s.visual.rgba.haze = [0.85, 0.88, 0.92, 1]
        s.visual.map.znear = 0.01
        s.visual.map.zfar = 80
        s.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
                      builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                      rgb1=[0.55, 0.72, 0.92], rgb2=[0.95, 0.96, 1.0], width=512, height=3072)
        self._texture("dirt", (0.45, 0.36, 0.27), (0.45, 0.36, 0.27), markrgb=(0.33, 0.25, 0.17), random=0.25)
        self._texture("concrete", (0.60, 0.60, 0.58), (0.57, 0.57, 0.55), builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                      markrgb=(0.45, 0.45, 0.43), random=0.03)
        self._texture("plywood", (0.78, 0.62, 0.40), (0.74, 0.58, 0.37), builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                      markrgb=(0.6, 0.45, 0.28), random=0.05)
        self._texture("wet", (0.30, 0.42, 0.52), (0.27, 0.38, 0.48), markrgb=(0.5, 0.65, 0.8), random=0.03)
        self._texture("cardboard", (0.72, 0.55, 0.34), (0.70, 0.53, 0.32), markrgb=(0.6, 0.45, 0.26), random=0.06)
        self._material("dirt", "dirt", texrepeat=(0.6, 0.6), specular=0.05)
        self._material("concrete", "concrete", texrepeat=(2, 2), specular=0.1)
        self._material("plywood", "plywood", texrepeat=(1, 1), specular=0.2)
        self._material("wet", "wet", texrepeat=(1, 1), reflectance=0.35, specular=0.9, shininess=0.9)
        self._material("cardboard", "cardboard", texrepeat=(4, 4), specular=0.1)
        self._material("steel", rgba=(0.93, 0.62, 0.12, 1), specular=0.6, shininess=0.6)
        self._material("timber", rgba=(0.80, 0.52, 0.25, 1), specular=0.2)
        self._material("hazard", rgba=(0.98, 0.80, 0.05, 1), specular=0.3)
        self._material("dark", rgba=(0.12, 0.12, 0.12, 1))
        self._material("brick", rgba=(0.62, 0.25, 0.18, 1))
        self._material("pipe", rgba=(0.55, 0.57, 0.6, 1), specular=0.7, shininess=0.7)

        # the robot file has no lights or floor
        for name, pos, d, diffuse in (("main_light", [0, 0, 3], [0, 0, -1], 0.55),
                                      ("side_light", [2, 2, 2], [-1, -1, -1], 0.3),
                                      ("back_light", [-3, -2, 3], [1, 0, -1], 0.2)):
            light = s.worldbody.add_light(name=name, pos=pos, dir=d, diffuse=[diffuse] * 3, specular=[0.1] * 3)
            light.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
            light.castshadow = name == "main_light"
        s.worldbody.add_geom(name="ground", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 1])
        s.visual.headlight.diffuse = [0.35] * 3
        s.visual.headlight.ambient = [0.28] * 3
        s.visual.headlight.specular = [0.1] * 3

        ground = s.geom("ground")
        ground.pos = [0, 0, -PIT_DEPTH]
        ground.material = "dirt"
        ground.group = TERRAIN_GROUP

    # ------------------------------------------------------------- primitives
    def _name(self, prefix):
        self._n += 1
        return f"{prefix}_{self._n}"

    def box(self, center, half, material, friction=None, quat=None, priority=0, collide=True, prefix="terrain"):
        g = self.wb.add_geom(name=self._name(prefix), type=mujoco.mjtGeom.mjGEOM_BOX,
                             pos=list(center), size=list(half), material=material, group=TERRAIN_GROUP)
        if quat is not None:
            g.quat = list(quat)
        if friction is not None:
            g.friction = [friction, 0.005, 0.0001]
        g.priority = priority
        g.condim = 3
        if not collide:
            g.contype = 0
            g.conaffinity = 0
        else:
            g.contype = 1
            g.conaffinity = 3      # bit 2 lets the payload box collide with terrain if it is dropped
        return g

    def deck(self, x0, x1, z_top=0.0, material="concrete", width=DECK_WIDTH, overlap=0.005):
        """Solid slab from the pit floor up to z_top (overlapping its neighbours by 5 mm so
        there is never a seam a height ray or a toe could slip through)."""
        h = (z_top + PIT_DEPTH) / 2
        return self.box([(x0 + x1) / 2, 0, z_top - h], [(x1 - x0) / 2 + overlap, width / 2, h], material)

    def wedge(self, x0, x1, z0, z1, material, width=DECK_WIDTH):
        """Solid ramp from (x0, z0) to (x1, z1), filled down to the pit floor (convex mesh)."""
        name = self._name("wedge")
        b = -PIT_DEPTH
        hw = width / 2
        verts = []
        for y in (-hw, hw):
            verts += [x0, y, b, x1, y, b, x1, y, z1, x0, y, z0]
        self.spec.add_mesh(name=name, uservert=verts)
        g = self.wb.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name,
                             material=material, group=TERRAIN_GROUP)
        g.contype = 1
        g.conaffinity = 3
        g.condim = 3
        return g

    def stripe(self, x, z_top, width=DECK_WIDTH, depth=0.04):
        """Thin yellow hazard stripe painted on a surface (visual only)."""
        self.box([x, 0, z_top + 0.0005], [depth / 2, width / 2, 0.0006], "hazard", collide=False, prefix="paint")

    # ------------------------------------------------------------- surfaces
    def hazard(self, kind, x, ground_z=0.0):
        from .hazards import build_hazard
        if self.with_hazards and self.static_hazards:
            self.hazards.append(build_hazard(self, kind, x, ground_z, self.rng))

    def moving_hazard(self, kind, x, ground_z=0.0, **opts):
        """Add a moving hazard if its kind was asked for. It draws from its own random stream (seeded from the scene
        seed and its index), so the static hazards and debris come out the same with or without moving hazards."""
        from .moving_hazards import build_moving
        if self.with_hazards and kind in self.moving:
            k = len([h for h in self.hazards if getattr(h, "moving", False)])
            rng = np.random.default_rng([self.seed, 77, k])
            self.hazards.append(build_moving(self, kind, x, ground_z, rng, index=k, **opts))

    def build_flat(self, x0):
        L = 4.0
        self.deck(x0, x0 + L, material="concrete")
        self.hazard("pipe", x0 + 2.2)
        return Segment("flat", x0, x0 + L, vx=0.5)

    def build_site(self, x0):
        """Deck with a sequence of overhead, hanging and side hazards every 1.8 m (see SITE_LAYOUT)."""
        L = SITE_LAYOUT[-1][0] + 1.7
        self.deck(x0, x0 + L, material="concrete")
        for dx, kind in SITE_LAYOUT:
            self.hazard(kind, x0 + dx)
        return Segment("site", x0, x0 + L, vx=0.4, info=dict(hazards=[k for _, k in SITE_LAYOUT]))

    def build_ramp(self, x0):
        th = np.deg2rad(self.p.ramp_deg)
        run, top = self.p.ramp_run, self.p.ramp_top
        h = run * np.tan(th)
        self.wedge(x0, x0 + run, 0.0, h, "plywood")
        self.deck(x0 + run, x0 + run + top, z_top=h, material="plywood")
        self.wedge(x0 + run + top + run, x0 + run + top, 0.0, h, "plywood")  # mirrored: descends toward +x
        self.stripe(x0 + 0.02, 0.0)
        self.hazard("header", x0 + run + top / 2, ground_z=h)
        return Segment("ramp", x0, x0 + 2 * run + top, vx=0.9, info=dict(slope_deg=self.p.ramp_deg, rise=h))

    def build_slippery(self, x0):
        L = 4.0
        g = self.deck(x0, x0 + L, material="wet")
        g.friction = [self.p.slip_friction, 0.005, 0.0001]
        g.priority = 1  # this geom's friction wins over the foot's
        return Segment("slippery", x0, x0 + L, vx=0.4, info=dict(friction=self.p.slip_friction))

    def build_debris(self, x0):
        L = 4.0
        self.deck(x0, x0 + L, material="concrete")
        items = []
        xs = np.sort(self.rng.uniform(x0 + 0.3, x0 + L - 0.3, self.p.obstacle_count))
        for x in xs:
            y = self.rng.uniform(-0.45, 0.45)
            h = self.rng.uniform(*self.p.obstacle_h)
            kind = self.rng.choice(["lumber", "brick", "pipe"])
            yaw = self.rng.uniform(-np.pi, np.pi)
            q = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
            if kind == "pipe":
                r = h / 2
                ln = self.rng.uniform(0.2, 0.5)
                g = self.wb.add_geom(name=self._name("pipe"), type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                                     pos=[x, y, r], size=[r, ln / 2, 0], material="pipe", group=TERRAIN_GROUP)
                # capsule axis is local z: lay it down along a random horizontal direction
                rot = np.zeros(4)
                mujoco.mju_mulQuat(rot, np.array(q, float), np.array([np.cos(np.pi / 4), np.sin(np.pi / 4), 0, 0]))
                g.quat = list(rot)
                g.contype, g.conaffinity, g.condim = 1, 3, 3
            else:
                half = ([self.rng.uniform(0.15, 0.3), 0.045, h / 2] if kind == "lumber"
                        else [0.1, 0.05, h / 2])
                self.box([x, y, h / 2], half, "timber" if kind == "lumber" else "brick", quat=q, prefix=kind)
            items.append(dict(kind=str(kind), x=float(x), y=float(y), h=float(h)))
        self.hazard("load", x0 + 2.2)
        return Segment("debris", x0, x0 + L, vx=0.4, info=dict(items=items))

    def build_trench(self, x0):
        w = self.p.trench_support
        self.stripe(x0 - 0.03, 0.0)
        x = x0
        gaps = []
        supports = 7
        for i in range(supports):
            self.box([x + w / 2, 0, -PIT_DEPTH / 2], [w / 2, DECK_WIDTH / 2 * 0.8, PIT_DEPTH / 2], "timber")
            x += w
            if i < supports - 1:
                gap = self.rng.uniform(*self.p.trench_gap)
                gaps.append(round(float(gap), 3))
                x += gap
        return Segment("trench", x0, x, vx=0.3, info=dict(gaps=gaps, support=w))

    def build_beam(self, x0):
        L, w = self.p.beam_length, self.p.beam_width
        self.box([x0 + L / 2, 0, -PIT_DEPTH / 2], [L / 2, w / 2, PIT_DEPTH / 2], "steel")
        self.stripe(x0 - 0.03, 0.0)
        return Segment("beam", x0, x0 + L, vx=0.3, info=dict(width=w))

    def build_stairs(self, x0):
        r, t, n = self.p.stair_rise, self.p.stair_tread, self.p.stair_steps
        landing = self.p.stair_landing
        x = x0
        for i in range(1, n + 1):
            self.deck(x, x + t, z_top=i * r, material="concrete")
            self.stripe(x + 0.02, i * r)
            x += t
        self.deck(x, x + landing, z_top=n * r, material="concrete")
        x += landing
        for i in range(n - 1, -1, -1):
            if i > 0:
                self.deck(x, x + t, z_top=i * r, material="concrete")
                self.stripe(x + t - 0.02, i * r)
            else:
                self.deck(x, x + t, z_top=0.0, material="concrete")
            x += t
        return Segment("stairs", x0, x, vx=0.3, info=dict(rise=r, tread=t, steps=n))

    # ------------------------------------------------------------- course
    def build_course(self, surfaces):
        segments = []
        self.deck(-1.5, LEAD_IN, material="concrete")
        self.stripe(-0.6, 0.0, depth=0.08)
        x = LEAD_IN
        for i, name in enumerate(surfaces):
            seg = getattr(self, f"build_{name}")(x)
            segments.append(seg)
            x = seg.x1
            gap = CONNECTOR if i < len(surfaces) - 1 else LEAD_OUT
            self.deck(x, x + gap, material="concrete")
            x += gap
        self.stripe(x - LEAD_OUT + 1.0, 0.0, depth=0.08)
        self.deck(x, x + 1.0, material="concrete")
        return Course(segments=segments, x_start=0.0, x_goal=x - LEAD_OUT + 1.0, hazards=self.hazards)

    # ------------------------------------------------------------- payload
    def add_payload(self):
        if self.payload_kg <= 0:
            return
        body = self.wb.add_body(name="payload", pos=[0.3, 0, 0.85])
        body.add_freejoint(name="payload_free")
        hx, hy, hz = BOX_SIZE / 2
        g = body.add_geom(name="payload_box", type=mujoco.mjtGeom.mjGEOM_BOX, size=[hx, hy, hz],
                          material="cardboard", mass=self.payload_kg, group=DISPLAY_GROUP)
        g.contype, g.conaffinity = 2, 0   # touches terrain only (if dropped), never the robot
        tape = body.add_geom(name="payload_tape", type=mujoco.mjtGeom.mjGEOM_BOX,
                             size=[hx + 0.001, 0.025, hz + 0.001], material="dark", group=DISPLAY_GROUP)
        tape.contype = tape.conaffinity = 0
        tape.density = 0
        tape.mass = 0
        for hand in ("left_rubber_hand", "right_rubber_hand"):
            self.spec.add_equality(type=mujoco.mjtEq.mjEQ_WELD, name=f"grip_{hand[:-12]}",
                                   name1="payload", name2=hand, objtype=mujoco.mjtObj.mjOBJ_BODY,
                                   solref=[0.01, 1.0])

    # ------------------------------------------------------------- compile
    def build(self, surfaces, before_compile=None):
        """Build and compile. `before_compile(spec)` may change the spec first (used by the video renderer to add
        renderer-only items such as Filament's sky light; never used for simulation)."""
        if "realsite" in surfaces:
            if list(surfaces) != ["realsite"]:
                raise ValueError("realsite is a whole course; it cannot be combined with other surfaces")
            from .realsite_builder import build_realsite
            course = build_realsite(self)
        else:
            course = self.build_course(surfaces)
        self.add_payload()
        if self.contact:
            from .contact import add_contact_geometry
            add_contact_geometry(self)
        if before_compile is not None:
            before_compile(self.spec)
        model = self.spec.compile()
        model.opt.timestep = ROBOT["sim_dt"]
        return model, course


def initial_state(model, data, x=0.0, height=0.80, rng=None, carry="hug"):
    """Robot standing at the start in the policy's stand pose with the carry-pose arms,
    and the payload welded between the hands. With an rng, the start is perturbed
    per trial: +-5 cm lateral, +-5 deg heading and +-2 deg noise on leg/waist joints."""
    mujoco.mj_resetData(model, data)
    y, yaw = 0.0, 0.0
    q = np.array(ROBOT["stand"], dtype=float).copy()
    q[15:] = arm_pose(carry)
    if rng is not None:
        y = rng.uniform(-0.05, 0.05)
        yaw = np.deg2rad(rng.uniform(-5, 5))
        q[:15] += np.deg2rad(rng.uniform(-2, 2, 15))
    data.qpos[0:3] = [x, y, height]
    data.qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    for name, val in zip(ROBOT["dof_names"], q):
        data.qpos[model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)]] = val
    mujoco.mj_kinematics(model, data)
    _place_payload(model, data, CARRY_POSES[carry][1])
    mujoco.mj_forward(model, data)


def _place_payload(model, data, offset):
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "payload")
    if bid < 0:
        return
    lh = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_rubber_hand")
    rh = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_rubber_hand")
    torso = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
    R_t = data.xmat[torso].reshape(3, 3)
    center = 0.5 * (data.xpos[lh] + data.xpos[rh]) + R_t @ offset
    quat = data.xquat[torso].copy()
    jadr = model.jnt_qposadr[model.body_jntadr[bid]]
    data.qpos[jadr:jadr + 3] = center
    data.qpos[jadr + 3:jadr + 7] = quat
    # Weld each hand to the box at exactly this relative pose.
    for hand_id, eq_name in ((lh, "grip_left"), (rh, "grip_right")):
        eid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, eq_name)
        R1 = R_t  # box orientation = torso orientation
        p_rel = R1.T @ (data.xpos[hand_id] - center)
        q_box_inv = np.zeros(4)
        mujoco.mju_negQuat(q_box_inv, quat)
        q_rel = np.zeros(4)
        mujoco.mju_mulQuat(q_rel, q_box_inv, data.xquat[hand_id])
        model.eq_data[eid, 0:3] = 0.0
        model.eq_data[eid, 3:6] = p_rel
        model.eq_data[eid, 6:10] = q_rel
        model.eq_data[eid, 10] = 1.0
