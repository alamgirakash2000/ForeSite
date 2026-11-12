"""Static construction-site hazards in the walkway that the robot has to avoid with its upper
body: duck under overhead pipes / headers / hanging loads, twist or bend away from beams that
stick into the path, and combinations of these for diagonal braces.

Each hazard is drawn with ordinary MuJoCo geoms. By default they are visual only: the robot's
upper body has no collision geometry, so a hit is measured geometrically, like the SPARK
benchmark. With contact=True the hazard geoms collide (testbed/contact.py). Each hazard is
described to an avoidance policy as a set of capsules (segment a-b with a radius). Heights are
relative to the local ground; each trial jitters them by +-3 cm (lateral +-4 cm).
"""
from dataclasses import dataclass, field

import mujoco
import numpy as np

POST_Y = 0.78        # scaffold posts stand at the deck edges, outside the robot's path


@dataclass
class Capsule:
    a: np.ndarray
    b: np.ndarray
    radius: float
    owner: "Hazard" = None
    vel: np.ndarray = field(default_factory=lambda: np.zeros(3))
    escape: np.ndarray | None = None
    ground: float | None = None     # height of the walking surface under the hazard


@dataclass
class Hazard:
    kind: str
    label: str
    x: float
    capsules: list
    hit: bool = False
    hit_label: str = ""
    min_gap: float = np.inf
    peak: np.ndarray = field(default_factory=lambda: np.zeros(3))   # measured |twist| deg, bend deg, squat cm
    contact_geoms: list = field(default_factory=list)   # spec geoms that collide when contact=True


# kind -> (label, what it asks of the robot)
KINDS = {
    "pipe": ("overhead pipe", "duck"),
    "header": ("low door header", "duck"),
    "beam_left": ("scaffold tube from the left", "twist / duck"),
    "beam_right": ("steel beam from the right", "twist / duck"),
    "load": ("hanging crane load", "duck + twist"),
    "brace": ("diagonal scaffold brace", "duck + twist"),
    # torso hazards: hang down into the head / shoulder zone just off the centre line, so squatting
    # alone cannot get under them; the head has to move sideways (bend forward + twist away).
    "hoist": ("chain hoist hanging left", "bend + twist right"),
    "conduit": ("conduit drop on the right", "bend + twist left"),
    "duct": ("low ventilation duct", "bend + squat"),
}

# Geometry of the torso hazards (heights above local ground, lateral offsets; y > 0 = left), chosen
# from the measured posture map (foresite/data/posture_map_rpl.npz) so that squatting alone or bending alone barely
# clears them (-0.02..+0.04 m), while bending forward + twisting away (+ squatting) clears ~0.1 m.
HOIST_Y, HOIST_BOTTOM = 0.19, 1.00
CONDUIT_Y, CONDUIT_BOTTOM = -0.19, 1.00
DUCT_BOTTOM = 1.16
GANTRY_Z = 2.3


def build_hazard(b, kind, x, ground_z, rng):
    """Add the hazard's geoms through SceneBuilder `b` and return its Hazard description."""
    dz = rng.uniform(-0.03, 0.03) if rng is not None else 0.0
    dy = rng.uniform(-0.04, 0.04) if rng is not None else 0.0
    g = ground_z
    caps = []
    solid = []          # the hazard's own geoms (not its support posts): they collide in contact mode

    def cyl(p0, p1, r, material, collide_part=True):
        geom = b.wb.add_geom(name=b._name("hz"), type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[*p0, *p1],
                             size=[r, 0, 0], material=material, group=b.display_group)
        geom.contype = geom.conaffinity = 0
        if collide_part:
            caps.append(Capsule(np.array(p0, float), np.array(p1, float), r))
            solid.append(geom)
        return geom

    def post(y, top):
        cyl([x, y, g], [x, y, g + top], 0.03, "pipe", collide_part=False)

    def box(center, half, material, rgba=None):
        geom = b.wb.add_geom(name=b._name("hz"), type=mujoco.mjtGeom.mjGEOM_BOX, pos=list(center), size=list(half),
                             material=material, group=b.display_group)
        geom.contype = geom.conaffinity = 0
        solid.append(geom)
        return geom

    if kind == "pipe":
        h = 1.32 + dz          # a short squat clears it
        post(POST_Y, h + 0.12)
        post(-POST_Y, h + 0.12)
        cyl([x, -POST_Y, g + h], [x, POST_Y, g + h], 0.055, "pipe")
    elif kind == "header":
        bottom = 1.20 + dz     # squat + a slight bend
        for y in (0.68, -0.68):
            box([x, y, g + (bottom + 0.14) / 2], [0.06, 0.05, (bottom + 0.14) / 2], "timber")
        box([x, 0, g + bottom + 0.07], [0.075, 0.74, 0.07], "hazard")
        for k in range(-3, 4):   # black hazard stripes on the header
            box([x - 0.076, k * 0.2, g + bottom + 0.07], [0.002, 0.05, 0.071], "dark")
        caps.append(Capsule(np.array([x, -0.74, g + bottom + 0.075]), np.array([x, 0.74, g + bottom + 0.075]), 0.075))
    elif kind in ("beam_left", "beam_right"):
        s = 1 if kind == "beam_left" else -1
        h = (1.08 if s > 0 else 1.12) + dz
        tip = s * 0.20 + dy      # reaches the shoulder line, not the head
        post(s * POST_Y, h + 0.25)
        cyl([x, s * POST_Y, g + h], [x, tip, g + h], 0.045, "steel" if s < 0 else "pipe")
    elif kind == "load":
        bottom = 1.12 + dz
        yc = -0.27 + dy
        box([x, yc, g + bottom + 0.15], [0.17, 0.17, 0.15], "timber")             # crate
        box([x, yc, g + bottom + 0.15], [0.172, 0.04, 0.152], "dark")             # strap
        cyl([x, yc, g + bottom + 0.30], [x, yc, g + 2.6], 0.008, "dark", collide_part=False)   # crane cable
        caps.append(Capsule(np.array([x, yc - 0.06, g + bottom + 0.15]), np.array([x, yc + 0.06, g + bottom + 0.15]),
                            0.17))
    elif kind == "brace":
        p0 = [x - 0.05, POST_Y, g + 1.55 + dz]
        p1 = [x + 0.05, -POST_Y, g + 1.02 + dz]
        post(POST_Y, 1.7)
        post(-POST_Y, 1.7)
        cyl(p0, p1, 0.03, "pipe")
    elif kind in ("hoist", "conduit"):
        s = 1 if kind == "hoist" else -1
        yc = (HOIST_Y if s > 0 else CONDUIT_Y) + dy
        bottom = (HOIST_BOTTOM if s > 0 else CONDUIT_BOTTOM) + dz
        # overhead support: two posts at the deck edges and a beam across
        post(POST_Y, GANTRY_Z)
        post(-POST_Y, GANTRY_Z)
        cyl([x, -POST_Y, g + GANTRY_Z], [x, POST_Y, g + GANTRY_Z], 0.04, "steel", collide_part=False)
        if kind == "hoist":
            # yellow hook block on a chain
            box([x, yc, g + bottom + 0.10], [0.07, 0.05, 0.08], "hazard")
            cyl([x, yc, g + bottom + 0.02], [x, yc, g + bottom + 0.035], 0.025, "dark", collide_part=False)  # hook
            caps.append(Capsule(np.array([x, yc, g + bottom + 0.07]), np.array([x, yc, g + bottom + 0.13]), 0.07))
            cyl([x, yc, g + bottom + 0.18], [x, yc, g + GANTRY_Z], 0.012, "dark")                           # chain
        else:
            # grey conduit coming down from the beam to a junction box
            box([x, yc, g + bottom + 0.06], [0.06, 0.06, 0.06], "pipe")
            caps.append(Capsule(np.array([x, yc, g + bottom + 0.05]), np.array([x, yc, g + bottom + 0.07]), 0.075))
            cyl([x, yc, g + bottom + 0.12], [x, yc, g + GANTRY_Z], 0.022, "pipe")
    elif kind == "duct":
        # rectangular sheet-metal duct across the walkway, hung from posts at the deck edges
        bottom = DUCT_BOTTOM + dz
        hh, hd = 0.14, 0.17          # half height, half depth (along the walk)
        post(POST_Y, bottom + 2 * hh + 0.1)
        post(-POST_Y, bottom + 2 * hh + 0.1)
        box([x, 0, g + bottom + hh], [hd, POST_Y, hh], "pipe")
        for k in range(-3, 4):       # seams
            box([x, k * 0.22, g + bottom + hh], [hd + 0.003, 0.006, hh + 0.003], "dark")
        # two capsules along y cover the rectangle's lower half (what the robot can reach)
        for xo in (-hd + hh * 0.6, hd - hh * 0.6):
            caps.append(Capsule(np.array([x + xo, -POST_Y, g + bottom + hh]), np.array([x + xo, POST_Y, g + bottom + hh]), hh))
    else:
        raise ValueError(kind)
    hz = Hazard(kind=kind, label=KINDS[kind][0], x=x, capsules=caps, contact_geoms=solid)
    for c in caps:
        c.owner = hz
        c.ground = g
    return hz


def _horizontal_dist(h, px, py):
    """Smallest horizontal distance from the point (px, py) to the surface of any capsule of hazard h."""
    best = np.inf
    p = np.array([px, py])
    for c in h.capsules:
        a, b = np.asarray(c.a)[:2], np.asarray(c.b)[:2]
        ab = b - a
        t = float(np.clip((p - a) @ ab / max(float(ab @ ab), 1e-12), 0.0, 1.0))
        best = min(best, float(np.linalg.norm(p - (a + t * ab))) - c.radius)
    return best


class HazardField:
    """Runtime view of the course's hazards (static and moving). An avoidance policy reads it as
    Simulation.hazards (testbed/sim.py). Only hazards near the robot are 'active'."""

    def __init__(self, model, hazards, ahead=4.0, behind=1.0, pred="exact", pred_sigma=0.03, seed=0,
                 pred_delay=0.0, detect_range=None):
        self.model = model
        self.hazards = hazards
        self.ahead, self.behind = ahead, behind
        self.pelvis = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.enabled = True
        self.active = []          # capsules as an avoidance policy perceives them
        self.truth = []           # true capsules, used to score hits (same objects unless pred="noisy")
        self.moving = [h for h in hazards if getattr(h, "moving", False)]
        for h in self.moving:
            h.bind(model)
        self.pred = pred
        self.noisy = {}
        self.pred_delay = float(pred_delay)          # observation delay in s (with pred="noisy")
        self.detect_range = detect_range            # m: a moving hazard is seen once within this range (None: always)
        self.detected = set()
        if pred == "noisy":
            from .moving_hazards import NoisyPredictor
            rng = np.random.default_rng(seed + 5000)
            self.noisy = {id(h): NoisyPredictor(h, sigma=pred_sigma, rng=rng, delay=self.pred_delay)
                          for h in self.moving}

    def reset(self, data):
        for h in self.hazards:
            h.hit, h.hit_label, h.min_gap = False, "", np.inf
            h.peak = np.zeros(3)
            for c in h.capsules:
                c.escape = None
        for h in self.moving:
            h.reset(self.model, data)
        for p in self.noisy.values():
            p.hist.clear()
        self.reached = set()
        self.detected = set()
        for p in self.noisy.values():
            p.truth.clear()
        self.update(data, 0.0)

    def update(self, data, t):
        x = data.xpos[self.pelvis][0]
        for h in self.moving:                 # move the moving hazards (mocap, actuators, release) for this step
            h.step(self.model, data, t, x)
        if self.pred_delay > 0:
            for p in self.noisy.values():
                p.record(t)
        near = [h for h in self.hazards if self.enabled and -self.behind <= h.x - x <= self.ahead]
        for h in near:
            self.reached.add(id(h))
        self.truth = [c for h in near for c in h.capsules]
        seen = near
        if self.detect_range is not None:
            px, py = data.xpos[self.pelvis][0], data.xpos[self.pelvis][1]
            for h in near:
                if getattr(h, "moving", False) and id(h) not in self.detected and \
                        _horizontal_dist(h, px, py) <= self.detect_range:
                    self.detected.add(id(h))
            seen = [h for h in near if not getattr(h, "moving", False) or id(h) in self.detected]
        if not self.noisy:
            self.active = self.truth if seen is near else [c for h in seen for c in h.capsules]
            return
        self.active = []
        for h in seen:
            p = self.noisy.get(id(h))
            if p is None:
                self.active += h.capsules
                continue
            p.observe(t)
            est, vel = p.estimate()
            for c, (a, b, r), v in zip(h.capsules, est, vel):
                pc = Capsule(a, b, r, owner=h, vel=v, ground=c.ground)
                self.active.append(pc)

    def predictor(self, hazard):
        """predict(t) of a hazard as an avoidance policy may use it: model-based (exact) or estimated (noisy)."""
        p = self.noisy.get(id(hazard))
        return p.predict if p is not None else hazard.predict

    def clear_active(self, data):
        self.active = []

    def reached_hazards(self):
        return [h for h in self.hazards if id(h) in self.reached]

    def owner_of(self, part):
        return part.owner
