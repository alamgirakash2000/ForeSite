"""Physical contact mode (contact=True, or `--contact` on the command line). The default is geometric (no contact).

Collision bits (contype / conaffinity):
  1  terrain and the robot's legs and feet (as by default)    terrain: 1 / 3, legs: 1 / 1
  2  the box against terrain (as by default) and hazards      box: 2 / 8
  4  the robot's upper body (extra capsules, zero mass)      upper body: 4 / 8
  8  hazards                                                  hazards: 8 / 6 (touch the upper body and the box)
So the upper body never touches the legs, the box or the terrain, the box never touches the robot, and hazards touch
both. The falling object keeps bit 2 so it still lands on terrain.

The upper-body capsules have zero mass and are in geom group 5 (not drawn, not seen by RPL's depth), so walking is
unchanged (checked by `python -m testbed.tests.test_contact`).
"""
import os

import mujoco
import numpy as np

UPPER_GROUP = 5
BIT_TERRAIN, BIT_BOX, BIT_UPPER, BIT_HAZARD = 1, 2, 4, 8

# (body, from, to, radius) in the body's frame: head, chest, upper arms, forearms (RPL's 29-joint G1)
UPPER_CAPSULES = [
    ("torso_link", (0.01, 0.0, 0.38), (0.01, 0.0, 0.44), 0.095),          # head
    ("torso_link", (0.0, 0.0, 0.06), (0.0, 0.0, 0.26), 0.11),            # chest
    ("left_shoulder_yaw_link", (0.0, 0.0, 0.07), (0.016, 0.0, -0.08), 0.045),
    ("right_shoulder_yaw_link", (0.0, 0.0, 0.07), (0.016, 0.0, -0.08), 0.045),
    ("left_elbow_link", (0.0, 0.0, 0.0), (0.18, 0.0, -0.01), 0.04),
    ("right_elbow_link", (0.0, 0.0, 0.0), (0.18, 0.0, -0.01), 0.04),
]
UPPER_PART = {0: "head", 1: "chest", 2: "upper arm L", 3: "upper arm R", 4: "forearm L", 5: "forearm R"}

# Contact softness for hazard contacts: a stiff but not rigid contact (time constant 10 ms, damping ratio 1)
# and the default impedance; stated in the README.
HAZARD_SOLREF = (0.01, 1.0)
HAZARD_SOLIMP = (0.9, 0.95, 0.001, 0.5, 2.0)


def add_contact_geometry(b):
    """Called by SceneBuilder before compiling when contact mode is on."""
    s = b.spec
    for k, (body, a, c, r) in enumerate(UPPER_CAPSULES):
        g = s.body(body).add_geom(name=f"contact_upper_{k}", type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                                  fromto=[*a, *c], size=[r, 0, 0], group=UPPER_GROUP, rgba=[0.2, 0.6, 1.0, 0.3])
        g.contype, g.conaffinity = BIT_UPPER, BIT_HAZARD
        g.mass = 0.0
        g.density = 0.0
        g.condim = 3
    box = s.geom("payload_box")
    if box is not None:
        box.contype, box.conaffinity = BIT_BOX, BIT_HAZARD
    for h in b.hazards:
        for g in getattr(h, "contact_geoms", []):
            g.contype = g.contype | BIT_HAZARD
            g.conaffinity = BIT_UPPER | BIT_BOX
            g.condim = 3
            g.solref = list(HAZARD_SOLREF)
            g.solimp = list(HAZARD_SOLIMP)
    if os.environ.get("FORESITE_FLOOR_FIX") == "1":
        # Opt-in fix of a known issue: most realsite floor pieces have conaffinity 1, so a dropped box (bit 2) and
        # the hazard objects (bit 8) fall through them. With FORESITE_FLOOR_FIX=1 every walkable terrain geom also
        # collides with the box and the hazards. Off by default, so the default setup matches the one used for the
        # reported contact results. Used for videos (a dropped box then lands on the floor).
        from .scene import TERRAIN_GROUP
        for g in s.geoms:
            if g.group == TERRAIN_GROUP and g.contype != 0:
                g.conaffinity = g.conaffinity | BIT_BOX | BIT_HAZARD


def weld_forces(model, data, eq_ids):
    """Constraint force (N) of each weld in eq_ids, from the solver's constraint forces (first 3 rows)."""
    out = np.zeros(len(eq_ids))
    if data.nefc == 0:
        return out
    eq_rows = np.where(data.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY)[0]
    for k, e in enumerate(eq_ids):
        rows = eq_rows[data.efc_id[eq_rows] == e]
        if len(rows) >= 3:
            out[k] = float(np.linalg.norm(data.efc_force[rows[:3]]))
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Grip and hit monitoring
# ---------------------------------------------------------------------------------------------------------------------
# Grip limit (assumption, stated in the README): the G1 EDU arm is rated for about 3 kg per arm; a hand lets go of the
# box when the force through it stays above twice that weight (2 x 3 kg x 9.81 = 59 N) for 20 ms. Normal walking with
# the 4.1 kg box gives up to 33 N (flat) and 43 N (stairs) per hand.
GRIP_LIMIT = 2 * 3.0 * 9.81
GRIP_HOLD = 0.02
OUTCOME_WINDOW = 3.0
OUTCOMES = ("graze", "stumble, recovered", "box dropped", "fall", "fall from height")


class ContactMonitor:
    """Follows the grip and every hazard contact in contact mode (contact=True)."""

    def __init__(self, sim, grip_limit=GRIP_LIMIT, grip_hold=GRIP_HOLD):
        m = sim.model
        self.sim, self.m = sim, m
        self.grip_limit, self.grip_hold = grip_limit, grip_hold
        self.eqs = [e for e in (mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, n)
                                for n in ("grip_left", "grip_right")) if e >= 0]
        self.part = {}
        for k in range(len(UPPER_CAPSULES)):
            g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"contact_upper_{k}")
            if g >= 0:
                self.part[g] = UPPER_PART[k]
        box = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "payload_box")
        if box >= 0:
            self.part[box] = "box"
        self.owner = {}
        hazards = sim.hazards.hazards if sim.hazards is not None else []
        for h in hazards:
            for g in getattr(h, "contact_geoms", []):
                self.owner[g.id] = h
        self.dt = m.opt.timestep
        self.reset()

    def reset(self):
        self.grip_ok = True
        self.over = 0.0
        self.grip_peak = 0.0
        self.grip_broken_t = None
        self.events = []
        self.open = {}

    def substep(self, t):
        """Every physics step: grip force (break it if needed) and the contacts with hazards."""
        m, d = self.m, self.sim.data
        if self.grip_ok and self.eqs:
            f = weld_forces(m, d, self.eqs)
            self.grip_peak = max(self.grip_peak, float(f.max()))
            self.over = self.over + self.dt if f.max() > self.grip_limit else 0.0
            if self.over >= self.grip_hold - 1e-9:
                for e in self.eqs:
                    d.eq_active[e] = 0
                self.grip_ok = False
                self.grip_broken_t = t
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            h = self.owner.get(g1) or self.owner.get(g2)
            part = self.part.get(g1) or self.part.get(g2)
            if h is None or part is None:
                continue
            fc = np.zeros(6)
            mujoco.mj_contactForce(m, d, i, fc)
            f = float(np.linalg.norm(fc[:3]))
            ev = self.open.get(id(h))
            if ev is None or t - ev["last"] > 0.3:
                v, w = np.zeros(6), np.zeros(6)
                mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_GEOM, g1, v, 0)
                mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_GEOM, g2, w, 0)
                sim = self.sim
                ev = dict(hazard=h.label, kind=h.kind, t=t, last=t, parts={}, peak_force=0.0, impulse=0.0,
                          rel_speed=float(np.linalg.norm(v[3:] - w[3:])), falls0=sim.result.falls,
                          floor0=sim.ground_height(), y0=float(d.xpos[sim.pelvis][1]), tilt=0.0, zmin=np.inf,
                          ydev=0.0, grip0=self.grip_ok, done=False)
                self.open[id(h)] = ev
                self.events.append(ev)
            ev["last"] = t
            ev["parts"][part] = ev["parts"].get(part, 0.0) + f * self.dt
            ev["peak_force"] = max(ev["peak_force"], f)
            ev["impulse"] += f * self.dt

    def control(self, t):
        """Every control step: follow each hit for OUTCOME_WINDOW seconds, then classify it."""
        d, sim = self.sim.data, self.sim
        q = d.xquat[sim.pelvis]
        roll = np.arctan2(2 * (q[0] * q[1] + q[2] * q[3]), 1 - 2 * (q[1] ** 2 + q[2] ** 2))
        pitch = np.arcsin(np.clip(2 * (q[0] * q[2] - q[3] * q[1]), -1, 1))
        for ev in self.events:
            if ev["done"]:
                continue
            ev["tilt"] = max(ev["tilt"], abs(roll), abs(pitch - 0.08))
            ev["zmin"] = min(ev["zmin"], float(d.xpos[sim.pelvis][2]))
            ev["ydev"] = max(ev["ydev"], abs(float(d.xpos[sim.pelvis][1]) - ev["y0"]))
            if t - ev["t"] >= OUTCOME_WINDOW or sim.done:
                self._classify(ev)

    def _classify(self, ev):
        sim = self.sim
        fell = sim.result.falls > ev["falls0"]
        dropped = ev["grip0"] and (not self.grip_ok or sim.result.payload_dropped)
        if fell and ev["zmin"] < ev["floor0"] - 0.3:
            out = "fall from height"           # the pelvis ended up well below the floor it was walking on
        elif fell:
            out = "fall"
        elif dropped:
            out = "box dropped"
        elif ev["tilt"] > 0.25 or ev["ydev"] > 0.15:
            out = "stumble, recovered"
        else:
            out = "graze"
        ev["outcome"] = out
        ev["box_dropped"] = bool(dropped)
        ev["done"] = True

    def finish(self):
        for ev in self.events:
            if not ev["done"]:
                self._classify(ev)
        keep = ("hazard", "kind", "t", "peak_force", "impulse", "rel_speed", "outcome", "box_dropped", "tilt")
        out = []
        for ev in self.events:
            e = {k: (round(float(ev[k]), 4) if isinstance(ev[k], (float, np.floating)) else ev[k]) for k in keep}
            e["part"] = max(ev["parts"], key=ev["parts"].get)
            e["parts"] = sorted(ev["parts"])
            out.append(e)
        return out
