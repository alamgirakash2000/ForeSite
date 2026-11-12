"""Moving struck-by hazards: a swinging crane load, a worker carrying a long pipe or lumber, a
swinging excavator arm and a falling object (OSHA struck-by types: swinging, carried, falling).

Like the static hazards (testbed/hazards.py) they are hidden from RPL's depth cameras (DISPLAY_GROUP). By default
they never touch the robot (a hit is geometric: a robot safety sphere overlapping a hazard capsule); with
contact=True they collide (testbed/contact.py). They are described to an avoidance policy as capsules with a
velocity. Each hazard has a seeded random variant and predict(t): its capsules at a future time from its own known
motion model. This is model-based prediction (pred="exact"; privileged, since the hazard's true model is known).
NoisyPredictor (pred="noisy") instead estimates the motion from noisy observed positions.

Timing: each hazard starts moving when the robot reaches a trigger point, chosen per seed so that it meets the
robot's path near the time the robot gets there, early or late by a random offset. This is how a test scenario is
staged; after it starts, the hazard does not react to the robot.
"""
from dataclasses import dataclass, field

import mujoco
import numpy as np

from .hazards import Capsule, Hazard

G = 9.81
MOVING_KINDS = ("crane", "worker", "arm", "falling")
ROBOT_V_NOMINAL = 0.35        # m/s, the robot's typical measured speed near the moving hazards; sets the start points
HORIZON_CACHE = 4.0           # s of model-based prediction computed at once
CACHE_DT = 0.05


def _quat_z(yaw):
    return [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]


def _trapezoid(dist, vmax, acc):
    """Return f(t) -> (s, v, a) for a rest-to-rest move over `dist` with speed limit vmax and acceleration acc."""
    vmax = min(vmax, np.sqrt(dist * acc))
    ta = vmax / acc
    tc = max(0.0, (dist - vmax * ta) / vmax)
    T = 2 * ta + tc

    def f(t):
        if t <= 0:
            return 0.0, 0.0, 0.0
        if t < ta:
            return 0.5 * acc * t * t, acc * t, acc
        if t < ta + tc:
            return 0.5 * acc * ta * ta + vmax * (t - ta), vmax, 0.0
        if t < T:
            r = T - t
            return dist - 0.5 * acc * r * r, acc * r, -acc
        return dist, 0.0, 0.0
    return f, T


@dataclass
class MovingHazard(Hazard):
    """Base class. Subclasses fill `capsules` (true positions, updated every control step) and implement
    _build (spec), bind (ids), reset, _drive (mocap / actuators / events) and _model_capsules(t) (model-based)."""
    params: dict = field(default_factory=dict)
    trigger_x: float = 0.0
    t0: float | None = None           # time the motion started (None: waiting for the robot)
    moving: bool = True

    # ---- per-step update, called by HazardField before the physics steps
    def step(self, model, data, t, robot_x):
        if self.t0 is None and robot_x >= self.trigger_x:
            self.t0 = t
        self._drive(model, data, t)
        prev = [(c.a + c.b) / 2 for c in self.capsules]
        self._update_capsules(model, data, t)
        dt = t - self._t_last if getattr(self, "_t_last", None) is not None else 0.0
        jumped = getattr(self, "_jumped", False)          # moved by hand this step (e.g. put off the path)
        for c, p in zip(self.capsules, prev):
            c.vel = ((c.a + c.b) / 2 - p) / dt if (dt > 1e-9 and not jumped) else np.zeros(3)
        self._jumped = False
        self._t_last = t
        self._cache = None

    def reset(self, model, data):
        self.t0 = None
        self._t_last = None
        self._cache = None
        self._reset(model, data)
        self._update_capsules(model, data, 0.0)
        for c in self.capsules:
            c.vel = np.zeros(3)

    # ---- model-based prediction (pred="exact")
    def predict(self, t_future):
        """Capsules [(a, b, radius)] at absolute time t_future from the hazard's own motion model."""
        if self._cache is None:
            self._cache = self._predict_cache()
        times, segs = self._cache
        k = int(np.clip(np.searchsorted(times, t_future), 1, len(times) - 1))
        w = float(np.clip((t_future - times[k - 1]) / (times[k] - times[k - 1]), 0.0, 1.0))
        return [((1 - w) * a0 + w * a1, (1 - w) * b0 + w * b1, r)
                for (a0, b0, r), (a1, b1, _) in zip(segs[k - 1], segs[k])]

    def _predict_cache(self):
        t_now = self._t_last if self._t_last is not None else 0.0
        # a planner that looks further than 4 s ahead sets cache_horizon so the forecast reaches that far
        # (foresite/speed_planner.py does this)
        times = t_now + np.arange(0.0, max(HORIZON_CACHE, getattr(self, "cache_horizon", 0.0)) + 1e-9, CACHE_DT)
        return times, self._model_capsules(times)


# =====================================================================================================================
# Swinging crane load
# =====================================================================================================================
@dataclass
class CraneLoad(MovingHazard):
    def _build(self, b, x, gz, rng, opts):
        p = self.params
        p.update(L=float(rng.uniform(2.0, 5.0)), load=str(rng.choice(["pallet", "beam"])),
                 mass=float(rng.uniform(100.0, 500.0)), travel=float(rng.uniform(2.5, 4.0)),
                 v_t=float(rng.uniform(0.5, 1.0)), acc=0.5, bottom=float(rng.uniform(0.95, 1.25)),
                 side=int(rng.choice([-1, 1])), y_stop=float(rng.uniform(0.9, 1.6)),
                 yaw=float(rng.uniform(0, np.pi)), delay=float(rng.uniform(-1.5, 2.0)))
        dims = np.array([1.0, 0.8, 0.7]) if p["load"] == "pallet" else np.array([3.0, 0.3, 0.3])
        p["dims"] = dims.tolist()
        L, h = p["L"], dims[2]
        p["z_hook"] = gz + p["bottom"] + h + L
        # The trolley carries the load ACROSS the walkway and on to the landing side, where it stops with the load's
        # near edge 0.6-1.2 m from the path centre line (a crane does not park a load over a walkway); the load keeps
        # swinging there. Start and stop are measured from the load's edge across the path, so a 3 m beam turned
        # across the path is not left with its end over the walkway, where it would block the path for good.
        cy, sy = abs(np.cos(p["yaw"])), abs(np.sin(p["yaw"]))
        half_y = 0.5 * (dims[0] * sy + dims[1] * cy)           # half extent of the load across the path
        p["half_y"] = float(half_y)
        edge_start = p["travel"] - p["y_stop"]                  # 0.9 to 3.1 m: near edge before the move
        edge_stop = 0.6 + (p["y_stop"] - 0.9) / 0.7 * 0.6       # 0.6 to 1.2 m: near edge after the move
        p["edge_start"], p["edge_stop"] = float(edge_start), float(edge_stop)
        p["y0"] = p["side"] * (half_y + edge_start)
        p["y_stop"] = -p["side"] * (half_y + edge_stop)
        p["travel"] = float(abs(p["y0"] - p["y_stop"]))
        p["x"] = x
        self._traj, T = _trapezoid(p["travel"], p["v_t"], p["acc"])
        p["T_move"] = T
        # start when the robot is this far before the crossing: the load reaches the path about when the robot does
        t_cross = T * min(1.0, abs(p["y0"]) / p["travel"])
        self.trigger_x = x - ROBOT_V_NOMINAL * max(0.5, t_cross + p["delay"])
        dg = b.display_group
        nm = self.name
        tro = b.wb.add_body(name=f"{nm}_trolley", mocap=True, pos=[x, p["y0"], p["z_hook"]])
        for gm in (tro.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.14, 0.1, 0.2], pos=[0, 0, 0.2],
                                material="hazard", group=dg),
                   tro.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[0, 0, 0.4, 0, 0, 30.0], size=[0.012, 0, 0],
                                material="dark", group=dg)):
            gm.contype = gm.conaffinity = 0
        pend = tro.add_body(name=f"{nm}_pend", quat=_quat_z(p["yaw"]))
        I_est = p["mass"] * (L + h / 2) ** 2
        pend.add_joint(name=f"{nm}_ball", type=mujoco.mjtJoint.mjJNT_BALL, damping=0.01 * I_est)
        z_top = -L

        def geom(**kw):
            g = pend.add_geom(group=dg, **kw)
            g.contype = g.conaffinity = 0
            self.contact_geoms.append(g)         # rope, slings and load collide in contact mode
            return g
        geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[0, 0, 0, 0, 0, z_top + 0.6], size=[0.012, 0, 0], mass=1.0,
             material="dark")
        for sx in (-1, 1):                                   # two slings from the ring to the load ends
            for sy in (-1, 1):
                geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[0.008, 0, 0], mass=0.1, material="dark",
                     fromto=[0, 0, z_top + 0.6, sx * dims[0] * 0.4, sy * dims[1] * 0.4, z_top])
        if p["load"] == "pallet":
            geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[dims[0] / 2, dims[1] / 2, 0.07], pos=[0, 0, z_top - h + 0.07],
                 mass=0.05 * p["mass"], material="timber")
            geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[dims[0] / 2 - 0.02, dims[1] / 2 - 0.02, (h - 0.14) / 2],
                 pos=[0, 0, z_top - (h - 0.14) / 2], mass=0.95 * p["mass"], rgba=[0.62, 0.62, 0.6, 1])
        else:
            for k, hh in enumerate((0.0, 0.1)):              # two steel beams in a bundle
                geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[dims[0] / 2, 0.15, 0.05], pos=[0, 0, z_top - 0.05 - 2 * hh],
                     mass=0.5 * p["mass"], material="steel")
                geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[dims[0] / 2, 0.012, 0.1], pos=[0, 0, z_top - 0.15],
                     mass=0.0, material="steel") if k == 0 else None
        # capsules in the pendulum frame: the rope and the load
        cz = z_top - h / 2
        loc = [((0, 0, 0), (0, 0, z_top), 0.03)]
        if p["load"] == "pallet":
            loc += [((-0.3, s * 0.2, cz), (0.3, s * 0.2, cz), 0.42) for s in (-1, 1)]
        else:
            loc += [((-1.35, 0, cz), (1.35, 0, cz), 0.22)]
        self._loc = [(np.array(a, float), np.array(b_, float), r) for a, b_, r in loc]
        self.capsules = [Capsule(np.zeros(3), np.zeros(3), r) for _, _, r in self._loc]

    def bind(self, model):
        nm = self.name
        self.bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{nm}_pend")
        self.mid = model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{nm}_trolley")]
        j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{nm}_ball")
        self.qadr, self.vadr = model.jnt_qposadr[j], model.jnt_dofadr[j]

    def pivot(self, t):
        p = self.params
        s, v, a = self._traj(t - self.t0) if self.t0 is not None else (0.0, 0.0, 0.0)
        d = -p["side"]
        return np.array([p["x"], p["y0"] + d * s, p["z_hook"]]), np.array([0, d * v, 0.0]), np.array([0, d * a, 0.0])

    def _reset(self, model, data):
        data.mocap_pos[self.mid] = self.pivot(0.0)[0]
        data.qpos[self.qadr:self.qadr + 4] = [1, 0, 0, 0]
        data.qvel[self.vadr:self.vadr + 3] = 0.0
        mujoco.mj_kinematics(model, data)

    def _drive(self, model, data, t):
        data.mocap_pos[self.mid] = self.pivot(t)[0]

    def _update_capsules(self, model, data, t):
        R, o = data.xmat[self.bid].reshape(3, 3), data.xpos[self.bid]
        for c, (a, b_, r) in zip(self.capsules, self._loc):
            c.a, c.b = o + R @ a, o + R @ b_

    def _model_capsules(self, times):
        """Model-based prediction: integrate the pendulum (swing angles about x and y, with the known trolley
        acceleration) from the current state, then move the current capsule shape rigidly with the swing."""
        t_now = times[0]
        piv, piv_v, _ = self.pivot(t_now)
        com = np.mean([(c.a + c.b) / 2 for c in self.capsules[1:]], axis=0)
        vcom = np.mean([c.vel for c in self.capsules[1:]], axis=0)
        r = com - piv
        ell = np.linalg.norm(r)
        phi = np.arcsin(np.clip(r[:2] / ell, -1, 1))               # swing angles towards +x and +y
        dphi = (vcom[:2] - piv_v[:2]) / (ell * np.cos(phi) + 1e-9)
        out, state = [], np.concatenate([phi, dphi])
        rel = [(c.a - piv, c.b - piv, c.radius) for c in self.capsules]
        u0 = r / ell

        def acc(s, t):
            p_a = self.pivot(t)[2]
            return np.concatenate([s[2:], -(G / ell) * np.sin(s[:2]) - (p_a[:2] / ell) * np.cos(s[:2])])
        for i, t in enumerate(times):
            if i > 0:
                h = t - times[i - 1]
                k1 = acc(state, t - h)
                k2 = acc(state + h / 2 * k1, t - h / 2)
                k3 = acc(state + h / 2 * k2, t - h / 2)
                k4 = acc(state + h * k3, t)
                state = state + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            sx, sy = np.sin(state[0]), np.sin(state[1])
            u = np.array([sx, sy, -np.sqrt(max(1e-9, 1 - sx * sx - sy * sy))])
            Rm = _rot_between(u0, u)
            pv = self.pivot(t)[0]
            out.append([(pv + Rm @ a, pv + Rm @ b_, rr) for a, b_, rr in rel])
        return out


def _rot_between(u, v):
    """Smallest rotation matrix taking unit vector u to unit vector v."""
    w = np.cross(u, v)
    s, c = np.linalg.norm(w), float(np.dot(u, v))
    if s < 1e-9:
        return np.eye(3)
    k = w / s
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + s * K + (1 - c) * K @ K


# =====================================================================================================================
# Worker carrying a long pipe or lumber
# =====================================================================================================================
@dataclass
class Worker(MovingHazard):
    def _build(self, b, x, gz, rng, opts):
        p = self.params
        p.update(speed=float(rng.uniform(1.0, 1.4)), length=float(rng.uniform(3.0, 6.0)),
                 obj=str(rng.choice(["pipe", "lumber"])), carry=str(rng.choice(["hand", "shoulder"])),
                 path=str(rng.choice(["cross", "turn"])), side=int(rng.choice([-1, 1])),
                 delay=float(rng.uniform(-1.5, 1.5)), gz=gz, x=x)
        s = p["side"]
        if p["path"] == "cross":
            way = [(x, s * 4.5), (x, -s * 4.5)]
        else:
            # walks the same way as the robot beside the path (overtaking it), then turns to cross in front of it:
            # the front of the long object sweeps across the path ahead of the turn point. This keeps the hazard
            # avoidable: an object that swept back over a robot already inside its reach could only be avoided
            # by stepping back.
            way = [(x - 3.5, s * 2.2), (x, s * 2.2), (x, -s * 4.5)]
        p["way"] = [list(w) for w in way]
        self._plan_path(np.array(way, float), p["speed"])
        k = int(np.argmin(np.abs(self._xy[:, 1])))                 # when the worker is on the robot's path
        t_cross = self._times[k]
        self.trigger_x = x - ROBOT_V_NOMINAL * max(0.5, t_cross + p["delay"])
        # carry heights within the robot's height: hand carry 0.80-0.95 m (wrist height of men and women,
        # ANSUR II); shoulder carry 1.20-1.35 m (shoulder height of shorter workers: women 1.24-1.34 m)
        p["carry_z"] = float(rng.uniform(0.80, 0.95)) if p["carry"] == "hand" else float(rng.uniform(1.20, 1.35))
        p["obj_r"] = 0.045 if p["obj"] == "pipe" else 0.09
        dg, nm = b.display_group, self.name
        # three mocap bodies: upper body (with head, arms and the carried object), left leg, right leg
        up = b.wb.add_body(name=f"{nm}_upper", mocap=True, pos=[way[0][0], way[0][1], gz])
        legs = [b.wb.add_body(name=f"{nm}_leg{i}", mocap=True, pos=[way[0][0], way[0][1], gz]) for i in (0, 1)]

        def add(body, **kw):
            g = body.add_geom(group=dg, **kw)
            g.contype = g.conaffinity = 0
            self.contact_geoms.append(g)         # the worker and the carried object collide in contact mode
        vest, skin, pants = [0.98, 0.55, 0.05, 1], [0.85, 0.65, 0.5, 1], [0.12, 0.16, 0.3, 1]
        # body heights are for a 1.75 m worker (shoulder 1.42 m); a shoulder carry at 1.20-1.35 m is done by a
        # shorter worker, so the whole body is scaled down to put the shoulder under the object
        k = (p["carry_z"] - 0.03) / 1.42 if p["carry"] == "shoulder" else 1.0
        p["k"] = float(k)
        add(up, type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[0, 0, 1.0 * k, 0, 0, 1.38 * k], size=[0.17, 0, 0], rgba=vest)
        add(up, type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[0, -0.1, 0.93 * k, 0, 0.1, 0.93 * k], size=[0.12, 0, 0],
            rgba=pants)
        add(up, type=mujoco.mjtGeom.mjGEOM_SPHERE, pos=[0, 0, 1.6 * k], size=[0.11, 0, 0], rgba=skin)
        add(up, type=mujoco.mjtGeom.mjGEOM_ELLIPSOID, pos=[0, 0, 1.6 * k + 0.09], size=[0.14, 0.13, 0.07],
            rgba=[1.0, 1.0, 1.0, 1])                                                   # hard hat
        add(up, type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[0, 0, 1.45 * k, 0, 0, 1.52 * k], size=[0.05, 0, 0], rgba=skin)
        side_y = -0.24 if p["carry"] == "hand" else -0.19                              # the object is on the right
        sh = 1.4 * k                                                                    # shoulder joint height
        if p["carry"] == "hand":
            add(up, type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[0, side_y, sh, 0.05, side_y, p["carry_z"] + 0.03],
                size=[0.05, 0, 0], rgba=vest)
        else:
            add(up, type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                fromto=[0, side_y - 0.05, sh - 0.02, 0.3, side_y + 0.02, p["carry_z"] + 0.05], size=[0.05, 0, 0], rgba=vest)
        add(up, type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[0, 0.24, sh, 0.0, 0.26, 0.95 * k], size=[0.05, 0, 0],
            rgba=vest)
        L = p["length"]
        oy = side_y if p["carry"] == "hand" else side_y + 0.02
        a_loc, b_loc = [-L / 2 + 0.3, oy, p["carry_z"]], [L / 2 + 0.3, oy, p["carry_z"]]
        if p["obj"] == "pipe":
            add(up, type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=a_loc + b_loc, size=[0.045, 0, 0], material="steel")
        else:
            add(up, type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0.3, oy, p["carry_z"]], size=[L / 2, 0.025, 0.09],
                material="timber")
        for i, leg in enumerate(legs):          # leg bodies sit at the hip (0.9 m x k) and swing about it
            add(leg, type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[0, 0, 0, 0, 0, -0.8 * k], size=[0.075, 0, 0], rgba=pants)
            add(leg, type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0.06, 0, -0.9 * k + 0.05], size=[0.13, 0.055, 0.05],
                rgba=[0.1, 0.08, 0.06, 1])
        self._loc = [(np.array(a_loc), np.array(b_loc), p["obj_r"] + 0.02),                 # carried object
                     (np.array([0, 0, 0.95 * k]), np.array([0, 0, 1.45 * k]), 0.24),       # body
                     (np.array([0, 0, 1.6 * k]), np.array([0, 0, 1.6 * k + 0.08]), 0.15)]  # head + hat
        self.capsules = [Capsule(np.zeros(3), np.zeros(3), r) for _, _, r in self._loc]

    def _plan_path(self, way, v, dt=0.02, turn_rate=np.deg2rad(110)):
        """Time-parametrized walk along the waypoints at speed v; the heading turns at most turn_rate, so at a corner
        the body (and the long object) sweeps round. Precomputed, so model-based prediction knows the motion exactly."""
        seg_d = [way[i + 1] - way[i] for i in range(len(way) - 1)]
        pts, heads, times = [], [], []
        pos, i = way[0].copy(), 0
        head = np.arctan2(seg_d[0][1], seg_d[0][0])
        t = 0.0
        pause = 0.0
        while True:
            target = way[i + 1]
            want = np.arctan2(*(target - pos)[::-1]) if np.linalg.norm(target - pos) > 1e-6 else head
            err = (want - head + np.pi) % (2 * np.pi) - np.pi
            head += np.clip(err, -turn_rate * dt, turn_rate * dt)
            step = v * dt * max(0.0, np.cos(err)) if abs(err) > np.deg2rad(20) else v * dt
            d = target - pos
            if np.linalg.norm(d) <= step:
                pos = target.copy()
                if i + 1 < len(way) - 1:
                    i += 1
                else:
                    pause += dt
            else:
                pos = pos + d / np.linalg.norm(d) * step
            pts.append(pos.copy())
            heads.append(head)
            times.append(t)
            t += dt
            if pause > 3.0:
                break
        self._xy, self._head, self._times = np.array(pts), np.array(heads), np.array(times)
        dist = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(self._xy, axis=0), axis=1))])
        self._dist = dist

    def pose(self, t):
        """(x, y, heading, distance walked) at absolute time t."""
        if self.t0 is None or t <= self.t0:
            k = 0
        else:
            k = min(len(self._times) - 1, int((t - self.t0) / 0.02))
        return self._xy[k][0], self._xy[k][1], self._head[k], self._dist[k]

    def bind(self, model):
        nm = self.name
        self.mids = [model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{nm}_{part}")]
                     for part in ("upper", "leg0", "leg1")]

    def _reset(self, model, data):
        self._drive(model, data, 0.0)
        mujoco.mj_kinematics(model, data)

    def _drive(self, model, data, t):
        x, y, h, dist = self.pose(t)
        gz = self.params["gz"]
        bob = 0.025 * abs(np.sin(np.pi * dist / 0.7))
        data.mocap_pos[self.mids[0]] = [x, y, gz + bob]
        data.mocap_quat[self.mids[0]] = _quat_z(h)
        swing = np.deg2rad(25) * np.sin(np.pi * dist / 0.7)
        for k, sgn in ((1, 1), (2, -1)):
            off = np.array([-np.sin(h), np.cos(h)]) * (0.1 if k == 1 else -0.1)
            data.mocap_pos[self.mids[k]] = [x + off[0], y + off[1], gz + 0.9 * self.params.get("k", 1.0) + bob]
            q = np.zeros(4)
            mujoco.mju_mulQuat(q, np.array(_quat_z(h)), np.array([np.cos(sgn * swing / 2), 0, np.sin(sgn * swing / 2), 0]))
            data.mocap_quat[self.mids[k]] = q

    def _capsules_at(self, x, y, h, gz):
        R = np.array([[np.cos(h), -np.sin(h), 0], [np.sin(h), np.cos(h), 0], [0, 0, 1.0]])
        o = np.array([x, y, gz])
        return [(o + R @ a, o + R @ b_, r) for a, b_, r in self._loc]

    def _update_capsules(self, model, data, t):
        x, y, h, _ = self.pose(t)
        for c, (a, b_, r) in zip(self.capsules, self._capsules_at(x, y, h, self.params["gz"])):
            c.a, c.b = a, b_

    def _model_capsules(self, times):
        out = []
        for t in times:
            x, y, h, _ = self.pose(t)
            out.append(self._capsules_at(x, y, h, self.params["gz"]))
        return out


# =====================================================================================================================
# Excavator arm swing (mini excavator slewing its arm across the walkway)
# =====================================================================================================================
ARM_GEOM = dict(house_h=0.55, boom_x=0.35, boom_z=0.45, L1=2.4, L2=1.5, bucket=0.45)


@dataclass
class ExcavatorArm(MovingHazard):
    def _build(self, b, x, gz, rng, opts):
        p = self.params
        A = ARM_GEOM
        p.update(side=int(opts.get("side", rng.choice([-1, 1]))), h_bucket=float(rng.uniform(0.75, 1.2)),
                 reach=float(rng.uniform(3.7, 4.2)), w_slew=float(np.deg2rad(rng.uniform(25, 45))),
                 hold=float(rng.uniform(0.8, 2.0)), park=float(opts.get("park", rng.choice([-1, 1]))),
                 delay=float(rng.uniform(-1.5, 1.5)), gz=gz, x=x)
        s = p["side"]
        p["base"] = [x, s * 3.4, gz]
        p["psi0"] = 0.0 if p["park"] > 0 else np.pi                  # parked along +x or -x
        p["psi1"] = -s * np.pi / 2                                    # pointing across the walkway
        # boom and stick angles that put the bucket tip at (reach, h_bucket) in the arm plane (2-link IK)
        px, pz = p["reach"] - A["boom_x"], p["h_bucket"] + A["bucket"] - (A["house_h"] + A["boom_z"])
        D = np.clip((px * px + pz * pz - A["L1"] ** 2 - A["L2"] ** 2) / (2 * A["L1"] * A["L2"]), -1, 1)
        q2 = -np.arccos(D)                                            # elbow down: stick folds downwards
        q1 = np.arctan2(pz, px) - np.arctan2(A["L2"] * np.sin(q2), A["L1"] + A["L2"] * np.cos(q2))
        p["q_boom"], p["q_stick"] = float(q1), float(q2)
        p["q_bucket"] = float(-np.pi / 2 - q1 - q2)                   # bucket hangs down
        dpsi = abs((p["psi1"] - p["psi0"] + np.pi) % (2 * np.pi) - np.pi)
        p["T_slew"] = dpsi / p["w_slew"] * 1.5                        # smooth (cosine) profile
        # start so that the arm is over the walkway when the robot gets there
        self.trigger_x = x - ROBOT_V_NOMINAL * max(0.5, 0.7 * p["T_slew"] + p["delay"])
        dg, nm = b.display_group, self.name
        base = b.wb.add_body(name=f"{nm}_base", pos=p["base"], quat=_quat_z(0))

        def add(body, **kw):
            g = body.add_geom(group=dg, **kw)
            g.contype = g.conaffinity = 0
            return g
        dark = [0.15, 0.15, 0.15, 1]
        for sy in (-1, 1):
            add(base, type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0, sy * 0.55, 0.2], size=[0.85, 0.15, 0.2], rgba=dark)
        add(base, type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0, 0, 0.35], size=[0.5, 0.45, 0.12], rgba=dark)
        yel = [0.95, 0.7, 0.05, 1]
        house = base.add_body(name=f"{nm}_house", pos=[0, 0, A["house_h"]], gravcomp=1.0)
        house.add_joint(name=f"{nm}_slew", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 0, 1], damping=4000,
                        armature=50)
        add(house, type=mujoco.mjtGeom.mjGEOM_BOX, pos=[-0.15, 0, 0.3], size=[0.75, 0.62, 0.3], rgba=yel, mass=1500)
        add(house, type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0.15, 0.32, 0.95], size=[0.38, 0.3, 0.38],
            rgba=[0.2, 0.25, 0.3, 0.6], mass=10)                                                   # cab
        add(house, type=mujoco.mjtGeom.mjGEOM_BOX, pos=[-0.82, 0, 0.35], size=[0.12, 0.6, 0.25], rgba=dark, mass=300)
        boom = house.add_body(name=f"{nm}_boom", pos=[A["boom_x"], 0, A["boom_z"]], gravcomp=1.0)
        boom.add_joint(name=f"{nm}_jb", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, -1, 0], damping=2000, armature=20)
        self.contact_geoms.append(add(boom, type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[0, 0, 0, A["L1"], 0, 0],
                                      size=[0.11, 0, 0], rgba=yel, mass=180))
        stick = boom.add_body(name=f"{nm}_stick", pos=[A["L1"], 0, 0], gravcomp=1.0)
        stick.add_joint(name=f"{nm}_js", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, -1, 0], damping=800, armature=8)
        self.contact_geoms.append(add(stick, type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[0, 0, 0, A["L2"], 0, 0],
                                      size=[0.08, 0, 0], rgba=yel, mass=90))
        bucket = stick.add_body(name=f"{nm}_bucket", pos=[A["L2"], 0, 0], gravcomp=1.0)
        bucket.add_joint(name=f"{nm}_jk", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, -1, 0], damping=200, armature=2)
        self.contact_geoms.append(add(bucket, type=mujoco.mjtGeom.mjGEOM_BOX, pos=[A["bucket"] / 2, 0, 0],
                                      size=[A["bucket"] / 2, 0.3, 0.16], rgba=dark, mass=60))
        for jn, kp in (("slew", 4e5), ("jb", 1.5e5), ("js", 6e4), ("jk", 1e4)):
            b.spec.add_actuator(name=f"{nm}_{jn}_act", target=f"{nm}_{jn}", trntype=mujoco.mjtTrn.mjTRN_JOINT,
                                gaintype=mujoco.mjtGain.mjGAIN_FIXED, biastype=mujoco.mjtBias.mjBIAS_AFFINE,
                                gainprm=[kp] + [0] * 9, biasprm=[0, -kp] + [0] * 8)
        self.capsules = [Capsule(np.zeros(3), np.zeros(3), r) for r in (0.16, 0.13, 0.3)]

    def q_ref(self, t):
        """Scheduled joint targets (slew, boom, stick, bucket) at absolute time t."""
        p = self.params
        psi0, psi1 = p["psi0"], p["psi1"]
        dpsi = (psi1 - psi0 + np.pi) % (2 * np.pi) - np.pi
        if self.t0 is None:
            f = 0.0
        else:
            tau = t - self.t0
            T, H = p["T_slew"], p["hold"]
            if tau < T:
                f = 0.5 - 0.5 * np.cos(np.pi * tau / T)
            elif tau < T + H:
                f = 1.0
            elif tau < 2 * T + H:
                f = 0.5 + 0.5 * np.cos(np.pi * (tau - T - H) / T)
            else:
                f = 0.0
        return np.array([psi0 + f * dpsi, p["q_boom"], p["q_stick"], p["q_bucket"]])

    def bind(self, model):
        nm = self.name
        self.jq = [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{nm}_{j}")]
                   for j in ("slew", "jb", "js", "jk")]
        self.jv = [model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{nm}_{j}")]
                   for j in ("slew", "jb", "js", "jk")]
        self.act = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{nm}_{j}_act")
                    for j in ("slew", "jb", "js", "jk")]
        self.bids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{nm}_{b}") for b in ("boom", "stick", "bucket")]

    def _reset(self, model, data):
        q = self.q_ref(0.0)
        for a, v, qq, act in zip(self.jq, self.jv, q, self.act):
            data.qpos[a], data.qvel[v], data.ctrl[act] = qq, 0.0, qq
        mujoco.mj_kinematics(model, data)

    def _drive(self, model, data, t):
        for act, qq in zip(self.act, self.q_ref(t)):
            data.ctrl[act] = qq

    def _fk(self, q):
        """Capsules (boom, stick, bucket) for joint angles q = (slew, boom, stick, bucket); same geometry as built."""
        p, A = self.params, ARM_GEOM
        psi, q1, q2, q3 = q
        base = np.array(p["base"], float) + [0, 0, A["house_h"]]
        d = np.array([np.cos(psi), np.sin(psi), 0.0])
        z = np.array([0, 0, 1.0])

        def pt(r, h):
            return base + r * d + h * z
        r0, h0 = A["boom_x"], A["boom_z"]
        r1, h1 = r0 + A["L1"] * np.cos(q1), h0 + A["L1"] * np.sin(q1)
        r2, h2 = r1 + A["L2"] * np.cos(q1 + q2), h1 + A["L2"] * np.sin(q1 + q2)
        r3, h3 = r2 + A["bucket"] * np.cos(q1 + q2 + q3), h2 + A["bucket"] * np.sin(q1 + q2 + q3)
        return [(pt(r0, h0), pt(r1, h1), 0.16), (pt(r1, h1), pt(r2, h2), 0.13), (pt(r2, h2), pt(r3, h3), 0.3)]

    def _update_capsules(self, model, data, t):
        q = [data.qpos[a] for a in self.jq]
        for c, (a, b_, r) in zip(self.capsules, self._fk(q)):
            c.a, c.b = a, b_

    def _model_capsules(self, times):
        return [self._fk(self.q_ref(t)) for t in times]


# =====================================================================================================================
# Falling object (tool or short pipe dropped from height)
# =====================================================================================================================
@dataclass
class FallingObject(MovingHazard):
    def _build(self, b, x, gz, rng, opts):
        p = self.params
        p.update(obj=str(rng.choice(["hammer", "pipe"])), y=float(rng.uniform(-0.5, 0.5)),
                 dx=float(rng.uniform(0.05, 0.3)), delay=float(rng.uniform(-0.6, 0.6)), gz=gz, x=x,
                 z_rel=float(opts.get("release_z", gz + float(rng.uniform(3.0, 6.0)))),
                 yaw=float(rng.uniform(0, np.pi)))
        p["h"] = p["z_rel"] - gz
        p["t_fall"] = float(np.sqrt(2 * p["h"] / G))
        p["land"] = [x + p["dx"], p["y"]]
        # release so that it lands where the robot will be, early or late by `delay` seconds
        self.trigger_x = x + p["dx"] - ROBOT_V_NOMINAL * max(0.2, p["t_fall"] + p["delay"])
        dg, nm = b.display_group, self.name
        body = b.wb.add_body(name=f"{nm}_obj", pos=[p["land"][0], p["y"], p["z_rel"]], quat=_quat_z(p["yaw"]))
        body.add_freejoint(name=f"{nm}_free")
        if p["obj"] == "hammer":
            gs = [body.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[-0.17, 0, 0, 0.15, 0, 0], size=[0.016, 0, 0],
                                rgba=[0.55, 0.35, 0.15, 1], mass=0.4, group=dg),
                  body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0.17, 0, 0], size=[0.03, 0.06, 0.025],
                                material="steel", mass=1.1, group=dg)]
            self._loc = [(np.array([-0.17, 0, 0]), np.array([0.17, 0, 0]), 0.07)]
        else:
            gs = [body.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[-0.3, 0, 0, 0.3, 0, 0], size=[0.045, 0, 0],
                                material="steel", mass=3.0, group=dg)]
            self._loc = [(np.array([-0.3, 0, 0]), np.array([0.3, 0, 0]), 0.06)]
        for g in gs:
            g.contype, g.conaffinity, g.condim = 2, 0, 3        # lands on terrain; touches the robot only in contact mode
        self.contact_geoms = list(gs)
        self.capsules = [Capsule(np.zeros(3), np.zeros(3), r) for _, _, r in self._loc]

    def bind(self, model):
        nm = self.name
        self.bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{nm}_obj")
        j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{nm}_free")
        self.qadr, self.vadr = model.jnt_qposadr[j], model.jnt_dofadr[j]
        self.hold = model.qpos0[self.qadr:self.qadr + 7].copy()      # the start pose (on the slab edge)

    def _reset(self, model, data):
        self.released = self.parked = False
        self.t_land = None
        data.qpos[self.qadr:self.qadr + 7] = self.hold
        data.qvel[self.vadr:self.vadr + 6] = 0.0
        mujoco.mj_kinematics(model, data)

    def _drive(self, model, data, t):
        p = self.params
        if self.t0 is None:
            # held at the slab edge until released (put back every control step; between steps it sags < 2 mm)
            data.qpos[self.qadr:self.qadr + 7] = self.hold
            data.qvel[self.vadr:self.vadr + 6] = 0.0
            return
        if not self.released:
            self.released = True
        if self.released and not self.parked:
            z = data.xpos[self.bid][2]
            if self.t_land is None and t - self.t0 > 0.5 * p["t_fall"] and z < p["gz"] + 0.15:
                self.t_land = t
            if self.t_land is not None and t - self.t_land > 1.0:
                # it is a struck-by hazard, not a tripping hazard: put it down off the path
                data.qpos[self.qadr:self.qadr + 3] = [p["land"][0], np.sign(p["y"] or 1) * 5.0, p["gz"] + 0.05]
                data.qvel[self.vadr:self.vadr + 6] = 0.0
                self.parked = True
                self._jumped = True

    def _update_capsules(self, model, data, t):
        R, o = data.xmat[self.bid].reshape(3, 3), data.xpos[self.bid]
        for c, (a, b_, r) in zip(self.capsules, self._loc):
            c.a, c.b = o + R @ a, o + R @ b_

    def _model_capsules(self, times):
        """Model-based prediction: free fall from the current state (once released) down to the floor."""
        p = self.params
        cur = [(c.a.copy(), c.b.copy(), c.radius) for c in self.capsules]
        if not getattr(self, "released", False) or self.parked:
            return [cur for _ in times]
        v = np.mean([c.vel for c in self.capsules], axis=0)
        out = []
        for t in times:
            tau = t - times[0]
            d = v * tau + np.array([0, 0, -0.5 * G * tau * tau])
            lo = min(cur[0][0][2], cur[0][1][2])
            if lo + d[2] < p["gz"]:
                d[2] = p["gz"] - lo
            out.append([(a + d, b_ + d, r) for a, b_, r in cur])
        return out


KIND_CLASS = {"crane": (CraneLoad, "swinging crane load"), "worker": (Worker, "worker carrying a long object"),
              "arm": (ExcavatorArm, "excavator arm swing"), "falling": (FallingObject, "falling object")}


def build_moving(b, kind, x, ground_z, rng, index=0, **opts):
    """Add a moving hazard of `kind` at route position x (floor height ground_z) to SceneBuilder b."""
    cls, label = KIND_CLASS[kind]
    h = cls(kind=kind, label=label, x=x, capsules=[])
    h.name = f"mv{index}_{kind}"
    h._build(b, x, ground_z, rng, opts)
    for c in h.capsules:
        c.owner = h
        c.ground = ground_z
    return h


# =====================================================================================================================
# pred="noisy": estimate the motion from noisy observed positions
# =====================================================================================================================
class NoisyPredictor:
    """What an avoidance policy sees with pred="noisy": each hazard's capsules observed with Gaussian position noise
    (sigma, one offset per hazard per step), the velocity from finite differences over a short window, and the future
    from constant-velocity extrapolation (falling objects: plus gravity; the crane load: a pendulum fitted to the
    observed load and trolley motion)."""

    def __init__(self, hazard, sigma=0.03, window=0.3, rng=None, delay=0.0):
        self.h = hazard
        self.sigma = sigma
        self.window = window
        self.rng = rng or np.random.default_rng(0)
        self.hist = []
        # pred_delay: each observation shows the hazard as it was `delay` s ago, stamped as if it were now
        # (the estimate is not told about the delay). truth: (t, true capsules) recorded every control step.
        self.delay = float(delay)
        self.truth = []

    def record(self, t):
        """pred_delay: keep the true capsules of every control step (called by HazardField.update)."""
        self.truth.append((t, [(c.a.copy(), c.b.copy(), c.radius) for c in self.h.capsules]))
        while len(self.truth) > 1 and self.truth[1][0] <= t - self.delay - 1e-9:
            self.truth.pop(0)

    def observe(self, t):
        off = self.rng.normal(0.0, self.sigma, 3)
        if self.delay > 0 and self.truth:
            late = [caps for tt, caps in self.truth if tt <= t - self.delay + 1e-9]
            src = late[-1] if late else self.truth[0][1]
            obs = [((a + off).copy(), (b_ + off).copy(), r) for a, b_, r in src]
        else:
            obs = [((c.a + off).copy(), (c.b + off).copy(), c.radius) for c in self.h.capsules]
        self.hist.append((t, obs))
        while self.hist and self.hist[0][0] < t - self.window - 1e-9:
            self.hist.pop(0)
        return obs

    def estimate(self):
        """(current capsules, velocity) from the observation window: a least-squares line through the centres."""
        ts = np.array([t for t, _ in self.hist])
        if len(ts) < 2:
            t, obs = self.hist[-1]
            return obs, [np.zeros(3) for _ in obs]
        cur, vel = [], []
        for k in range(len(self.hist[-1][1])):
            mids = np.array([(o[k][0] + o[k][1]) / 2 for _, o in self.hist])
            A = np.stack([ts - ts[-1], np.ones_like(ts)], 1)
            coef, *_ = np.linalg.lstsq(A, mids, rcond=None)
            v, mid_now = coef[0], coef[1]
            a, b_, r = self.hist[-1][1][k]
            shift = mid_now - (a + b_) / 2
            cur.append((a + shift, b_ + shift, r))
            vel.append(v)
        return cur, vel

    def predict(self, t_future):
        cur, vel = self.estimate()
        tau = t_future - self.hist[-1][0]
        out = []
        for (a, b_, r), v in zip(cur, vel):
            d = v * tau
            if isinstance(self.h, FallingObject) and getattr(self.h, "released", False) and not self.h.parked:
                d = d + np.array([0, 0, -0.5 * G * tau * tau])
                lo = min(a[2], b_[2]) - r
                if lo + d[2] < self.h.params["gz"]:          # it stops on the floor
                    d[2] = self.h.params["gz"] - lo
            out.append((a + d, b_ + d, r))
        if isinstance(self.h, CraneLoad) and len(self.hist) >= 3:
            out = self._pendulum(cur, vel, tau)
        return out

    def _pendulum(self, cur, vel, tau):
        """Pendulum fitted to the observations: pivot = observed rope top, length = observed rope length; swing
        angles and rates from the observed load; the pivot keeps its observed velocity."""
        rope_top, rope_v = cur[0][0], vel[0]
        loads = cur[1:]
        com = np.mean([(a + b_) / 2 for a, b_, _ in loads], axis=0)
        vcom = np.mean(vel[1:], axis=0)
        r = com - rope_top
        ell = max(0.5, float(np.linalg.norm(r)))
        phi = np.arcsin(np.clip(r[:2] / ell, -1, 1))
        dphi = (vcom[:2] - rope_v[:2]) / (ell * np.cos(phi) + 1e-9)
        s = np.concatenate([phi, dphi])
        n = max(1, int(abs(tau) / 0.02))
        h = tau / n
        for _ in range(n):
            def f(x):
                return np.concatenate([x[2:], -(G / ell) * np.sin(x[:2])])
            k1 = f(s)
            k2 = f(s + h / 2 * k1)
            k3 = f(s + h / 2 * k2)
            k4 = f(s + h * k3)
            s = s + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        sx, sy = np.sin(s[0]), np.sin(s[1])
        u = np.array([sx, sy, -np.sqrt(max(1e-9, 1 - sx * sx - sy * sy))])
        R = _rot_between(r / ell, u)
        pv = rope_top + rope_v * tau
        return [(pv + R @ (a - rope_top), pv + R @ (b_ - rope_top), rr) for a, b_, rr in cur]
