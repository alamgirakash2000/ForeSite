"""ForeSite's posture layer: the look-ahead posture planner and the SPARK safety filter.

The layer controls three commands that the walking policy RPL accepts: waist yaw, waist pitch and pelvis height
(plus a waist roll that RPL keeps at zero). The arms hold the box and the legs are left to the walking policy.

State   x = [yaw_cmd, roll_cmd, pitch_cmd, height_cmd]
Control u = x_dot (first-order integrator, SPARK's "dynamic_1" convention: f = 0, g = I)

Safety index, one per pair of body sphere and hazard capsule, a predictive version of SPARK's
FirstOrderCollisionSafetyIndex:
    phi = d_min - gap(p_i, o*_j),   o*_j = capsule position at the predicted time of closest approach
                                           (within a horizon T)
    phi_dot = Lf + Lg u,  Lg = -n^T J_i,  Lf = n . d(o*)/dt
J_i is the MuJoCo Jacobian of sphere i with respect to the three waist joints, plus [0, 0, 1] for the height.
SPARK's own first-order index uses Lf = 0 (fixed obstacles); the predicted closest-approach point keeps Lf = 0 while
the hazard comes closer and adds its velocity once it is inside or past the horizon.
"""
import time
from enum import IntEnum
from pathlib import Path

import mujoco
import numpy as np

from testbed.robot import CONTROL_DT, NOMINAL_HEIGHT, BodySpheres, seg_seg
from .spark import BaseSafetyIndex, BasicControlBarrierFunction, BasicSafeSetAlgorithm, RelaxedSafeSetAlgorithm


# Per command [waist yaw, waist roll, waist pitch, pelvis height]:
# POLICY_LAG: response time (s) of RPL to a new command while walking with the box (twist t90 about 0.3 s,
#   squat 0.4 to 0.5 s, full forward bend 0.75 to 1.0 s).
# COMMAND_LIMITS: RPL was trained with the waist roll fixed at 0 and pelvis heights of 0.45 to 0.75 m. Forward bend
#   commands up to 0.4 rad never fell in 120 walking trials with the box (0.6 rad fell in 9, 0.8 rad in 17).
# PLAN_HORIZON: s over which a posture is scored for the whole pass of a hazard; TRIGGER_HORIZON: s ahead at which
#   a move starts (the slowest move, a full bend, takes about 1 s).
# GUARD: pelvis tilt (rad) beyond normal walking that pauses all posture changes.
POLICY_LAG = np.array([0.3, 0.3, 0.8, 0.6])
PLAN_HORIZON = 3.2
TRIGGER_HORIZON = 1.2
GUARD = dict(roll=0.25, pitch=0.45)
COMMAND_LIMITS = (np.array([-1.0, 0.0, -0.2, 0.45]), np.array([1.0, 0.0, 0.4, 0.75]))


class WaistHeightConfig:
    """Minimal SPARK-style robot config for the 4 commanded DoFs."""

    class DoFs(IntEnum):
        TorsoYaw = 0
        TorsoRoll = 1
        TorsoPitch = 2
        LinearZ = 3

    class Control(IntEnum):
        vTorsoYaw = 0
        vTorsoRoll = 1
        vTorsoPitch = 2
        vLinearZ = 3

    # Rate limits on the commands. Faster switching between large postures (e.g. deep bend + squat
    # straight into a twist + lean) can tip the robot over.
    ControlLimit = {Control.vTorsoYaw: 1.6, Control.vTorsoRoll: 1.2, Control.vTorsoPitch: 1.2, Control.vLinearZ: 0.5}
    num_state = 4
    dynamics_order = 1

    @staticmethod
    def dynamics_f(x):
        return np.zeros((4, 1))

    @staticmethod
    def dynamics_g(x):
        return np.eye(4)


class WaistHeightKinematics(BodySpheres):
    """Body-sphere positions and their Jacobians with respect to the posture commands."""

    def __init__(self, model):
        super().__init__(model)
        self.robot_cfg = WaistHeightConfig
        self.torso = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        self.pelvis = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.waist_dofs = [model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)]
                           for j in ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")]
        self.dodge_idx = [i for i, s in enumerate(self.spheres) if s["dodge"]]
        self._jacp = np.zeros((3, model.nv))

    def jacobian(self, data, point, body=None):
        """3x4: velocity of a point per unit command rate. Points on the upper body (torso, arms,
        box) move with the three waist joints and the height; the pelvis only with the height."""
        J = np.zeros((3, 4))
        J[2, 3] = 1.0
        if body == self.pelvis:
            return J
        mujoco.mj_jac(self.model, data, self._jacp, None, point, self.torso)
        J[:, :3] = self._jacp[:, self.waist_dofs]
        return J


class PredictiveCollisionIndex(BaseSafetyIndex):
    def __init__(self, kin: WaistHeightKinematics, d_min=0.10, horizon=1.0, limits=None):
        super().__init__(kin)
        self.kin = kin
        self.lo, self.hi = limits if limits is not None else COMMAND_LIMITS
        self.d_min = d_min
        self.horizon = horizon
        self.num_constraint = 0
        self.phi_mask = np.zeros(0, bool)
        self.environment_point_indices = None  # SPARK attribute (nearest-point subsampling, unused here)

    def _escape_direction(self, x, J, v_rel, diff):
        """Pick, once per obstacle, the direction (perpendicular to its path) in which the
        threatened sphere can be moved furthest within the command ranges: duck, lean,
        bend or twist. Committing to it avoids dithering when the obstacle is aimed dead-centre."""
        vhat = v_rel / (np.linalg.norm(v_rel) + 1e-9)
        P = np.eye(3) - np.outer(vhat, vhat)
        up = self.hi - x
        dn = x - self.lo
        dnorm = np.linalg.norm(diff)
        best, best_score = None, -1.0
        for k in range(4):
            for sign, room in ((1.0, up[k]), (-1.0, dn[k])):
                d = P @ (J[:, k] * sign * room)
                mag = np.linalg.norm(d)
                if mag < 1e-6:
                    continue
                score = mag
                if dnorm > 0.03:  # prefer continuing the way the obstacle would already miss
                    score *= 1.0 + 0.5 * (d @ diff) / (mag * dnorm)
                if score > best_score:
                    best, best_score = d / mag, score
        return best if best is not None else P @ np.array([0.0, 0.0, -1.0])

    def phi(self, x, task_info):
        """Obstacles are capsules (segment a-b, radius) moving with velocity vel (0 for static
        hazards). For robot sphere p the relative path over the horizon is the segment
        p -> p - v_rel T; its closest point to the obstacle segment gives the predicted gap."""
        data, obstacles, v_robot = task_info["data"], task_info["obstacles"], task_info["robot_velocity"]
        centers = self.kin.centers(data)
        idx = self.kin.dodge_idx
        jacs = {i: self.kin.jacobian(data, centers[i], self.kin.spheres[i]["body"]) for i in idx}
        P0 = centers[idx]
        radii = self.kin.radii[idx]
        pairs = []
        for ob in obstacles:
            v_rel = ob.vel - v_robot
            c1, c2, sfrac = seg_seg(P0, P0 - v_rel * self.horizon, ob.a[None], ob.b[None])
            diff = c1 - c2
            gaps = np.linalg.norm(diff, axis=1) - radii - ob.radius
            for k, i in enumerate(idx):
                pairs.append((ob, i, v_rel, sfrac[k], diff[k], gaps[k]))
            k = int(np.argmin(gaps))
            target_pts = task_info.get("target_points")
            if target_pts is not None:
                # follow the planner: escape the way its target posture moves the threatened part
                vhat = v_rel / (np.linalg.norm(v_rel) + 1e-9)
                d = target_pts[idx[k]] - P0[k]
                d = d - (d @ vhat) * vhat
                if np.linalg.norm(d) > 0.02:
                    ob.escape = d / np.linalg.norm(d)
            # otherwise commit to an escape direction the first time this obstacle becomes a threat
            if getattr(ob, "escape", None) is None and self.d_min - gaps[k] > -0.05:
                ob.escape = self._escape_direction(x, jacs[idx[k]], v_rel, diff[k])
        rows_phi, rows_Lg, rows_Lf, rows_phidot = [], [], [], []
        for ob, i, v_rel, sfrac, diff, gap in pairs:
            esc = getattr(ob, "escape", None)
            push = diff + (0.10 * esc if esc is not None else 0.0)
            n = push / (np.linalg.norm(push) + 1e-9)
            o_dot = np.zeros(3) if 0.0 < sfrac < 1.0 else v_rel
            rows_phi.append(self.d_min - gap)
            rows_Lg.append(-n @ jacs[i])
            rows_Lf.append(n @ o_dot)
            rows_phidot.append(n @ v_rel)
        m = len(rows_phi)
        self.num_constraint = m
        self.phi_mask = np.ones(m, bool)
        self.env_collision_mask = self.phi_mask  # read by SPARK's relaxed SSA for its info dict
        if m == 0:
            return np.zeros(0), np.zeros((0, 4)), np.zeros((0, 1)), np.zeros(0), np.zeros(0)
        phi = np.array(rows_phi)
        return phi, np.array(rows_Lg), np.array(rows_Lf).reshape(-1, 1), phi.copy(), np.array(rows_phidot)

    def decode_constraint_info(self, values, name):
        return {}


def _rot(yaw, roll, pitch):
    cy, sy, cr, sr, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    return Rz @ Rx @ Ry


DEFAULT_MAP = Path(__file__).resolve().parent / "data" / "posture_map_rpl.npz"


def _grid(yaws, rolls, pitches, heights):
    return np.array(np.meshgrid(yaws, rolls, pitches, heights, indexing="ij")).reshape(4, -1).T


# The 80 postures of the posture map: waist yaw x roll x pitch x pelvis height.
GRID = _grid([-1.0, -0.5, 0.0, 0.5, 1.0], [0.0], [-0.2, 0.0, 0.2, 0.4], [0.45, 0.55, 0.65, 0.75])
# Cost of moving away from upright, per command: each command is divided by its usable range, so a full twist, a full
# bend and a full squat cost the same and the planner picks whichever clears the hazard best.
DEV_SCALE = np.array([1.0, 0.5, 0.4, 0.3])


class PosturePlanner:
    """Look-ahead choice of an evasive target posture for the 4 commands.

    Candidates are a grid over (torso yaw, roll, pitch, height). Where each collision sphere
    ends up for each candidate comes from the posture map (foresite/data/posture_map_rpl.npz),
    measured by running RPL in that posture while walking with the box
    (`python -m foresite.experiments.posture_map`); postures in which the robot fell are never
    chosen. Without the map, a rigid rotation about the waist joint is used instead. For each
    candidate the clearance to every obstacle's predicted path is computed (current posture
    until the candidate is reached, the candidate afterwards); the
    best clearance, traded off against deviation from upright, becomes the reference that
    the SPARK safety filter then tracks.
    """

    RATE = np.array([1.6, 1.2, 1.2, 0.5])     # = WaistHeightConfig.ControlLimit

    def __init__(self, kin: WaistHeightKinematics, horizon=2.0, margin=0.12, deviation_cost=0.05,
                 use_map=True, drop_lean_back_squat=True, trigger_horizon=None, map_path=None):
        self.LAG = POLICY_LAG
        self.SCALE = DEV_SCALE
        self.kin = kin
        self.horizon, self.margin, self.deviation_cost = horizon, margin, deviation_cost
        # look-ahead used to decide WHEN to start a dodge (the chosen posture is still scored over the whole pass)
        if trigger_horizon is None:
            trigger_horizon = TRIGGER_HORIZON
        self.trigger_horizon = trigger_horizon
        self.GRID = GRID
        self.candidates = self.GRID.copy()
        self.pelvis = mujoco.mj_name2id(kin.model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.pivot_jnt = mujoco.mj_name2id(kin.model, mujoco.mjtObj.mjOBJ_JOINT, "waist_yaw_joint")
        self.upper = np.array([s["body"] != self.pelvis for s in kin.spheres])
        self.map = None
        map_path = Path(map_path) if map_path else DEFAULT_MAP
        if use_map and map_path.exists():
            m = np.load(map_path)
            if (m["mean"].shape[1] == len(kin.spheres) and m["grid"].shape == self.GRID.shape
                    and np.allclose(m["grid"], self.GRID)):
                keep = ~m["unsafe"]
                self.candidates = self.GRID[keep]
                self.map = m["mean"][keep]          # (C, N, 3) heading frame, rel. pelvis xy / ground z
                self.pad = m["spread"][keep]        # (C, N) sway while walking
                # (C,) m/s sideways drift while holding the posture (RPL walks diagonally when twisted)
                self.drift = m["drift"][keep] if "drift" in m.files else np.zeros(len(self.candidates))
        # Never lean back while squatting: in some tests RPL stalled in these postures. The posture map does not
        # flag them, but nothing needs them: overhead hazards are cleared by squatting upright or bending
        # forward. Leaning back at full height stays allowed.
        ok = ~((self.candidates[:, 2] < -1e-6) & (self.candidates[:, 3] < self.candidates[:, 3].max() - 1e-6))
        if drop_lean_back_squat and not ok.all():
            self.candidates = self.candidates[ok]
            if self.map is not None:
                self.map, self.pad, self.drift = self.map[ok], self.pad[ok], self.drift[ok]
        if self.map is None:
            self.rots = np.array([_rot(*c[:3]) for c in self.candidates])
            self.drift = np.zeros(len(self.candidates))
        self.target = None
        self.allowed = None     # optional mask over candidates (gentler dodges on hard surfaces)

    def _heading(self, data):
        q = data.xquat[self.pelvis]
        yaw = np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
        return _rot(yaw, 0, 0)

    def _candidate_points(self, data, centers, x, ground_z):
        Rf = self._heading(data)
        if self.map is not None:
            p = data.xpos[self.pelvis]
            origin = np.array([p[0], p[1], ground_z])
            return origin + np.einsum("ij,cnj->cni", Rf, self.map), self.pad
        pivot = data.xanchor[self.pivot_jnt].copy()
        local = (centers - pivot) @ Rf
        local0 = local @ _rot(*x[:3])
        moved = np.einsum("cij,nj->cni", self.rots, local0)
        moved = np.where(self.upper[None, :, None], moved, local[None])
        pts = pivot + np.einsum("ij,cnj->cni", Rf, moved)
        pts[..., 2] += (self.candidates[:, 3] - x[3])[:, None]
        return pts, np.zeros(pts.shape[:2])

    def _pass_time(self, data, ob, v):
        """For a static obstacle the robot reaches within the horizon: time until it is fully behind
        the robot (whole body past it). Obstacles further ahead keep the normal horizon, so the next
        hazard down the walkway does not hold the robot in the current dodge."""
        speed = np.linalg.norm(v[:2])
        if speed < 0.05:
            return self.horizon
        p = data.xpos[self.pelvis]
        along = np.array([(ob.a[:2] - p[:2]) @ (-v[:2]), (ob.b[:2] - p[:2]) @ (-v[:2])]) / speed
        if (along.min() - ob.radius - 0.5) / speed > self.horizon:
            return self.horizon
        return float(np.clip((along.max() + ob.radius + 0.5) / speed, self.horizon, 8.0))

    LATERAL_T = 2.0   # s: sideways drift is extrapolated at most this long (it changes with steering)

    def _robot_disp(self, data, v_robot, t, x):
        """Predicted pelvis displacement (C, 3) after time t (scalar or per candidate): the along-heading
        velocity for the whole time; sideways, the current drift plus the change in drift the
        candidate posture causes (measured for the posture map), for at most LATERAL_T."""
        q = data.xquat[self.pelvis]
        yaw = np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
        h = np.array([np.cos(yaw), np.sin(yaw), 0.0])
        left = np.array([-h[1], h[0], 0.0])
        v = np.array([v_robot[0], v_robot[1], 0.0])
        v_long = max(0.0, float(v @ h))
        v_lat = float(v @ left) + self.drift - self.drift[self.nominal_index(x)]       # (C,)
        t = np.broadcast_to(np.asarray(t, float), v_lat.shape)
        return (v_long * t)[:, None] * h + (v_lat * np.minimum(t, self.LATERAL_T))[:, None] * left

    def clearance(self, data, x, obstacles, v_robot, ground_z=0.0, full_pass=False, horizon=None):
        """Predicted min clearance (m) to the given obstacles for every candidate posture: the body
        stays where it is until the candidate posture is reached (lag + rate limits), then holds it.
        Looks `horizon` seconds ahead, or, with full_pass, until each static obstacle is passed."""
        centers = self.kin.centers(data)
        pts, pad = self._candidate_points(data, centers, x, ground_z)                      # (C, N, 3)
        radii = self.kin.radii
        delta = np.abs(self.candidates - x)
        t_move = np.max((delta > 0.02) * self.LAG + delta / self.RATE, axis=1)
        clearance = np.full(len(self.candidates), np.inf)
        for ob in obstacles:
            v = ob.vel - v_robot
            static = not np.any(ob.vel)
            H = self.horizon if horizon is None else horizon
            T = self._pass_time(data, ob, v) if (full_pass and static) else H
            t_shift = np.minimum(t_move, T)
            # sphere positions relative to the obstacle when the posture is reached / at the end
            d_shift = (self._robot_disp(data, v_robot, t_shift, x) - ob.vel * t_shift[:, None])[:, None, :]
            d_end = (self._robot_disp(data, v_robot, T, x) - ob.vel * T)[:, None, :]
            a, b = ob.a[None, None], ob.b[None, None]
            g_ob = getattr(ob, "ground", None)
            if g_ob is not None:           # body heights relative to the floor under the hazard (ramps, stairs)
                pts_ob = pts + np.array([0.0, 0.0, g_ob - ground_z])
            else:
                pts_ob = pts
            # while moving into the posture the spheres travel from where they are now to the
            # candidate positions (relative to the obstacle): one straight segment per sphere
            start = np.broadcast_to(centers[None], pts.shape)
            c1, c2, _ = seg_seg(start, pts_ob + d_shift, a, b)
            g_early = np.linalg.norm(c1 - c2, axis=-1) - radii - ob.radius
            c1, c2, _ = seg_seg(pts_ob + d_shift, pts_ob + d_end, a, b)
            g_late = np.linalg.norm(c1 - c2, axis=-1) - radii - ob.radius - pad
            clearance = np.minimum(clearance, np.minimum(g_early, g_late).min(axis=1))
        return clearance

    def points_for(self, data, posture, x, ground_z=0.0):
        """World positions of the collision spheres when holding `posture` (from the posture map)."""
        i = int(np.argmin(np.abs(self.candidates - posture).sum(axis=1)))
        pts, _ = self._candidate_points(data, self.kin.centers(data), x, ground_z)
        return pts[i]

    def nominal_index(self, x_nom):
        return int(np.argmin(np.abs((self.candidates - x_nom) / self.SCALE).sum(axis=1)))

    def plan(self, data, x, x_nom, obstacles, v_robot, ground_z=0.0):
        if not obstacles:
            self.target = None
            return None
        nominal = self.nominal_index(x_nom)
        if self.target is None:
            # start dodging only when an obstacle threatens within the look-ahead horizon ...
            soon = self.clearance(data, x, obstacles, v_robot, ground_z, horizon=self.trigger_horizon)
            if soon[nominal] >= self.margin + 0.05:
                return None
        # ... but then choose the posture that clears static obstacles for the whole pass
        clearance = self.clearance(data, x, obstacles, v_robot, ground_z, full_pass=True)
        if self.target is not None and clearance[nominal] >= self.margin + 0.10:
            self.target = None    # standing upright is safe for the rest of the pass: release
            return None
        dev = np.abs((self.candidates - x_nom) / self.SCALE).sum(axis=1)
        if self.target is None:
            sticky = 0.0
        else:
            sticky = np.abs((self.candidates - self.target) / self.SCALE).sum(axis=1)
            # reversing the twist mid-dodge swings the body through the middle, next to the hazard
            flip = (self.candidates[:, 0] * self.target[0] < 0) | (self.candidates[:, 1] * self.target[1] < 0)
            sticky = sticky + 2.0 * flip
        # first reach the safety margin (shortfall below it counts double), then move as little as
        # possible: clearance beyond margin + 5 cm earns nothing, so the simplest sufficient move wins
        score = (np.minimum(clearance, self.margin + 0.05) - np.maximum(0.0, self.margin - clearance)
                 - self.deviation_cost * dev - 0.06 * sticky)
        if self.allowed is not None:
            score = np.where(self.allowed, score, -np.inf)
        best = int(np.argmax(score))
        self.target = self.candidates[best].copy()
        return self.target, float(clearance[best])


class DodgeLayer:
    """Posture commands for the walking policy: the posture planner (or ForeSite's speed and posture planner, through
    target_source) chooses a target posture and the SPARK safety filter tracks it while it keeps the gaps."""

    METHODS = ("ssa", "ssa-hard", "cbf", "off")

    def __init__(self, model, method="ssa", d_min=0.10, horizon=1.0, k_return=1.5,
                 control_weight=(1.0, 1.0, 1.0, 3.0), eta=0.4, lambda_cbf=4.0,
                 planner=True, k_track=5.0, plan_horizon=None, guard_tilt=None,
                 drop_lean_back_squat=True, trigger_horizon=None, posture_map=None):
        plan_horizon = plan_horizon or PLAN_HORIZON
        self.guard = dict(GUARD) if guard_tilt is None else dict(roll=guard_tilt, pitch=guard_tilt)
        assert method in self.METHODS, method
        self.model = model
        self.method = method
        self.kin = WaistHeightKinematics(model)
        self.limits = COMMAND_LIMITS
        self.index = PredictiveCollisionIndex(self.kin, d_min=d_min, horizon=horizon, limits=self.limits)
        self.k_return = k_return
        self.k_track = k_track
        self.checker = PosturePlanner(self.kin, horizon=plan_horizon, trigger_horizon=trigger_horizon,
                                      drop_lean_back_squat=drop_lean_back_squat, map_path=posture_map)
        self.planner = self.checker if (planner and method != "off") else None
        self.ground_fn = None       # callable() -> ground height under the pelvis
        common = dict(safety_index=self.index, robot_kinematics=self.kin, control_weight=list(control_weight))
        if method == "ssa":
            self.filter = RelaxedSafeSetAlgorithm(eta_ssa=eta, slack_weight=1e4, slack_regularization_order=2, **common)
        elif method == "ssa-hard":
            self.filter = BasicSafeSetAlgorithm(eta_ssa=eta, **common)
        elif method == "cbf":
            self.filter = BasicControlBarrierFunction(lambda_cbf=lambda_cbf, **common)
        else:
            self.filter = None
        self.rate_max = np.array([WaistHeightConfig.ControlLimit[c] for c in WaistHeightConfig.Control])
        self.pelvis = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.target_source = None   # optional callable that replaces the posture planner (ForeSite)
        self.ignore_moving = False  # plan and filter for fixed hazards only (modes that wait for moving hazards)
        self.extra_allowed = None   # optional callable() -> mask of the postures the surface allows here
        self.profile = None         # optional dict of lists of step times (s)
        self.log_slack = False      # keep the largest slack of the last filter step in last_slack
        self.last_slack = 0.0
        self.last_n_constraints = 0
        self.reset()

    # ------------------------------------------------------------------ control
    def reset(self, nominal_pitch=0.0):
        self.x_nom = np.array([0.0, 0.0, nominal_pitch, NOMINAL_HEIGHT])
        self.x = self.x_nom.copy()
        self.x_target = None
        self.active = False
        self.n_active_steps = 0
        self.n_steps = 0
        self.v_filt = None
        self.guard_until = -1.0
        self.guarding = False

    @property
    def dodging(self):
        return self.x_target is not None or self.active or np.abs(self.x - self.x_nom)[3] > 0.03

    def bounds(self):
        return self.limits

    def reset_posture(self):
        self.x = self.x_nom.copy()
        self.x_target = None
        if self.planner:
            self.planner.target = None

    def robot_velocity(self, data):
        """Predicted walking velocity: the horizontal pelvis velocity averaged over about one step cycle. The raw
        velocity sways with every step (+-0.15 m/s); extrapolated several seconds ahead that would move the predicted
        body path by up to 0.45 m. The planner extrapolates the remaining sideways drift for at most 2 s; floor
        height changes (ramps, stairs) come from each hazard's floor."""
        if self.v_filt is None:
            self._update_velocity(data)
        return np.array([self.v_filt[0], self.v_filt[1], 0.0])

    def _update_velocity(self, data):
        v6 = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, data, mujoco.mjtObj.mjOBJ_BODY, self.pelvis, v6, 0)
        if self.v_filt is None:
            self.v_filt = v6[3:].copy()
        else:
            self.v_filt = self.v_filt + (CONTROL_DT / 0.6) * (v6[3:] - self.v_filt)

    def apply(self, data, cmd, obstacles, t):
        """One control step: choose the target posture, filter the command rates and write the posture into cmd."""
        if self.n_steps == 0:
            self.x_nom[2] = cmd.waist_pitch
            self.x[2] = cmd.waist_pitch
        self.n_steps += 1
        self._update_velocity(data)
        v_robot = self.robot_velocity(data)
        # Balance guard: if the pelvis tilts beyond normal walking sway, stop dodging and return
        # upright first (balance has priority over avoiding the hazard).
        q = data.xquat[self.pelvis]
        roll = np.arctan2(2 * (q[0] * q[1] + q[2] * q[3]), 1 - 2 * (q[1] ** 2 + q[2] ** 2))
        pitch = np.arcsin(np.clip(2 * (q[0] * q[2] - q[3] * q[1]), -1, 1))
        if abs(roll) > self.guard["roll"] or abs(pitch - 0.08) > self.guard["pitch"]:
            self.guard_until = t + 0.6
        self.guarding = t < self.guard_until
        plan = None
        delegate = False
        if self.log_slack:
            self.last_slack, self.last_n_constraints = 0.0, 0
        active = obstacles.active
        if self.ignore_moving:
            active = [c for c in active if not getattr(c.owner, "moving", False)]
        if self.target_source is not None and not self.guarding:
            plan = self.target_source(data, self.x, self.x_nom, active, v_robot)
            if isinstance(plan, str):            # "planner": the speed planner hands this step to the posture planner
                plan, delegate = None, True
        if (self.target_source is None or delegate) and self.planner and not self.guarding:
            lo, hi = self.bounds()
            self.planner.allowed = np.all((self.planner.candidates >= lo - 1e-6) & (self.planner.candidates <= hi + 1e-6), axis=1)
            if self.extra_allowed is not None:
                self.planner.allowed &= self.extra_allowed()
            t0 = time.perf_counter() if self.profile is not None else None
            plan = self.planner.plan(data, self.x, self.x_nom, active, v_robot,
                                     ground_z=self.ground_fn() if self.ground_fn else 0.0)
            if t0 is not None:
                self.profile["posture"].append(time.perf_counter() - t0)
        if plan is not None:
            self.x_target = plan[0]
            u_ref = np.clip(self.k_track * (self.x_target - self.x), -self.rate_max, self.rate_max)
        else:
            self.x_target = None
            u_ref = np.clip(-self.k_return * (self.x - self.x_nom), -self.rate_max, self.rate_max)
        u = u_ref
        self.active = False
        if self.filter is not None and active and not self.guarding:
            # keep the integrated command inside the policy's trained range
            lo, hi = self.bounds()
            up = np.clip((hi - self.x) / CONTROL_DT, -self.rate_max, self.rate_max)
            dn = np.clip((lo - self.x) / CONTROL_DT, -self.rate_max, self.rate_max)
            self.filter.control_max = up
            self.filter.control_min = np.minimum(dn, up)   # stays feasible if the bounds just shrank
            target_points = None
            if plan is not None and self.planner.map is not None:
                target_points = self.planner.points_for(data, self.x_target, self.x,
                                                        self.ground_fn() if self.ground_fn else 0.0)
            task_info = dict(data=data, obstacles=active, robot_velocity=v_robot,
                             target_points=target_points)
            t0 = time.perf_counter() if self.profile is not None else None
            u, info = self.filter.safe_control(self.x, u_ref, {}, task_info, {})
            if t0 is not None:
                self.profile["filter"].append(time.perf_counter() - t0)
            if self.log_slack:
                v = np.asarray(info.get("violation", np.zeros(0)), float).reshape(-1)
                self.last_slack = float(v.max()) if v.size else 0.0
                self.last_n_constraints = int(info.get("safety_constraint_count", v.size))
            self.active = bool(info.get("trigger_safe", False))
        self.n_active_steps += self.active
        # integrate, keep inside the bounds, never change faster than the rate limits
        goal = np.clip(self.x + np.asarray(u).reshape(-1) * CONTROL_DT, *self.bounds())
        self.x = self.x + np.clip(goal - self.x, -self.rate_max * CONTROL_DT, self.rate_max * CONTROL_DT)
        cmd.waist_yaw, _, cmd.waist_pitch, cmd.height = (float(v) for v in self.x)

    # ------------------------------------------------------------------ reporting
    def summary(self):
        return dict(filter=self.method, active_fraction=self.n_active_steps / max(1, self.n_steps))

    def status_lines(self):
        names = {"ssa": "SSA filter", "ssa-hard": "SSA filter (hard)", "cbf": "CBF filter", "off": "no filter"}
        state = "  BALANCE FIRST" if self.guarding else ("  DODGING" if (self.active or self.x_target is not None) else "")
        return [("Posture layer", names[self.method] + state),
                ("Dodge move", self.move_name(self.x_target) if self.x_target is not None else "-")]

    def move_name(self, x):
        """Plain-language name of a posture command, e.g. bend forward + twist right."""
        parts = []
        if x[2] - self.x_nom[2] > 0.1:
            parts.append("bend forward")
        elif x[2] - self.x_nom[2] < -0.1:
            parts.append("lean back")
        if abs(x[0]) > 0.15:
            parts.append("twist " + ("left" if x[0] > 0 else "right"))
        if self.x_nom[3] - x[3] > 0.04:
            parts.append("squat")
        return " + ".join(parts) if parts else "stay upright"
