"""The simulation loop: scene, walking policy, hazards, contact and scoring. Avoidance policies plug in through the
Avoidance class below; without one the robot walks the route upright at the nominal speed of each surface."""
import json
from dataclasses import asdict, dataclass, field

import mujoco
import numpy as np

from .metrics import DROP_DISTANCE, FALL_HEIGHT, FALL_TILT, HitMeter
from .robot import CONTROL_DT, Command, quat_to_euler
from .scene import TERRAIN_GROUP, SceneBuilder, SurfaceParams, arm_pose, initial_state

SPEED_OVERRIDES = {"stairs": 0.6}   # m/s; the policy stalls on 20 cm steps at lower speeds
HAZARD_SETS = ("off", "static", "moving", "all")
STAND_TIME = 1.5          # s of standing before walking starts
ACCEL = 0.5               # m/s^2 limit on the forward speed command


class Avoidance:
    """Interface for an avoidance policy. Subclass it and pass an instance as Simulation(avoidance=...).

    The simulation calls these methods in this order every 20 ms control step:
      speed(t, v)          -> forward speed to command (v is the nominal speed of the surface, already 0 before the
                              start, after the goal and while the robot is put back on its feet)
      posture(data, cmd, t)   change cmd.height, cmd.waist_yaw and cmd.waist_pitch in place
      after_step(data, t)     after the physics steps and the hit scoring
    The policy reads everything else from self.sim: sim.data, sim.model, sim.hazards (hazard data as the policy may
    see it: sim.hazards.active and sim.hazards.predictor(h)), sim.course, sim.x, sim.t.
    """
    name = "custom"

    def attach(self, sim):
        """Called once when the simulation is built."""
        self.sim = sim

    def reset(self):
        """Called at the start of every run."""

    def speed(self, t, v):
        return v

    def posture(self, data, cmd, t):
        pass

    def after_step(self, data, t):
        pass

    def on_respawn(self):
        """Called when the robot is put back on its feet after a fall."""

    def finish(self, result):
        """Called when the run ends; may add entries to result."""

    def status_lines(self):
        return []


@dataclass
class EpisodeResult:
    surfaces: list
    success: bool                      # delivered: goal reached without a fall and with the box held
    fell: bool
    fall_reason: str = ""
    fall_x: float = float("nan")
    fall_segment: str = ""
    time: float = 0.0
    distance: float = 0.0
    segment_times: dict = field(default_factory=dict)
    segment_speeds: dict = field(default_factory=dict)
    payload_dropped: bool = False
    safety: dict = field(default_factory=dict)          # hits and gaps (metrics.HitMeter.summary) plus policy entries
    segment_failures: dict = field(default_factory=dict)   # with continue_after_fall: surface -> reason
    falls: int = 0
    stopped_time: float = 0.0          # s the avoidance policy held the robot in stance
    contact_events: list = field(default_factory=list)   # contact=True: every contact with its outcome
    grip_broken_t: float = -1.0        # contact=True: time the grip gave way (-1: never)
    grip_peak: float = 0.0             # contact=True: highest force through one hand (N)
    unstable: bool = False             # the physics became unstable (NaN or huge accelerations); the run ended there
    blocked: dict = field(default_factory=dict)   # set by a policy that stops for good before a hazard


class Simulation:
    """One run of the robot through a course.

    surfaces       ["realsite"] for the 44 m site, or single test surfaces (scene.SURFACES), e.g. ["stairs"]
    payload_kg     box mass; 0 = no box
    hazards        "off", "static" (fixed hazards), "moving" or "all"
    moving_kinds   which moving hazards: crane, worker, arm, falling (default all four)
    seed           sets the hazard variants, the debris and, with randomize=True, the start state
    pred           hazard data that sim.hazards gives a policy: "exact" (each hazard's own motion model) or
                   "noisy" (Gaussian position noise pred_sigma, motion estimated from the observed positions,
                   optionally pred_delay s late); detect_range limits what is seen to that distance (m)
    contact        True: hazards push the robot and the box physically, and the grip can give way
    continue_after_fall   True: after a fall, put the robot back on its feet before the next surface
    """

    def __init__(self, surfaces, payload_kg=4.1, hazards="off", moving_kinds=None, seed=0,
                 params: SurfaceParams | None = None, randomize=False, continue_after_fall=False, contact=False,
                 grip_limit=None, pred="exact", pred_sigma=0.03, pred_delay=0.0, detect_range=None,
                 avoidance: Avoidance | None = None, carry="hug"):
        from .moving_hazards import MOVING_KINDS
        assert hazards in HAZARD_SETS, hazards
        moving_kinds = tuple(MOVING_KINDS if moving_kinds is None else moving_kinds)
        self.continue_after_fall = continue_after_fall
        self.surfaces = list(surfaces)
        self.randomize = randomize
        self.carry = carry
        self.hazard_set = hazards
        self.build_args = dict(surfaces=self.surfaces, payload_kg=payload_kg, hazards=hazards, seed=seed,
                               params=asdict(params or SurfaceParams()), carry=carry, randomize=randomize,
                               moving=list(moving_kinds), pred=pred, pred_sigma=pred_sigma, contact=contact,
                               avoidance=getattr(avoidance, "name", None))
        self._rec = None
        self._rec_sub = 0
        builder = SceneBuilder(payload_kg=payload_kg, seed=seed, params=params, hazards=hazards != "off",
                               static_hazards=hazards in ("static", "all"),
                               moving=moving_kinds if hazards in ("moving", "all") else (), contact=contact)
        self.contact = contact
        self.model, self.course = builder.build(self.surfaces)
        self.course_params = builder.p
        self.data = mujoco.MjData(self.model)
        from .rpl_policy import RPLAdapter
        self.ctl = RPLAdapter(self.model, arm_pose(carry))
        self.decimation = self.ctl.decimation
        self.rng = np.random.default_rng(seed + 1000)
        self.pelvis = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.payload = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "payload")
        self.has_payload = self.payload >= 0
        self._left_hand = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "left_rubber_hand")
        self._ray_group = np.zeros(6, np.uint8)
        self._ray_group[TERRAIN_GROUP] = 1
        self._geomid = np.zeros(1, np.int32)

        self.hazards = None
        self.meter = None
        if hazards != "off":
            from .hazards import HazardField
            self.hazards = HazardField(self.model, self.course.hazards, pred=pred, pred_sigma=pred_sigma,
                                       seed=seed, pred_delay=pred_delay, detect_range=detect_range)
            self.meter = HitMeter(self.model, self.ground_height)
        self.avoidance = avoidance
        if avoidance is not None:
            avoidance.attach(self)
        self.monitor = None
        if contact:
            from .contact import GRIP_LIMIT, ContactMonitor
            self.monitor = ContactMonitor(self, grip_limit=GRIP_LIMIT if grip_limit is None else grip_limit)
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self):
        gz = 0.0
        if self.course.x_start != 0.0:
            mujoco.mj_kinematics(self.model, self.data)
            gz = self.floor_height(self.course.x_start)
        initial_state(self.model, self.data, x=self.course.x_start, rng=self.rng if self.randomize else None,
                      carry=self.carry, height=0.80 + (gz if abs(gz) > 1e-6 else 0.0))
        self.ctl.reset()
        self.cmd = Command()
        self.t = 0.0
        self.vx_cmd = 0.0
        self.walk_after = STAND_TIME
        self.respawn_at = None
        self.done = False
        self.result = EpisodeResult(surfaces=self.surfaces, success=False, fell=False)
        self._seg_enter = {}
        if self.hazards:
            self.hazards.reset(self.data)
            self.meter.reset()
        if self.monitor is not None:
            self.monitor.reset()
        if self.avoidance is not None:
            self.avoidance.reset()

    @property
    def x(self):
        """Pelvis position along the route (m)."""
        return float(self.data.xpos[self.pelvis][0])

    def ground_height(self, pos=None):
        """Height of the terrain below a point (default: the pelvis), from a ray cast straight down."""
        p = self.data.xpos[self.pelvis] if pos is None else pos
        dist = mujoco.mj_ray(self.model, self.data, p, np.array([0, 0, -1.0]), self._ray_group, 1, -1, self._geomid)
        return p[2] - dist if dist >= 0 else -10.0

    def floor_height(self, x, y=0.0):
        """Height of the walking surface at (x, y), from a ray cast straight down onto the terrain."""
        dist = mujoco.mj_ray(self.model, self.data, np.array([x, y, 10.0]), np.array([0, 0, -1.0]), self._ray_group,
                             1, -1, self._geomid)
        return 10.0 - dist if dist >= 0 else 0.0

    def current_segment(self):
        for s in self.course.segments:
            if s.x0 - 0.3 <= self.x <= s.x1 + 0.3:
                return s
        return None

    # ------------------------------------------------------------------ control
    def _nominal_command(self):
        seg = self.current_segment()
        target_v = 0.0
        if self.t >= self.walk_after and self.x < self.course.x_goal and self.respawn_at is None:
            target_v = SPEED_OVERRIDES.get(seg.surface, seg.vx) if seg else 0.5
            if self.avoidance is not None:
                target_v = self.avoidance.speed(self.t, target_v)
        dv = np.clip(target_v - self.vx_cmd, -ACCEL * CONTROL_DT, ACCEL * CONTROL_DT)
        self.vx_cmd += dv
        self.cmd.vx = self.vx_cmd if self.vx_cmd >= 0.1 or target_v > 0 else 0.0
        if self.cmd.vx < 0.1 and target_v > 0:
            self.cmd.vx = 0.1 + 1e-3
        # steer back to the route centre line y = 0 through the heading command
        y = self.data.xpos[self.pelvis][1]
        self.cmd.heading = float(np.clip(-2.0 * y, -0.45, 0.45))

    def control_step(self):
        """One 50 Hz control step followed by the physics steps (200 Hz)."""
        if self.done:
            return
        if self.respawn_at is not None and self.t >= self.respawn_at:
            self._respawn()
        self._nominal_command()
        if self.hazards:
            self.hazards.update(self.data, self.t)
        if self.avoidance is not None:
            self.avoidance.posture(self.data, self.cmd, self.t)
        self.ctl.act(self.data, self.cmd)
        for k in range(self.decimation):
            self.ctl.apply_torques(self.data)
            mujoco.mj_step(self.model, self.data)
            if self.monitor is not None:
                self.monitor.substep(self.t + (k + 1) * self.model.opt.timestep)
            if self._rec_sub and self._rec is not None:
                self._rec_k += 1
                if self._rec_k % self._rec_sub == 0:
                    self._record_frame(self.t + (k + 1) * self.model.opt.timestep)
        self.t += CONTROL_DT
        if self.data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number > 0:
            # MuJoCo found NaN or huge accelerations and reset the state: the rest of the run would not be physical
            self.result.unstable = True
            self.result.fall_reason = "sim unstable"
            self.result.success = False
            self._finish()
            return
        if self.hazards:
            self.meter.log(self.data, self.hazards, self.t, self.cmd.height)
        if self.avoidance is not None:
            self.avoidance.after_step(self.data, self.t)
        self._bookkeeping()
        if self.monitor is not None:
            self.monitor.control(self.t)
        if self._rec is not None and not self._rec_sub:
            self._rec_step += 1
            if self._rec_step % self._rec_every == 0:
                self._record_frame()
        elif self._rec is not None and self.done:
            self._rec["status"][-1] = json.dumps(self.status_lines())

    def _bookkeeping(self):
        r = self.result
        x = self.x
        for s in self.course.segments:
            if s.x0 < self.course.x_start:                   # behind a later start point: not timed
                continue
            if s.name not in self._seg_enter and x >= s.x0:
                self._seg_enter[s.name] = self.t
            if s.name in self._seg_enter and s.name not in r.segment_times and x >= s.x1:
                dt = self.t - self._seg_enter[s.name]
                r.segment_times[s.name] = dt
                r.segment_speeds[s.name] = (s.x1 - s.x0) / dt if dt > 0 else float("nan")
        if self.has_payload:
            if np.linalg.norm(self.data.xpos[self.payload] - self.data.xpos[self._left_hand]) > DROP_DISTANCE:
                r.payload_dropped = True
        p = self.data.xpos[self.pelvis]
        rpy = quat_to_euler(self.data.xquat[self.pelvis])
        h = p[2] - self.ground_height()
        reason = ""
        if p[2] < -0.15:
            reason = "fell into pit"
        elif h < FALL_HEIGHT:
            reason = "pelvis too low"
        elif max(abs(rpy[0]), abs(rpy[1])) > FALL_TILT:
            reason = "tipped over"
        if reason and self.respawn_at is None:
            seg = self.current_segment()
            r.falls += 1
            if not r.fell:
                r.fell, r.fall_reason, r.fall_x = True, reason, x
                r.fall_segment = seg.name if seg else "connector"
            nxt = self._next_segment(x)
            if self.continue_after_fall:
                r.segment_failures.setdefault(seg.name if seg else "connector", reason)
            if self.continue_after_fall and nxt is not None:
                self.respawn_at = self.t + 1.5        # show the fall, then continue at the next surface
                self._respawn_x = nxt.x0 - 0.5
            else:
                self._finish()
        elif x >= self.course.x_goal and self.respawn_at is None:
            r.success = not r.payload_dropped and not r.fell
            self._finish()

    def _next_segment(self, x):
        later = [s for s in self.course.segments if s.x0 > x + 0.1]
        return later[0] if later else None

    def _respawn(self):
        """Put the robot back on its feet just before the next surface."""
        gz = self.floor_height(self._respawn_x)
        initial_state(self.model, self.data, x=self._respawn_x, carry=self.carry,
                      height=0.80 + (gz if abs(gz) > 1e-6 else 0.0))
        self.ctl.reset()
        self.cmd = Command()
        self.vx_cmd = 0.0
        self.walk_after = self.t + 1.0
        self.respawn_at = None
        if self.hazards:
            self.hazards.clear_active(self.data)
        if self.avoidance is not None:
            self.avoidance.on_respawn()

    def _finish(self):
        self.done = True
        self.result.time = self.t
        self.result.distance = self.x - self.course.x_start
        if self.hazards:
            self.result.safety = self.meter.summary(self.hazards)
        if self.avoidance is not None:
            self.avoidance.finish(self.result)
        if self.monitor is not None:
            self.result.contact_events = self.monitor.finish()
            self.result.grip_broken_t = -1.0 if self.monitor.grip_broken_t is None else float(self.monitor.grip_broken_t)
            self.result.grip_peak = float(self.monitor.grip_peak)

    def time_limit(self):
        length = self.course.x_goal - self.course.x_start
        return STAND_TIME + length / 0.12 + 10.0

    def run_headless(self):
        """Run to the end (goal, fall without continue_after_fall, or the time limit) and return the result."""
        limit = self.time_limit()
        while not self.done and self.t < limit:
            self.control_step()
        if not self.done:
            self.result.fall_reason = "timeout"
            seg = self.current_segment()
            self.result.fall_segment = seg.name if seg else "connector"
            self._finish()
        return self.result

    # ------------------------------------------------------------------ saved states
    def start_recording(self, every=2, hz=None):
        """Keep the state every `every` control steps (2 = 25 frames per second) for save_states(). With `hz`, use
        the nearest rate the loop allows: up to the control rate (50 Hz) a whole number of control steps per frame,
        above it a whole number of physics steps (100 or 200 Hz). Recording only reads the simulation."""
        self._rec_sub, self._rec_k = 0, 0
        ctrl_hz = 1.0 / CONTROL_DT
        if hz is not None and hz > ctrl_hz + 1e-6:
            self._rec_sub = max(1, int(round(1.0 / (hz * self.model.opt.timestep))))
            every = self._rec_sub * self.model.opt.timestep / CONTROL_DT
            self.rec_hz = 1.0 / (self._rec_sub * self.model.opt.timestep)
        else:
            if hz is not None:
                every = max(1, int(round(ctrl_hz / hz)))
            self.rec_hz = ctrl_hz / every
        self._rec_every, self._rec_step = every, 0
        self._rec = dict(time=[], qpos=[], qvel=[], mocap_pos=[], mocap_quat=[], status=[], gaps=[], x=[])
        self._record_frame()

    def _record_frame(self, t=None):
        r, d = self._rec, self.data
        r["time"].append(self.t if t is None else t)
        r["qpos"].append(d.qpos.copy())
        r["qvel"].append(d.qvel.copy())
        r["mocap_pos"].append(d.mocap_pos.copy())
        r["mocap_quat"].append(d.mocap_quat.copy())
        r["x"].append(self.x)
        r["status"].append(json.dumps(self.status_lines()))
        gaps = self.meter.last_gaps if self.meter is not None else None
        r["gaps"].append(json.dumps(None if gaps is None else [round(float(g), 4) for g in gaps]))

    def save_states(self, path):
        """Write the recorded states to an .npz file: time, qpos, qvel, mocap (hazard states), the on-screen text per
        frame, the body-sphere gaps, and the arguments that rebuild the same scene (testbed/render_states.py)."""
        r = self._rec
        meta = dict(build=self.build_args, result=asdict(self.result), every=self._rec_every, control_dt=CONTROL_DT,
                    hazards_summary=[dict(label=h.label, hit=bool(h.hit),
                                          min_gap=float(h.min_gap) if np.isfinite(h.min_gap) else None)
                                     for h in (self.hazards.reached_hazards() if self.hazards else [])])
        np.savez_compressed(path, time=np.array(r["time"]), qpos=np.array(r["qpos"]), qvel=np.array(r["qvel"]),
                            mocap_pos=np.array(r["mocap_pos"]), mocap_quat=np.array(r["mocap_quat"]),
                            x=np.array(r["x"]), status=np.array(r["status"]), gaps=np.array(r["gaps"]),
                            meta=np.array(json.dumps(meta, default=float)))

    # ------------------------------------------------------------------ on-screen text
    def status_lines(self):
        seg = self.current_segment()
        p = self.data.xpos[self.pelvis]
        lines = [("Surface", seg.name if seg else "deck"),
                 ("Speed cmd", f"{self.cmd.vx:.2f} m/s"),
                 ("Distance", f"{self.x - self.course.x_start:5.1f} / {self.course.x_goal - self.course.x_start:.1f} m"),
                 ("Payload", f"{self.model.body_mass[self.payload]:.1f} kg" if self.has_payload else "none"),
                 ("Body height", f"{p[2] - self.ground_height():.2f} m (cmd {self.cmd.height:.2f})")]
        if self.avoidance is not None:
            lines += self.avoidance.status_lines()
        if self.hazards:
            lines += self.meter.status_lines(self.hazards)
        if self.respawn_at is not None:
            failed = self.result.segment_failures
            lines.append(("Result", f"FAIL on {self.result.fall_segment if len(failed) <= 1 else list(failed)[-1]}: "
                                    "respawning"))
        elif self.done:
            r = self.result
            if r.success:
                lines.append(("Result", "SUCCESS"))
            elif r.segment_failures:
                ok = [s.name for s in self.course.segments if s.name not in r.segment_failures]
                lines.append(("Result", f"FAIL on {', '.join(r.segment_failures)}"))
                lines.append(("Passed", ", ".join(ok)))
            else:
                lines.append(("Result", f"FAIL: {r.fall_reason}"))
        return lines
