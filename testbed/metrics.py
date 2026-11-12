"""How the testbed scores a run. These rules are the same for every avoidance policy.

Hit: any overlap between a body sphere (robot.py) and a capsule of the true hazard (also when the policy only sees
noisy hazard data). Each hazard records whether it hit, which sphere hit first and the smallest gap.
Fall: the pelvis lower than FALL_HEIGHT above the ground below it, or tilted by more than FALL_TILT.
Delivered: the robot reaches the goal without a fall and with the box in its hands.
"""
import mujoco
import numpy as np

from .robot import NOMINAL_HEIGHT, BodySpheres, sphere_capsule_gaps

FALL_HEIGHT = 0.40        # m of pelvis height above the local ground
FALL_TILT = 1.0           # rad of pelvis roll or pitch
DROP_DISTANCE = 0.4       # m between the box and the left hand that counts as a dropped box
PASS_RANGE = 0.6          # m along the route: the body pose is recorded while the pelvis is this close to a hazard


class HitMeter:
    """Scores hits against the true hazard capsules and records the measured body pose while passing each hazard."""

    def __init__(self, model, ground_fn):
        self.model = model
        self.body = BodySpheres(model)
        self.ground_fn = ground_fn
        self.pelvis = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.waist_q = [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)]
                        for j in ("waist_yaw_joint", "waist_pitch_joint")]
        self._stand_h = None
        self.reset()

    def reset(self):
        self.last_gaps = None
        self._hit_flash = 0.0
        self._t = 0.0
        self._data = None
        self._field = None

    def log(self, data, field, t, height_cmd):
        """After every control step: update each hazard's hit flag, closest gap and peak pose."""
        centers = self.body.centers(data)
        gaps_now = np.full(len(centers), np.inf)
        for part in field.truth:
            gaps = sphere_capsule_gaps(centers, self.body.radii, part)
            gaps_now = np.minimum(gaps_now, gaps)
            g = float(gaps.min())
            owner = part.owner
            owner.min_gap = min(owner.min_gap, g)
            if g < 0 and not owner.hit:
                owner.hit = True
                owner.hit_label = self.body.spheres[int(np.argmin(gaps))]["label"]
                self._hit_flash = t + 0.6
        self.last_gaps = gaps_now
        px = data.xpos[self.pelvis][0]
        pose = None
        for owner in {id(c.owner): c.owner for c in field.active if hasattr(c.owner, "peak")}.values():
            if abs(owner.x - px) < PASS_RANGE:
                pose = pose if pose is not None else self.measured_pose(data)
                owner.peak = np.maximum(owner.peak, pose)
        self._field, self._t, self._data = field, t, data
        if abs(height_cmd - NOMINAL_HEIGHT) < 0.01:          # learn the upright walking height
            h = data.xpos[self.pelvis][2] - self.ground_fn()
            self._stand_h = h if self._stand_h is None else 0.98 * self._stand_h + 0.02 * h

    def measured_pose(self, d):
        """Measured body pose: |twist| (deg), forward bend of waist and hips (deg), squat (cm)."""
        q = d.xquat[self.pelvis]
        hip_pitch = np.arcsin(np.clip(2 * (q[0] * q[2] - q[3] * q[1]), -1, 1))
        twist = np.degrees(d.qpos[self.waist_q[0]])
        bend = np.degrees(d.qpos[self.waist_q[1]] + hip_pitch)
        g = self.ground_fn()
        stand = self._stand_h if self._stand_h is not None else NOMINAL_HEIGHT
        squat = max(0.0, 100 * (stand - (d.xpos[self.pelvis][2] - g)))
        return np.array([abs(twist), bend, squat])

    def summary(self, field):
        obs = field.reached_hazards() if field is not None else []
        gaps = [o.min_gap for o in obs if np.isfinite(o.min_gap)]
        return dict(hazards=len(obs), hits=int(sum(o.hit for o in obs)),
                    hit_labels=[o.hit_label for o in obs if o.hit],
                    min_distance=float(min(gaps)) if gaps else float("nan"),
                    mean_min_distance=float(np.mean(gaps)) if gaps else float("nan"))

    def status_lines(self, field):
        s = self.summary(field)
        gap = s["min_distance"]
        lines = [("Hazards", f"{s['hazards']} passed"),
                 ("Hits", ("HIT! " if self._t < self._hit_flash else "") + f"{s['hits']}"),
                 ("Closest call", f"{gap:+.2f} m" if np.isfinite(gap) else "-")]
        if self._data is not None:
            twist = np.degrees(self._data.qpos[self.waist_q[0]])
            _, bend, squat = self.measured_pose(self._data)
            lines.append(("Body now", f"twist {twist:+3.0f} deg | bend {bend:3.0f} deg | squat {squat:2.0f} cm"))
        if field is not None and field.active:
            lines.append(("Ahead", field.active[0].owner.label))
        return lines

    def draw(self, scene, data):
        """Draw the body spheres into a viewer scene: green clear, yellow within 15 cm, red overlapping."""
        centers = self.body.centers(data)
        gaps = self.last_gaps if self.last_gaps is not None else np.full(len(centers), np.inf)
        for c, r, g in zip(centers, self.body.radii, gaps):
            if scene.ngeom >= scene.maxgeom:
                return
            if g < 0:
                rgba = [1.0, 0.1, 0.1, 0.55]
            elif g < 0.15:
                rgba = [1.0, 0.75, 0.1, 0.35]
            else:
                rgba = [0.2, 0.9, 0.4, 0.18]
            mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, [r, 0, 0], c,
                                np.eye(3).flatten(), np.array(rgba, np.float32))
            scene.ngeom += 1
