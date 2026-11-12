"""The robot as a policy sees it: the command interface of the walking policy and the safety-sphere body model.

Command: what an avoidance policy may change every 20 ms control step. The walking policy (RPL) turns it into joint
targets for all 29 joints. A forward speed above 0.05 m/s selects walking, a lower one selects stance.

Body spheres: 15 spheres on the head, neck, chest, shoulders, elbows, box corners and pelvis. The testbed scores a
hit when one of them overlaps a hazard capsule. Avoidance policies may use the same model for planning.
"""
from dataclasses import dataclass

import mujoco
import numpy as np

CONTROL_DT = 0.02            # s, one control step (50 Hz)
NOMINAL_HEIGHT = 0.75        # m, upright pelvis height command

# Command ranges that RPL was trained with.
HEIGHT_RANGE = (0.45, 0.75)
WAIST_YAW_RANGE = (-1.0, 1.0)
WAIST_PITCH_RANGE = (-0.5, 1.57)


@dataclass
class Command:
    vx: float = 0.0                    # forward speed (m/s); above 0.05 m/s walking, else stance
    heading: float = 0.0               # heading target (rad); the testbed steers along the route
    height: float = NOMINAL_HEIGHT     # pelvis height (m)
    waist_yaw: float = 0.0             # rad, positive turns the upper body to the left
    waist_pitch: float = 0.0           # rad, positive bends forward


def quat_to_euler(q):
    w, x, y, z = q
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    sinp = 2 * (w * y - z * x)
    pitch = np.copysign(np.pi / 2, sinp) if abs(sinp) >= 1 else np.arcsin(sinp)
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return np.array([roll, pitch, yaw])


# (label, body, position in the body frame, radius, used by the posture filter, can be aimed at)
ROBOT_SPHERES = [
    ("chest_low_L", "torso_link", (0.00, 0.055, 0.08), 0.085, True, True),
    ("chest_low_R", "torso_link", (0.00, -0.055, 0.08), 0.085, True, True),
    ("chest_up_L", "torso_link", (0.00, 0.06, 0.20), 0.09, True, True),
    ("chest_up_R", "torso_link", (0.00, -0.06, 0.20), 0.09, True, True),
    ("neck", "torso_link", (0.00, 0.0, 0.30), 0.075, True, False),
    ("head", "torso_link", (0.01, 0.0, 0.41), 0.095, True, True),
    ("shoulder_L", "left_shoulder_roll_link", (0, 0, 0), 0.065, True, True),
    ("shoulder_R", "right_shoulder_roll_link", (0, 0, 0), 0.065, True, True),
    ("elbow_L", "left_elbow_link", (0, 0, 0), 0.055, True, False),
    ("elbow_R", "right_elbow_link", (0, 0, 0), 0.055, True, False),
    ("box_FL", "payload", (0.06, 0.06, 0.0), 0.095, True, True),
    ("box_FR", "payload", (0.06, -0.06, 0.0), 0.095, True, True),
    ("box_BL", "payload", (-0.06, 0.06, 0.0), 0.095, True, False),
    ("box_BR", "payload", (-0.06, -0.06, 0.0), 0.095, True, False),
    ("pelvis", "pelvis", (0.0, 0.0, -0.03), 0.12, True, False),
]


class BodySpheres:
    """Sphere centres read from the live MuJoCo state. Spheres on bodies that are missing (no box) are left out."""

    def __init__(self, model):
        self.model = model
        self.spheres = []
        for label, body, local, r, dodge, aim in ROBOT_SPHERES:
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body)
            if bid < 0:
                continue
            self.spheres.append(dict(label=label, body=bid, local=np.array(local, float), r=r, dodge=dodge, aim=aim))
        self.radii = np.array([s["r"] for s in self.spheres])

    def centers(self, data):
        return np.array([data.xpos[s["body"]] + data.xmat[s["body"]].reshape(3, 3) @ s["local"] for s in self.spheres])


def seg_seg(p0, p1, q0, q1):
    """Closest points between segments p0-p1 and q0-q1 (broadcast over leading dims).
    Returns (c1, c2, s) with c1 = p0 + s (p1 - p0). After Ericson, Real-Time Collision Detection."""
    d1, d2, r = p1 - p0, q1 - q0, p0 - q0
    a = np.sum(d1 * d1, -1)
    e = np.sum(d2 * d2, -1)
    f = np.sum(d2 * r, -1)
    c = np.sum(d1 * r, -1)
    b = np.sum(d1 * d2, -1)
    eps = 1e-12
    a_ok, e_ok = a > eps, e > eps
    a_safe, e_safe = np.where(a_ok, a, 1.0), np.where(e_ok, e, 1.0)
    denom = a * e - b * b
    s = np.where(denom > eps, np.clip((b * f - c * e) / np.where(denom > eps, denom, 1.0), 0, 1), 0.0)
    t = (b * s + f) / e_safe
    s = np.where(t < 0, np.clip(-c / a_safe, 0, 1), np.where(t > 1, np.clip((b - c) / a_safe, 0, 1), s))
    t = np.clip(t, 0, 1)
    # degenerate cases: the first or the second segment is a point
    t = np.where(a_ok, t, np.clip(f / e_safe, 0, 1))
    s = np.where(a_ok, s, 0.0)
    s = np.where(~e_ok & a_ok, np.clip(-c / a_safe, 0, 1), s)
    t = np.where(e_ok, t, 0.0)
    c1 = p0 + d1 * s[..., None]
    c2 = q0 + d2 * t[..., None]
    return c1, c2, s


def sphere_capsule_gaps(centers, radii, capsule):
    """Gap (m) between every sphere and one capsule, Eq. (1) of the paper; negative means overlap."""
    c1, c2, _ = seg_seg(centers, centers, capsule.a[None], capsule.b[None])
    return np.linalg.norm(c1 - c2, axis=1) - radii - capsule.radius
