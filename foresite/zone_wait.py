"""Zone baseline (zone_wait mode): stop before a marked zone, as a site rule would.

Two zones, marked from the machine's own data (what a site plan or a lift plan would give):
  crane load fall zone   along the walkway: the trolley path crosses it, so the zone is the crossing x plus/minus
                         (the load's footprint radius around the rope + the swing reach + 0.5 m). Footprint radius:
                         largest horizontal distance of the load's capsules from the rope. Swing reach: rope length x
                         sin(2 a / g), the largest swing a trolley start or stop at acceleration a can cause.
  excavator swing zone   circle around the slew axis with radius (largest reach + bucket radius + 0.5 m); the zone is
                         the part of the walkway (robot body up to BODY_HALF_W from the centre line) inside it.
While the hazard is active, the robot stays upright and stops in stance so that its front (FRONT ahead of the pelvis)
stays out of the zone. It walks on, upright, once the hazard has left the walkway: its motion is over (crane: the
trolley has stopped; excavator: slewed across, held and slewed back) and no part of it is within CORRIDOR of the
centre line. Longest wait MAX_ZONE_WAIT s, then the run ends as "blocked". The worker and the falling object get the
stop_wait rule (speed_planner.StopWait, applied to those two only). The safety filter and posture planner are off
(upright), as in stop_wait mode.

Staging: the moving hazards start when the robot comes close (trigger_x). A zone can start before that point, and a
robot that waits outside it would never start the hazard. So in zone_wait runs a hazard starts at the latest when the
robot reaches the point where it begins to stop for the zone (trigger_x = min(trigger_x, that point)): the machine is
working when the robot arrives at the zone. Hazards whose trigger is already earlier keep it.

Drop zone (option drop_zone for zone_wait, always on in zone_wait_posture): a circle around
the point below the falling object's release point, radius DROP_REACH + 0.5 m. DROP_REACH is the largest horizontal
distance from that point at which any part of the object can land over its variants: it is released at rest and
falls straight down, so this is the object's own reach around its centre (pipe: 0.30 m half length + 0.06 m capsule
radius). While the overhead work is active (until 2 s after the object has come to rest) the robot stops before the
zone; the object is released at the latest when the robot begins to stop for its zone. The stop_wait rule then
applies to the worker only.
"""
import numpy as np

from testbed.robot import CONTROL_DT
from .speed_planner import DT, HORIZON, MARGIN, REPLAN, STOP_DIST, _clearance_upright, speed_profiles

G = 9.81
ZONE_PAD = 0.5            # m added to every zone
BODY_HALF_W = 0.35        # m: half width of the robot with the box (collision spheres) across the path
FRONT = 0.40              # m: front of the box and its spheres ahead of the pelvis
CORRIDOR = 0.50           # m: a hazard has left the walkway when no part of it is closer than this to the centre line
MAX_ZONE_WAIT = 60.0      # s, then the run ends as "blocked"
STOP_WAIT_KINDS = ("worker", "falling")
DROP_REACH = 0.36          # m, see above (hammer: 0.17 + 0.07 = 0.24 m)
REST_SPEED, REST_AFTER = 0.05, 2.0   # m/s and s: "at rest", and how long the robot waits after that


def crane_zone(h):
    p = h.params
    foot = max(max(np.hypot(*a[:2]), np.hypot(*b[:2])) + r for a, b, r in h._loc[1:])   # load capsules (not the rope)
    swing = p["L"] * np.sin(2 * p["acc"] / G)
    half = foot + swing + ZONE_PAD
    return dict(kind="crane", x0=p["x"] - half, x1=p["x"] + half, footprint=foot, swing=swing, half_length=half)


def arm_zone(h):
    from testbed.moving_hazards import ARM_GEOM
    p = h.params
    R = p["reach"] + h.capsules[2].radius + ZONE_PAD
    dy = abs(p["base"][1]) - BODY_HALF_W                  # slew axis to the near edge of the robot's body
    half = float(np.sqrt(max(0.0, R * R - dy * dy)))
    return dict(kind="arm", x0=p["x"] - half, x1=p["x"] + half, radius=R, half_length=half,
                base_y=float(p["base"][1]), arm=ARM_GEOM["L1"] + ARM_GEOM["L2"])


def falling_zone(h):
    p = h.params
    cx, cy = p["land"]
    R = DROP_REACH + ZONE_PAD
    dy = max(0.0, abs(cy) - BODY_HALF_W)
    half = float(np.sqrt(max(0.0, R * R - dy * dy)))
    return dict(kind="falling", x0=cx - half, x1=cx + half, radius=R, center=[float(cx), float(cy)],
                half_length=half)


def motion_over(h, t):
    p = h.params
    if h.t0 is None:
        return False
    if h.kind == "crane":
        return t - h.t0 >= p["T_move"]
    if h.kind == "arm":
        return t - h.t0 >= 2 * p["T_slew"] + p["hold"] + 0.5
    return True


def off_walkway(h):
    """No part of the hazard (true capsules) within CORRIDOR of the centre line y = 0."""
    for c in h.capsules:
        ys = np.linspace(c.a[1], c.b[1], 9)
        if np.min(np.abs(ys)) - c.radius < CORRIDOR:
            return False
    return True


class ZoneWait:
    """Speed governor for zone_wait mode (testbed/sim.py calls speed(t, v_target) every control step, through
    SiteAvoidance)."""

    def __init__(self, sim, drop_zone=False):
        self.sim = sim
        self.stopped_time = 0.0
        self.zones = []
        self.drop_zone = bool(drop_zone)
        zone_kinds = ("crane", "arm", "falling") if self.drop_zone else ("crane", "arm")
        self.sw_kinds = tuple(k for k in STOP_WAIT_KINDS if k not in zone_kinds)
        for h in sim.course.hazards:
            if not getattr(h, "moving", False) or h.kind not in zone_kinds:
                continue
            z = {"crane": crane_zone, "arm": arm_zone, "falling": falling_zone}[h.kind](h)
            z["rest_t"] = None
            z["hazard"] = h
            z["stop_x"] = z["x0"] - FRONT                          # pelvis may not pass this while the zone is active
            z["brake_x"] = z["stop_x"] - STOP_DIST - 0.05          # where the stop command starts
            z["trigger_old"] = float(h.trigger_x)
            h.trigger_x = min(h.trigger_x, z["brake_x"])
            z["trigger_x"] = float(h.trigger_x)
            z["done"] = False
            z["wait_t0"] = None
            z["waited"] = 0.0
            self.zones.append(z)
        self.sw_waiting, self.sw_t0, self.sw_next, self.sw_go_until = False, None, 0.0, -1.0
        self.blocked = None

    def _zone_speed(self, t):
        x = self.sim.x
        for z in self.zones:
            if z["done"]:
                continue
            h = z["hazard"]
            if h.kind == "falling":
                if getattr(h, "released", False) and h.t_land is not None and z["rest_t"] is None:
                    v = max(float(np.linalg.norm(c.vel)) for c in h.capsules)
                    if v < REST_SPEED or h.parked:
                        z["rest_t"] = t
                if z["rest_t"] is not None and t - z["rest_t"] >= REST_AFTER:
                    z["done"] = True
                    continue
            elif motion_over(h, t) and off_walkway(h):
                z["done"] = True
                continue
            if x >= z["stop_x"] + 0.3:              # already inside (should not happen): this rule cannot help any more
                continue
            if x >= z["brake_x"]:
                if z["wait_t0"] is None:
                    z["wait_t0"] = t
                z["waited"] = t - z["wait_t0"]
                if z["waited"] > MAX_ZONE_WAIT:
                    self.blocked = dict(hazard=h.label, kind=h.kind, zone=[round(z["x0"], 3), round(z["x1"], 3)],
                                        waited=round(z["waited"], 2), x=round(float(x), 3))
                    return "blocked"
                return 0.0
        return None

    def _stop_wait_speed(self, t, v_target):
        """speed_planner.StopWait for the worker and the falling object only."""
        sim = self.sim
        if t >= self.sw_next:
            self.sw_next = t + REPLAN
            times = np.arange(DT, HORIZON + 1e-9, DT)
            owners = {id(c.owner): c.owner for c in sim.hazards.active
                      if getattr(c.owner, "moving", False) and c.owner.kind in self.sw_kinds
                      and c.owner.t0 is not None}
            clear = True
            if owners:
                fc = [[] for _ in times]
                for h in owners.values():
                    pred = sim.hazards.predictor(h)
                    for k, tt in enumerate(times):
                        fc[k] += pred(t + tt)
                prof = speed_profiles(max(sim.vx_cmd, 0.0), v_target, times, "flat")["keep"][0]
                clear = _clearance_upright(sim, fc, prof, times) >= MARGIN
            if not clear and not self.sw_waiting and t >= self.sw_go_until:
                self.sw_waiting, self.sw_t0 = True, t
            elif clear:
                self.sw_waiting = False
            if self.sw_waiting and t - self.sw_t0 > 30.0:          # = speed_planner.MAX_WAIT
                self.sw_waiting = False
                self.sw_go_until = t + 10.0
        return 0.0 if self.sw_waiting else None

    def speed(self, t, v_target):
        sim = self.sim
        if sim.hazards is None:
            return v_target
        v = self._zone_speed(t)
        if v == "blocked":
            if not sim.done:
                sim.result.blocked = self.blocked
                sim.result.fall_reason = "blocked"
                sim.result.success = False
                sim._finish()
            v = 0.0
        if v is None:
            v = self._stop_wait_speed(t, v_target)
        if v is not None:
            self.stopped_time += CONTROL_DT
            return 0.0
        return v_target

    def summary(self):
        return [{k: (round(float(v), 3) if isinstance(v, (float, np.floating)) else v) for k, v in z.items()
                 if k != "hazard"} | {"label": z["hazard"].label} for z in self.zones]
