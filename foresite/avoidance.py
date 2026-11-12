"""ForeSite and the compared modes as avoidance policies for the testbed (testbed.sim.Avoidance).

Modes (Section 5.1 of the paper):
  off                 no avoidance: the testbed alone, the robot walks straight through
  filter_only         the SPARK SSA filter without look-ahead
  posture_only        the look-ahead posture planner and the filter, nominal speed
  stop_wait           upright; stops while a moving hazard is predicted within the margin over the horizon
  zone_wait           stops before the fall zone of the crane load and the swing area of the excavator arm
  foresite            ForeSite: speed and posture planned together (in the run logs: posture_speed)
  stop_wait_posture   stop_wait for moving hazards plus the posture planner for fixed hazards (full route)
  zone_wait_posture   zone_wait with a drop zone plus the posture planner for fixed hazards (full route)
"""
import numpy as np

from testbed import Simulation
from testbed.sim import Avoidance

MODES = ("off", "filter_only", "posture_only", "stop_wait", "zone_wait", "foresite", "stop_wait_posture",
         "zone_wait_posture")
ALIASES = {"posture_speed": "foresite"}
DODGE_SPEED = 0.4           # m/s: the walking policy slows down while it changes posture


def internal_mode(mode):
    """The mode name used in the run logs (ForeSite was called posture_speed there)."""
    mode = ALIASES.get(mode, mode)
    assert mode in MODES, f"unknown mode {mode}; choose from {MODES}"
    return "posture_speed" if mode == "foresite" else mode


class SiteAvoidance(Avoidance):
    """One of the modes above. The planner modules read the simulation state through this object: attributes it does
    not have itself (data, model, hazards, course, x, t, result, ...) come from the simulation."""

    def __init__(self, mode="foresite", strict=False, no_surface_rules=False, margin=None, horizon=None,
                 drop_zone=False, posture_map=None, profile=False, log_slack=False):
        self.avoid = internal_mode(mode)
        self.name = "foresite" if self.avoid == "posture_speed" else self.avoid
        self.fixed_surface_rules = bool(strict)          # strict option: surface rules also for fixed hazards
        self.no_surface_rules = bool(no_surface_rules)
        self.ps_margin, self.ps_horizon = margin, horizon
        self.drop_zone = bool(drop_zone) or self.avoid == "zone_wait_posture"
        self.posture_map = posture_map
        self.profile = dict(plan=[], plan_near=[], posture=[], filter=[]) if profile else None
        self.log_slack = bool(log_slack)
        self.dodge = None
        self.governor = None

    def __getattr__(self, name):
        if name == "sim" or name.startswith("__"):
            raise AttributeError(name)
        return getattr(self.sim, name)

    # ------------------------------------------------------------------ testbed interface
    def attach(self, sim):
        self.sim = sim
        if sim.hazards is None:
            return
        from .dodge import DodgeLayer
        method = {"off": "off", "stop_wait": "off", "zone_wait": "off"}.get(self.avoid, "ssa")
        cfg = {}
        if self.avoid == "filter_only":
            cfg["planner"] = False
        if self.posture_map:
            cfg["posture_map"] = self.posture_map
        self.dodge = DodgeLayer(sim.model, method=method, **cfg)
        self.dodge.ground_fn = sim.ground_height
        self.dodge.profile = self.profile
        if self.avoid in ("stop_wait_posture", "zone_wait_posture"):
            self.dodge.ignore_moving = True
        if self.log_slack:
            self.dodge.log_slack = True

    def reset(self):
        self.governor = None
        if self.dodge is None:
            return
        self.dodge.reset()
        if self.avoid in ("stop_wait", "posture_speed", "stop_wait_posture"):
            from .speed_planner import PostureSpeed, StopWait
            self.governor = StopWait(self) if self.avoid in ("stop_wait", "stop_wait_posture") else PostureSpeed(self)
            if self.avoid == "posture_speed":
                self.dodge.target_source = self.governor.target
        elif self.avoid in ("zone_wait", "zone_wait_posture"):
            from .zone_wait import ZoneWait
            self.governor = ZoneWait(self, drop_zone=self.drop_zone)

    def speed(self, t, v):
        if self.dodge is not None and self.dodge.dodging:
            v = min(v, DODGE_SPEED)
        if self.governor is not None:
            v = self.governor.speed(t, v)
        return v

    def posture(self, data, cmd, t):
        if self.dodge is not None:
            self.dodge.apply(data, cmd, self.sim.hazards, t)

    def on_respawn(self):
        if self.dodge is not None:
            self.dodge.reset_posture()

    def finish(self, result):
        if self.dodge is not None:
            result.safety.update(self.dodge.summary())
        if self.governor is not None:
            result.stopped_time = float(self.governor.stopped_time)

    def status_lines(self):
        lines = [("Avoidance", self.name)]
        if self.dodge is not None:
            lines += self.dodge.status_lines()
        return lines


def make_sim(surfaces=("realsite",), mode="foresite", payload_kg=4.1, hazards="all", moving_kinds=None, seed=0,
             params=None, randomize=False, continue_after_fall=False, contact=False, grip_limit=None, pred="exact",
             pred_sigma=0.03, pred_delay=0.0, detect_range=None, **planner):
    """A testbed Simulation with the given avoidance mode ("off" = the testbed alone). `planner` takes the options of
    SiteAvoidance (strict, no_surface_rules, margin, horizon, drop_zone, posture_map, profile, log_slack)."""
    avoidance = None if internal_mode(mode) == "off" else SiteAvoidance(mode, **planner)
    return Simulation(list(surfaces), payload_kg=payload_kg, hazards=hazards, moving_kinds=moving_kinds, seed=seed,
                      params=params, randomize=randomize, continue_after_fall=continue_after_fall, contact=contact,
                      grip_limit=grip_limit, pred=pred, pred_sigma=pred_sigma, pred_delay=pred_delay,
                      detect_range=detect_range, avoidance=avoidance)


def profile_times(sim):
    """Planning and filter step times (s) of a run made with profile=True."""
    av = sim.avoidance
    return {k: np.array(v) for k, v in av.profile.items()} if av is not None and av.profile is not None else {}
