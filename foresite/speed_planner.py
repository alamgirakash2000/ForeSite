"""ForeSite's speed and posture planner: choosing WHEN to pass, not only HOW to move.

Avoidance modes (foresite/avoidance.py; names as in the run logs):
  off           walk straight, no avoidance;
  filter_only   SPARK SSA filter only, no look-ahead posture planner (reactive);
  posture_only  the look-ahead posture planner of dodge.py + SSA filter;
  stop_wait     upright; stop in RPL stance when a moving hazard is predicted inside the margin, wait until the
                prediction is clear, then go (max wait MAX_WAIT s);
  posture_speed ForeSite: every REPLAN s, over HORIZON s, try every pair (speed plan, posture) and keep the cheapest
                pair that stays at least MARGIN away from every hazard's predicted capsules. Speed plans: keep, half,
                stop in stance, slightly faster. Postures: the measured grid (posture_map_rpl.npz) and upright. Only
                actions allowed on the current surface (foresite/data/allowed_actions.json, from the posture tests)
                are tried. The chosen posture goes to the SPARK filter (still the final safety layer on waist and
                height); the speed and walk/stance go to RPL.
  stop_wait_posture  posture_only planner and filter for the fixed hazards only, and the stop_wait rule for the
                moving hazards (upright, stop in stance while one is predicted inside the margin, at most
                MAX_WAIT s).
  zone_wait     upright; stop before the marked zone of the crane load or the excavator while it works;
                stop_wait rule for the worker and the falling object (foresite/zone_wait.py).
  zone_wait_posture  posture_only planner and filter for the fixed hazards, zone rule for the crane load, the
                excavator arm and the falling object (drop zone), stop_wait rule for the worker.
With the strict option (fixed_surface_rules), ForeSite also applies the surface rules to fixed hazards
(foresite/surface_rules.py).
Moving hazards are seen through their predict(t) (privileged, or estimated with pred="noisy"); static hazards
keep their current capsules.
"""
import json
import time
from pathlib import Path

import numpy as np

from testbed.robot import CONTROL_DT

AVOID_MODES = ("off", "filter_only", "posture_only", "stop_wait", "posture_speed", "stop_wait_posture", "zone_wait",
               "zone_wait_posture")
ALLOWED = json.loads((Path(__file__).resolve().parent / "data" / "allowed_actions.json").read_text(encoding="utf-8"))
# Look-ahead 4 s: a worker turning with a 3-6 m pipe sweeps it across the path a few seconds before reaching it.
# In testing, with a 2.5 s look-ahead the robot saw the sweep too late to stop outside it.
HORIZON, REPLAN, MARGIN, DT = 4.0, 0.2, 0.12, 0.1
# After the stop command RPL still travels 0.20-0.22 m (measured over 6 seeds, from 0.27-0.36 m/s), more
# than a smooth 0.5 m/s2 stop (0.08 m from 0.28 m/s). Stops are modelled as at least this far, over STOP_TIME.
STOP_DIST, STOP_TIME = 0.22, 0.8
MAX_WAIT = 30.0
V_MIN_WALK = 0.25           # RPL's lowest walking command (its training dead-band is 0.2 m/s)
W_DELAY, W_POSTURE, W_STICKY, W_SURFACE, W_FASTER = 1.0, 0.6, 0.3, 0.8, 0.4
# The posture tests (`python -m foresite.experiments.posture_tests`) tried ducking while walking down to pelvis
# height 0.55 m and waist pitch 0.3 rad. On surfaces where it cost a fall (marked with a note in allowed_actions.json:
# wet floor, debris), deeper ducks while walking are not tried: the planner has to stop first (ducking in stance
# tracked well on every surface).
WALK_ENVELOPE = dict(min_height=0.55, max_pitch=0.3)


def surface_key(sim, x):
    """Key into allowed_actions.json for the walking surface at route position x."""
    seg = next((s for s in sim.course.segments if s.x0 <= x < s.x1), None)
    if seg is None:
        return "flat"
    kind = seg.surface
    p = sim.course_params if hasattr(sim, "course_params") else None
    if kind == "ramp":
        run = 2.5 if p is None else p.ramp_run
        slope = (seg.x0 <= x < seg.x0 + run) or (sim.surfaces != ["realsite"] and x >= seg.x1 - run)
        return "ramp_slope" if slope else "ramp"
    if kind == "stairs":
        steps = 4 * 0.25
        on_steps = x < seg.x0 + steps or x >= seg.x1 - steps
        return "stair_steps" if on_steps else "stairs"
    return {"site": "flat", "slippery": "slippery", "debris": "debris"}.get(kind, "flat")


def _point_seg_dist(P, a, b):
    """Distance from points P (..., 3) to segment a-b."""
    ab = b - a
    t = np.clip(((P - a) @ ab) / max(float(ab @ ab), 1e-12), 0.0, 1.0)
    return np.linalg.norm(P - (a + t[..., None] * ab), axis=-1)


def hazard_forecast(field, t, times, moving_only=False):
    """Predicted capsules [(a, b, r)] for every active hazard at each future time: list over times of lists.
    moving_only: leave out static hazards."""
    near = {}
    for c in field.active:
        near.setdefault(id(c.owner), c.owner)
    out = [[] for _ in times]
    for h in near.values():
        if moving_only and not getattr(h, "moving", False):
            continue
        if getattr(h, "moving", False):
            pred = field.predictor(h)
            for k, tt in enumerate(times):
                out[k] += pred(t + tt)
        else:
            caps = [(c.a, c.b, c.radius) for c in h.capsules]
            for k in range(len(times)):
                out[k] += caps
    return out


def speed_profiles(v_now, v_nom, times, surface):
    """Distance travelled at each future time for each speed plan (accel-limited), and the plans' names."""
    plans = {"keep": v_nom, "half": max(V_MIN_WALK, 0.5 * v_nom), "stop": 0.0}
    if surface in ("flat", "ramp", "stairs"):
        plans["faster"] = min(0.6, 1.3 * v_nom)
    acc = 0.5
    out = {}
    for name, v in plans.items():
        if v == 0.0:
            d = max(STOP_DIST, v_now * v_now / (2 * acc)) if v_now > 0.05 else 0.0
            out[name] = (d * np.minimum(1.0, np.asarray(times) / STOP_TIME), v)
            continue
        s, vv, prev = [], v_now, 0.0
        for tt in times:
            dt = tt - prev
            vv = vv + np.clip(v - vv, -acc * dt, acc * dt)
            s.append((s[-1] if s else 0.0) + vv * dt)
            prev = tt
        out[name] = (np.array(s), v)
    return out


class StopWait:
    """Upright; stop in stance while a moving hazard is predicted within the margin, go when clear."""

    def __init__(self, sim):
        self.sim = sim
        self.waiting = False
        self.wait_t0 = None
        self.next_check = 0.0
        self.stopped_time = 0.0
        self.go_until = -1.0          # after a wait timed out: keep walking until then

    def speed(self, t, v_target):
        sim = self.sim
        if sim.hazards is None:
            return v_target
        if t >= self.next_check:
            self.next_check = t + REPLAN
            times = np.arange(DT, HORIZON + 1e-9, DT)
            fc = hazard_forecast(sim.hazards, t, times)
            moving = any(getattr(c.owner, "moving", False) and getattr(c.owner, "t0", None) is not None
                         for c in sim.hazards.active)
            clear = True
            if moving:
                prof = speed_profiles(max(sim.vx_cmd, 0.0), v_target, times, "flat")["keep"][0]
                clear = _clearance_upright(sim, fc, prof, times, moving_only=True) >= MARGIN
            if not clear and not self.waiting and t >= self.go_until:
                self.waiting, self.wait_t0 = True, t
            elif clear:
                self.waiting = False
            if self.waiting and t - self.wait_t0 > MAX_WAIT:
                self.waiting = False
                self.go_until = t + 10.0
        if self.waiting:
            self.stopped_time += CONTROL_DT
            return 0.0
        return v_target


def _clearance_upright(sim, forecast, s, times, moving_only=False):
    """Smallest predicted gap with the body upright, moving forward by s(t) along its heading."""
    centers = sim.dodge.kin.centers(sim.data) if sim.dodge is not None else None
    if centers is None:
        from .dodge import WaistHeightKinematics
        sim.dodge_kin = getattr(sim, "dodge_kin", None) or WaistHeightKinematics(sim.model)
        centers = sim.dodge_kin.centers(sim.data)
        radii = sim.dodge_kin.radii
    else:
        radii = sim.dodge.kin.radii
    h = _heading_vec(sim)
    best = np.inf
    for k, tt in enumerate(times):
        P = centers + s[k] * h
        for a, b, r in forecast[k]:
            best = min(best, float((_point_seg_dist(P, a, b) - radii - r).min()))
    return best


def _has_static(field):
    """True if a static hazard is among the active (nearby) hazards."""
    return any(not getattr(c.owner, "moving", False) for c in field.active)


def _heading_vec(sim):
    q = sim.data.xquat[sim.pelvis]
    yaw = np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
    return np.array([np.cos(yaw), np.sin(yaw), 0.0])


class PostureSpeed:
    """ForeSite's speed and posture planner (posture_speed in the run logs): picks (speed plan, posture) every
    REPLAN s. Used by testbed/sim.py (through SiteAvoidance.speed) for the speed and by DodgeLayer (target_source)
    for the posture target that the SPARK filter then tracks."""

    def __init__(self, sim):
        self.sim = sim
        self.dodge = sim.dodge
        self.pp = sim.dodge.checker                 # posture grid and measured map
        self.next_plan = 0.0
        self.choice = ("keep", None)                # (speed plan, posture index or None = upright)
        self.v_choice = None
        self.stopped_time = 0.0
        self.log = []
        # Options for the ablations: no surface rules, other margin, other horizon (defaults: the rules on, MARGIN,
        # HORIZON)
        self.no_rules = bool(getattr(sim, "no_surface_rules", False))
        self.margin = MARGIN if getattr(sim, "ps_margin", None) is None else float(sim.ps_margin)
        self.horizon = HORIZON if getattr(sim, "ps_horizon", None) is None else float(sim.ps_horizon)
        if self.horizon > 4.0:          # the hazards' own forecast is cached 4 s ahead: extend it
            for h in sim.course.hazards:
                if getattr(h, "moving", False):
                    h.cache_horizon = self.horizon
        self.rules = None
        if getattr(sim, "fixed_surface_rules", False):
            from .surface_rules import FixedHazardRules
            self.rules = FixedHazardRules(sim)
            sim.dodge.extra_allowed = self.rules.mask

    def _allowed(self, surface):
        a = ALLOWED["surfaces"].get(surface, ALLOWED["default_for_unknown_surface"])
        return bool(a.get("stop_and_duck", False)), bool(a.get("duck_while_walking", False)), "note" in a

    def plan(self, t, v_target):
        sim, pp, dodge = self.sim, self.pp, self.dodge
        data = sim.data
        times = np.arange(DT, self.horizon + 1e-9, DT)
        surface = surface_key(sim, sim.x)
        stop_duck_ok, walk_duck_ok, noted = self._allowed(surface)
        fc = hazard_forecast(sim.hazards, t, times)
        if not any(fc[0]):
            self.choice = ("keep", None)
            return
        ground = sim.ground_height()
        centers = dodge.kin.centers(data)
        pts, pad = pp._candidate_points(data, centers, dodge.x, ground)          # (C, N, 3) holding each posture
        radii = dodge.kin.radii
        nominal = pp.nominal_index(dodge.x_nom)
        delta = np.abs(pp.candidates - dodge.x)
        t_move = np.max((delta > 0.02) * pp.LAG + delta / pp.RATE, axis=1)          # (C,) time to reach
        dev = np.abs((pp.candidates - dodge.x_nom) / pp.SCALE).sum(axis=1)
        h = _heading_vec(sim)
        profiles = speed_profiles(max(sim.vx_cmd, 0.0), v_target, times, surface)
        prev = self.choice

        def evaluate(fcast, relax=False, walking_only=False):
            """Best feasible (plan, posture) and the best fallback. relax: while walking, every posture of the grid
            is allowed (as on flat ground), whatever the surface rules say."""
            best, best_key, fallback, fb_key = np.inf, None, -np.inf, None
            for name, (s, v) in profiles.items():
                walking = v > 0
                if walking_only and not walking:
                    continue
                ok_post = np.ones(len(pp.candidates), bool)
                if not relax and not self.no_rules:
                    if walking and not walk_duck_ok:
                        ok_post[:] = False
                    if walking and noted:
                        c = pp.candidates
                        ok_post &= ((c[:, 3] >= WALK_ENVELOPE["min_height"] - 1e-6)
                                    & (c[:, 2] <= WALK_ENVELOPE["max_pitch"] + 1e-6))
                if not walking and not stop_duck_ok and not self.no_rules:
                    ok_post[:] = False
                ok_post[nominal] = True                                                     # upright is always allowed
                clear = np.full(len(pp.candidates), np.inf)
                for k, tt in enumerate(times):
                    d = s[k] * h
                    before = (tt < t_move)[:, None, None]
                    P = np.where(before, centers[None] + d, pts + d)                          # (C, N, 3)
                    for a, b, r in fcast[k]:
                        g = (_point_seg_dist(P, a, b) - radii[None] - r - (0 if tt < 0.5 else pad)).min(axis=1)
                        clear = np.minimum(clear, g)
                delay = max(0.0, (profiles["keep"][0][-1] - s[-1]) / max(v_target, 0.1))
                cost = (W_DELAY * delay + W_FASTER * (name == "faster") + W_POSTURE * dev
                        + W_SURFACE * ((noted or relax) & walking & (not self.no_rules)) * (dev > 0.05)
                        + W_STICKY * np.array([(name, i if i != nominal else None) != prev for i in range(len(clear))]))
                cost = np.where(ok_post, cost, np.inf)
                feas = (clear >= self.margin) & ok_post
                if feas.any():
                    i = int(np.argmin(np.where(feas, cost, np.inf)))
                    if cost[i] < best:
                        best, best_key = cost[i], (name, i)
                j = int(np.argmax(np.where(ok_post, clear - 0.01 * dev, -np.inf)))
                score = clear[j] - 0.01 * dev[j] + (0.02 if name == "stop" else 0.0)
                if score > fallback:
                    fallback, fb_key = score, (name, j)
            return best_key, fb_key

        best_key, fb_key = evaluate(fc)
        key = best_key if best_key is not None else fb_key
        relaxed = False
        if key[0] == "stop" and _has_static(sim.hazards):
            # Waiting only helps if a moving hazard is in the way. If the moving hazards alone would let the robot
            # walk on, the stop comes from a static hazard, which will never move: walk on slowly with any posture
            # of the grid (the SPARK filter still keeps the margin). In testing, without this the robot waited for
            # good in front of the door header on the ramp slope, where ducking while walking was never tested.
            # Runs with moving hazards only never get here.
            mov_key, _ = evaluate(hazard_forecast(sim.hazards, t, times, moving_only=True))
            if mov_key is not None and mov_key[0] != "stop":
                # (strict option: the surface rules stay on in this replan step)
                r_key, r_fb = evaluate(fc, relax=self.rules is None, walking_only=True)
                key = r_key if r_key is not None else r_fb
                best_key = r_key
                relaxed = True
        name, i = key
        self.choice = (name, None if i == nominal else i)
        self.v_choice = profiles[name][1]
        self.log.append((round(t, 2), surface, name, None if i == nominal else pp.candidates[i].round(2).tolist(),
                         best_key is not None, relaxed))

    def speed(self, t, v_target):
        if self.sim.hazards is None:
            return v_target
        if self.rules is not None and self.rules.speed(t) is not None:
            self.stopped_time += CONTROL_DT          # stopped in stance before a fixed hazard that blocks the route
            return 0.0
        if t >= self.next_plan:
            self.next_plan = t + REPLAN
            prof = self.sim.profile
            if prof is None:
                self.plan(t, v_target)
            else:
                t0 = time.perf_counter()
                self.plan(t, v_target)
                prof["plan"].append(time.perf_counter() - t0)
                prof["plan_near"].append(bool(self.sim.hazards.active))
        name = self.choice[0]
        v = {"keep": v_target, "half": max(V_MIN_WALK, 0.5 * v_target), "stop": 0.0,
             "faster": min(0.6, 1.3 * v_target)}[name]
        if v == 0.0:
            self.stopped_time += CONTROL_DT
        return v

    def target(self, data, x, x_nom, obstacles, v_robot, ground_z=0.0):
        """DodgeLayer target_source: the chosen posture (or None = go back upright). When only static hazards are
        near (no moving one), return "planner": the posture planner of dodge.py, made and measured for static
        hazards, picks the posture; this planner still sets the speed (in testing on the full route, the coarser
        posture choice here touched about one static hazard per run). Runs with moving hazards only never get
        here."""
        owners = {id(c.owner): c.owner for c in obstacles}
        if owners and not any(getattr(h, "moving", False) for h in owners.values()):
            return "planner"
        i = self.choice[1]
        if i is None:
            return None
        return self.pp.candidates[i].copy(), 0.0
