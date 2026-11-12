"""Surface rules for the fixed-hazard planner (the strict option, code name fixed_surface_rules; off by default).

Without the strict option, ForeSite (posture_speed) hands fixed (static) hazards to the look-ahead posture planner of
dodge.py, which applies no surface rules, and its replan step ("walking plans only") allows every posture on every
surface. With the strict option:
  * The fixed-hazard planner only picks postures that are allowed while walking (foresite/data/allowed_actions.json,
    the same rules ForeSite uses for moving hazards): wet slab and debris: pelvis at least 0.55 m and waist
    pitch at most 0.3 rad; ramp slope and stair steps: upright only. The rules of the current surface and of the
    next LOOK_AHEAD m of the route apply (so the robot does not walk onto debris in a deep duck).
  * The replan step keeps the surface rules (speed_planner.PostureSpeed.plan).
  * Pass check: when a fixed hazard comes into view (4 m ahead), the clearance of every posture of the grid is
    predicted for the whole pass: posture map points (with the measured sway as padding) swept along the centre
    line from 1 m before to 1 m after the hazard's capsules, the posture held all the way. The critical positions
    are the pelvis positions where an upright robot would come closer than the 12 cm margin; the allowed postures
    are those allowed while walking on every surface under those positions. If the surface rules remove postures
    there and no allowed posture reaches the margin, the robot stops in stance before the hazard's stretch and,
    after BLOCK_WAIT s, the run ends as "blocked" with the hazard and the best predicted clearance. Where the rules
    remove nothing, the planner works as without the strict option (the pass check is a few cm more pessimistic
    than measured passes).
"""
import numpy as np

from testbed.robot import CONTROL_DT
from .speed_planner import ALLOWED, MARGIN, STOP_DIST, WALK_ENVELOPE, surface_key

BLOCK_WAIT = 30.0           # s in stance before the run ends as "blocked"
LOOK_AHEAD = 1.0            # m of route ahead whose surface rules also apply to the posture choice
PASS_BEFORE, PASS_AFTER = 1.0, 1.0      # m: pelvis positions swept before / after the hazard's capsules
STRETCH_BEFORE = 1.5        # m: a hazard's stretch starts at most this far before it
STEP = 0.05                 # m between swept pelvis positions


def walk_mask(candidates, surface, nominal):
    """Postures allowed while walking on `surface` (a key of allowed_actions.json). Upright is always allowed."""
    a = ALLOWED["surfaces"].get(surface, ALLOWED["default_for_unknown_surface"])
    m = np.ones(len(candidates), bool)
    if not a.get("duck_while_walking", False):
        m[:] = False
    elif "note" in a:
        m &= ((candidates[:, 3] >= WALK_ENVELOPE["min_height"] - 1e-6)
              & (candidates[:, 2] <= WALK_ENVELOPE["max_pitch"] + 1e-6))
    m[nominal] = True
    return m


def surfaces_between(sim, x0, x1, step=0.1):
    return sorted({surface_key(sim, float(x)) for x in np.arange(x0, x1 + 1e-9, step)})


class FixedHazardRules:
    """Mask for the fixed-hazard planner, pass check and the blocked stop. Made by PostureSpeed when the strict
    option (sim.fixed_surface_rules) is on."""

    def __init__(self, sim):
        self.sim = sim
        self.pp = sim.dodge.checker
        self.nominal = self.pp.nominal_index(sim.dodge.x_nom)
        static = sorted([h for h in sim.course.hazards if not getattr(h, "moving", False)], key=lambda h: h.x)
        self.prev_x = {id(h): (static[i - 1].x if i > 0 else -np.inf) for i, h in enumerate(static)}
        self.checks = {}            # id(hazard) -> dict of the pass check
        self.block = None           # the check of the hazard that blocks the route
        self.stop_t0 = None
        self.stopped_time = 0.0

    # ------------------------------------------------------------------ posture mask
    def mask(self):
        x = self.sim.x
        m = np.ones(len(self.pp.candidates), bool)
        for s in surfaces_between(self.sim, x, x + LOOK_AHEAD):
            m &= walk_mask(self.pp.candidates, s, self.nominal)
        return m

    # ------------------------------------------------------------------ pass check
    def pass_check(self, h):
        """Predicted clearance of every posture over the whole pass of fixed hazard h (see the module text)."""
        sim, pp = self.sim, self.pp
        ends = np.array([p for c in h.capsules for p in (c.a, c.b)])
        xs = np.arange(float(ends[:, 0].min()) - PASS_BEFORE, float(ends[:, 0].max()) + PASS_AFTER + 1e-9, STEP)
        G = np.full((len(xs), len(pp.candidates)), np.inf)          # gap per pelvis position and posture
        if pp.map is not None:
            radii = sim.dodge.kin.radii
            for k, xp in enumerate(xs):
                pts = np.array([xp, 0.0, sim.floor_height(xp, 0.0)]) + pp.map   # heading frame = world (route along +x)
                for c in h.capsules:
                    ab = c.b - c.a
                    tt = np.clip(((pts - c.a) @ ab) / max(float(ab @ ab), 1e-12), 0.0, 1.0)
                    d = np.linalg.norm(pts - (c.a + tt[..., None] * ab), axis=-1)
                    G[k] = np.minimum(G[k], (d - radii[None] - c.radius - pp.pad).min(axis=1))
        critical = G[:, self.nominal] < MARGIN
        surfaces = sorted({surface_key(sim, float(x)) for x in xs[critical]})
        allowed = np.ones(len(pp.candidates), bool)
        for s in surfaces:
            allowed &= walk_mask(pp.candidates, s, self.nominal)
        clear = G.min(axis=0)
        ia = int(np.argmax(np.where(allowed, clear, -np.inf)))
        restricted = bool(allowed.sum() < len(allowed))
        stretch0 = max(h.x - STRETCH_BEFORE, 0.5 * (self.prev_x[id(h)] + h.x))
        return dict(hazard=h.label, kind=h.kind, x=round(float(h.x), 3), surfaces=surfaces,
                    critical_from=round(float(xs[critical].min()), 3) if critical.any() else None,
                    best_clearance=round(float(clear[ia]), 4), best_posture=pp.candidates[ia].round(2).tolist(),
                    best_clearance_any_posture=round(float(clear.max()), 4), n_allowed=int(allowed.sum()),
                    restricted=restricted, stretch_start=round(float(stretch0), 3),
                    passable=bool(clear[ia] >= MARGIN or not restricted))

    def update(self):
        """Run the pass check once for every fixed hazard that has come into view and is still ahead."""
        if self.block is not None:
            return
        x = self.sim.x
        for c in self.sim.hazards.active:
            h = c.owner
            if getattr(h, "moving", False) or id(h) in self.checks:
                continue
            chk = self.pass_check(h)
            chk["seen_at_x"] = round(float(x), 3)
            # a hazard whose stretch the robot is already in (only at the start point) cannot be stopped for
            chk["late"] = bool(x > chk["stretch_start"] - STOP_DIST)
            self.checks[id(h)] = chk
            if not chk["passable"] and not chk["late"] and self.block is None:
                self.block = chk

    # ------------------------------------------------------------------ speed
    def speed(self, t):
        """None: no blocked hazard ahead (the planner decides). 0.0: stop in stance before the blocked stretch."""
        self.update()
        if self.block is None:
            return None
        sim = self.sim
        stop_x = self.block["stretch_start"] - STOP_DIST - 0.05      # RPL travels about 0.22 m after the stop
        if self.stop_t0 is None and sim.x < stop_x:
            return None
        if self.stop_t0 is None:
            self.stop_t0 = t
        self.stopped_time += CONTROL_DT
        if t - self.stop_t0 >= BLOCK_WAIT and not sim.done:
            sim.result.blocked = dict(self.block, stop_x=round(float(sim.x), 3), t_stop=round(float(self.stop_t0), 2))
            sim.result.fall_reason = "blocked"
            sim.result.success = False
            sim._finish()
        return 0.0

    def summary(self):
        return sorted(self.checks.values(), key=lambda c: c["x"])
