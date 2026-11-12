"""One run of an experiment: a job (a dict) in, one row (a dict) out.

Tests (job["test"]):
  walk     one test surface without hazards (job["kind"] = surface), randomized start
  moving   one moving hazard per run (job["kind"]: crane, worker, arm, falling) on the site from x = 27 m, or at
           another place on the route (job["place"]: apron, ramp, stairs, wet, debris)
  fixed    the fixed hazards from x = 11.6 m (after the steel lintel B) to the drop-off
  route    the full 44 m route with the 11 fixed and 4 moving hazards
Every run uses randomize=True, continue_after_fall=True and decor=0 (no decoration: identical physics, half the RAM).
"""
import os
import time

import numpy as np

PLACES = {"apron": 1.0, "ramp": 6.0, "stairs": 11.7, "wet": 30.0, "debris": 34.5}   # start x for each place
MOVING_START = 27.0          # m: 5 m before the first moving hazard
FIXED_START = 11.6           # m: on the deck just past the steel lintel B
GRIP = 2 * 3.0 * 9.81        # N per hand: twice the weight of the 3 kg rated load of one G1 EDU arm
WALKWAY = 0.75               # m: half width of the walkway strip along the route
STRIP_PAD = 0.3              # m: the worker's path strip is its body radius plus this
SEVERITY = {"none": 0, "graze": 1, "stumble, recovered": 2, "box dropped": 3, "fall": 4, "fall from height": 5}
STANCE_MAP = "foresite/data/posture_map_rpl_stance.npz"
ROOT = __import__("pathlib").Path(__file__).resolve().parents[2]


def finite(v):
    v = float(v)
    return v if np.isfinite(v) else None


def run_one(job):
    """Run a job; a run that fails with an error becomes a row with an "error" entry, so a batch never stops."""
    try:
        return _run_one(job)
    except Exception as e:
        import traceback
        return dict(job, error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-1500:], hit=False,
                    success=False, falls=0, time=float("nan"), stopped=0.0, wall=0.0)


def make_sim(job):
    import warnings
    warnings.filterwarnings("ignore")
    if job.get("floor_fix"):
        os.environ["FORESITE_FLOOR_FIX"] = "1"        # read when the scene is built (testbed/contact.py)
    from foresite.avoidance import make_sim as make
    from testbed import SurfaceParams
    test = job["test"]
    if test == "walk":
        return make([job["kind"]], mode="off", payload_kg=job.get("payload", 4.1), hazards="off", seed=job["seed"],
                    randomize=True)
    kw = dict(mode=job["mode"], payload_kg=job.get("payload", 4.1), seed=job["seed"], randomize=True,
              continue_after_fall=True, pred=job.get("pred", "exact"), pred_sigma=job.get("sigma", 0.03),
              pred_delay=job.get("delay", 0.0), detect_range=job.get("detect"))
    if job["mode"] not in ("off",):
        kw.update(strict=bool(job.get("strict")), no_surface_rules=bool(job.get("no_surface_rules")),
                  margin=job.get("margin"), horizon=job.get("horizon"), drop_zone=bool(job.get("drop_zone")),
                  profile=bool(job.get("profile")), log_slack=job.get("log") == "slack")
        if job.get("posture_map") == "stance":
            kw["posture_map"] = str(ROOT / STANCE_MAP)
    if job.get("contact"):
        kw.update(contact=True, grip_limit=job.get("grip", GRIP))
    if test == "route":
        return make(["realsite"], hazards="all", params=SurfaceParams(decor=0), **kw)
    if test == "fixed":
        return make(["realsite"], hazards="static", params=SurfaceParams(start_x=FIXED_START, decor=0), **kw)
    place = job.get("place", "default")
    params = (SurfaceParams(start_x=MOVING_START, decor=0) if place == "default"
              else SurfaceParams(start_x=PLACES[place], moving_at=place, decor=0))
    return make(["realsite"], hazards="moving", moving_kinds=[job["kind"]], params=params, **kw)


def run_loop(sim, hook=None, after_done=None):
    """Like sim.run_headless(), with an optional read-only hook after every control step."""
    limit = sim.time_limit()
    while not sim.done and sim.t < limit:
        sim.control_step()
        if hook is not None:
            hook(sim)
    if not sim.done:
        sim.result.fall_reason = "timeout"
        seg = sim.current_segment()
        sim.result.fall_segment = seg.name if seg else "connector"
        sim._finish()
    if after_done is not None:
        after_done(sim)
    return sim.result


def _run_one(job):
    t0 = time.perf_counter()
    sim = make_sim(job)
    if job["test"] == "walk":
        r = sim.run_headless()
        return dict(job, success=bool(r.success), falls=int(r.falls), fall_reason=r.fall_reason,
                    time=float(r.time), speed=finite(r.segment_speeds.get(job["kind"], np.nan)),
                    payload_dropped=bool(r.payload_dropped), wall=time.perf_counter() - t0)
    hook, extra, after = None, {}, None
    if job.get("log") == "slack":
        hook, extra = slack_logger(sim)
    elif job.get("log") == "worker":
        hook, extra = worker_logger(sim)
    elif job.get("log") == "harm":
        hook, extra, after = harm_logger(sim)
    elif job.get("detect") is not None:
        hook, extra = detect_logger(sim)
    r = run_loop(sim, hook, after)
    hz = sim.course.hazards
    out = dict(job, success=bool(r.success), falls=int(r.falls), fall_reason=r.fall_reason, time=float(r.time),
               stopped=float(r.stopped_time), payload_dropped=bool(r.payload_dropped), blocked=r.blocked or None,
               fall_x=finite(r.fall_x), wall=time.perf_counter() - t0)
    if job["test"] in ("route", "fixed"):
        mv = [h for h in hz if getattr(h, "moving", False)]
        st = [h for h in hz if not getattr(h, "moving", False)]
        gaps = [h.min_gap for h in hz if np.isfinite(h.min_gap)]
        out.update(hit=any(h.hit for h in hz), hits=int(sum(h.hit for h in hz)),
                   hits_static=int(sum(h.hit for h in st)), hits_moving=int(sum(h.hit for h in mv)),
                   n_static=len(st), n_moving=len(mv), hit_labels=[h.label for h in hz if h.hit],
                   min_gap=float(min(gaps)) if gaps else None)
    else:
        h = [h for h in hz if getattr(h, "moving", False)][0]
        out.update(hit=bool(h.hit), hit_label=h.hit_label, min_gap=finite(h.min_gap),
                   variant={k: (float(v) if isinstance(v, (np.floating, np.integer)) else v)
                            for k, v in h.params.items() if isinstance(v, (int, float, str, np.floating, np.integer))})
    out["hazards"] = {h.label: dict(x=round(float(h.x), 2), kind=h.kind, moving=bool(getattr(h, "moving", False)),
                                    hit=bool(h.hit), hit_label=h.hit_label, min_gap=finite(h.min_gap),
                                    peak=[round(float(v), 2) for v in h.peak])
                      for h in (sim.hazards.reached_hazards() if sim.hazards is not None else [])}
    av = sim.avoidance
    if av is not None and av.avoid in ("zone_wait", "zone_wait_posture") and av.governor is not None:
        out["zones"] = av.governor.summary()
    if av is not None and av.fixed_surface_rules and getattr(av.governor, "rules", None) is not None:
        out["pass_checks"] = av.governor.rules.summary()
    if job.get("contact"):
        ev = r.contact_events
        worst = max(ev, key=lambda e: SEVERITY[e["outcome"]]) if ev else None
        out.update(touched=bool(ev), outcome=worst["outcome"] if worst else "none",
                   part=worst["part"] if worst else None, peak_force=max((e["peak_force"] for e in ev), default=0.0),
                   impulse=sum(e["impulse"] for e in ev), rel_speed=worst["rel_speed"] if worst else None, events=ev,
                   grip_broken=r.grip_broken_t >= 0, grip_broken_t=float(r.grip_broken_t),
                   grip_peak=float(r.grip_peak), unstable=bool(r.unstable))
    if job.get("profile") and av is not None and av.profile is not None:
        prof = av.profile
        out["profile_ms"] = {k: [round(1000 * float(x), 3) for x in v] for k, v in prof.items() if k != "plan_near"}
        out["profile_ms"]["plan_near"] = [bool(x) for x in prof["plan_near"]]
    out.update({k: (v() if callable(v) else v) for k, v in extra.items()})
    return out


# ------------------------------------------------------------------ loggers (they only read the simulation)
def slack_logger(sim):
    """Steps in which the safety filter needed its slack, and the smallest body gap then."""
    rec = dict(steps=0, slack_steps=[], filter_steps=0)

    def hook(s):
        d = s.avoidance.dodge if s.avoidance is not None else None
        rec["steps"] += 1
        if d is None:
            return
        gaps = s.meter.last_gaps
        g = float(np.min(gaps)) if gaps is not None and len(gaps) and np.isfinite(np.min(gaps)) else None
        if d.last_n_constraints:
            rec["filter_steps"] += 1
        if d.last_slack > 1e-6:
            rec["slack_steps"].append((round(s.t, 2), float(d.last_slack), g))
    return hook, dict(slack=lambda: dict(steps=rec["steps"], filter_steps=rec["filter_steps"],
                                         n_slack_steps=len(rec["slack_steps"]),
                                         max_slack=max((x[1] for x in rec["slack_steps"]), default=0.0),
                                         min_gap_at_slack=min((x[2] for x in rec["slack_steps"] if x[2] is not None),
                                                              default=None),
                                         slack_steps=rec["slack_steps"]))


def detect_logger(sim):
    """When each moving hazard was first seen, the robot position then and the horizontal distance."""
    from testbed.hazards import _horizontal_dist
    rec = {}

    def hook(s):
        for h in s.course.hazards:
            if getattr(h, "moving", False) and id(h) in s.hazards.detected and h.label not in rec:
                p = s.data.xpos[s.pelvis]
                rec[h.label] = dict(t=round(s.t, 2), robot_x=round(float(p[0]), 3), started=h.t0 is not None,
                                    dist=round(_horizontal_dist(h, p[0], p[1]), 3))
    return hook, dict(detected=lambda: rec)


def worker_logger(sim):
    """Smallest gap to the worker's body, and time the robot spends inside the strip the worker walks through."""
    h = [h for h in sim.course.hazards if getattr(h, "moving", False) and h.kind == "worker"][0]
    path = h._xy                                   # planned path of the worker's body (2 cm steps)
    half = h._loc[1][2] + STRIP_PAD                # body capsule radius + 0.3 m
    rec = dict(min_body_gap=np.inf, t_in_strip=0.0, t_stand_in_strip=0.0, t_in_strip_ahead=0.0,
               t_stand_in_strip_ahead=0.0, first_in=None)
    dt = 0.02

    def hook(s):
        c = s.meter.body.centers(s.data)
        rad = s.meter.body.radii
        for cap in h.capsules[1:]:                 # body and head, not the carried object
            ab = cap.b - cap.a
            tt = np.clip(((c - cap.a) @ ab) / max(float(ab @ ab), 1e-12), 0.0, 1.0)
            g = np.linalg.norm(c - (cap.a + tt[:, None] * ab), axis=1) - rad - cap.radius
            rec["min_body_gap"] = min(rec["min_body_gap"], float(g.min()))
        dxy = np.linalg.norm(c[:, None, :2] - path[None, :, :], axis=2) - rad[:, None]
        inside = dxy.min() < half
        stand = s.cmd.vx < 0.05
        k = 0 if h.t0 is None else min(len(path) - 1, int((s.t - h.t0) / 0.02))   # the path not walked yet
        ahead = dxy[:, k:].min() < half if k < len(path) else False
        rec["t_in_strip"] += dt * inside
        rec["t_stand_in_strip"] += dt * (inside and stand)
        rec["t_in_strip_ahead"] += dt * ahead
        rec["t_stand_in_strip_ahead"] += dt * (ahead and stand)
        if inside and rec["first_in"] is None:
            rec["first_in"] = round(s.t, 2)
    return hook, dict(worker=lambda: {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v)
                                      for k, v in rec.items()} | dict(path=h.params["path"], strip_half_width=half))


def harm_logger(sim):
    """Where a dropped box comes to rest, and where the pelvis ends after each fall."""
    import mujoco
    m, d = sim.model, sim.data
    box = sim.payload
    rec = dict(t_drop=None, box_rest=None, box_status="no drop", falls_end=[], _last=None, _still=0.0, _resp_seen=None)
    dt = 0.02

    def box_step(s, t):
        p = d.xpos[box].copy()
        if rec["_last"] is not None:
            v = np.linalg.norm(p - rec["_last"]) / dt
            rec["_still"] = rec["_still"] + dt if v < 0.05 else 0.0
            if rec["_still"] >= 0.5 and rec["box_rest"] is None:
                rec["box_rest"] = dict(x=round(float(p[0]), 3), y=round(float(p[1]), 3), z=round(float(p[2]), 3),
                                       floor=round(float(s.floor_height(p[0], p[1])), 3),
                                       on_walkway=bool(abs(p[1]) <= WALKWAY),
                                       t_rest=round(t - 0.5, 2), after_drop=round(t - 0.5 - rec["t_drop"], 2))
                rec["box_status"] = "rest"
        rec["_last"] = p

    def hook(s):
        r = s.result
        mon = s.monitor
        if rec["t_drop"] is None and (r.payload_dropped or (mon is not None and mon.grip_broken_t is not None)):
            rec["t_drop"] = round(s.t, 2)
            rec["box_status"] = "falling"
        if rec["t_drop"] is not None and rec["box_rest"] is None:
            box_step(s, s.t)
        if s.respawn_at is not None and s.t + dt >= s.respawn_at - 1e-9 and rec["_resp_seen"] != s.respawn_at:
            p = d.xpos[s.pelvis]                     # pelvis at the end of a fall: the last step before the respawn
            rec["falls_end"].append(dict(t=round(s.t, 2), x=round(float(p[0]), 3), y=round(float(p[1]), 3),
                                         z=round(float(p[2]), 3), on_walkway=bool(abs(p[1]) <= WALKWAY)))
            rec["_resp_seen"] = s.respawn_at
            if rec["t_drop"] is not None and rec["box_rest"] is None:
                rec["box_status"] = "moved by the respawn before it came to rest"
                rec["box_rest"] = dict(x=round(float(d.xpos[box][0]), 3), y=round(float(d.xpos[box][1]), 3),
                                       z=round(float(d.xpos[box][2]), 3), on_walkway=bool(abs(d.xpos[box][1]) <= WALKWAY),
                                       t_rest=None, after_drop=None)

    def after(s):
        # after the end of the run the physics runs on (the robot holds its last action) for up to 10 s, so that a
        # dropped box can come to rest, and for 1.5 s after a fall that ended the run
        t = s.t
        need_fall = s.result.falls > len(rec["falls_end"])
        k = 0
        while k < int(10.0 / dt) and ((rec["t_drop"] is not None and rec["box_rest"] is None)
                                      or (need_fall and k < int(1.5 / dt))):
            for _ in range(s.decimation):
                s.ctl.apply_torques(d)
                mujoco.mj_step(m, d)
            k += 1
            t += dt
            if rec["t_drop"] is not None and rec["box_rest"] is None:
                box_step(s, t)
        if need_fall:
            p = d.xpos[s.pelvis]
            rec["falls_end"].append(dict(t=round(t, 2), x=round(float(p[0]), 3), y=round(float(p[1]), 3),
                                         z=round(float(p[2]), 3), on_walkway=bool(abs(p[1]) <= WALKWAY),
                                         note="the run ended at this fall; pelvis up to 1.5 s later"))
        if rec["t_drop"] is not None and rec["box_rest"] is None:
            rec["box_status"] = "still moving 10 s after the end of the run"
    return hook, dict(harm=lambda: {k: v for k, v in rec.items() if not k.startswith("_")}), after
