"""Posture tracking tests with the box: how well the walking policy holds a commanded duck when it first stops in
stance, and when it keeps walking. They set the surface rules (Section 4.3, Fig. A.1) and give the evasion chart
(Table 3).

Each trial walks at 0.3 m/s onto the test surface, then
  stance    stops in stance (1 s), ramps to the commanded pelvis height and waist pitch (0.5 s), holds them (2 s),
            rises (0.5 s), stands (0.5 s) and walks on to the goal
  walking   ramps, holds and rises in the same way while it keeps walking at 0.3 m/s
  control   walks through the same stretch without a duck (reference for the upright height)
Surfaces: flat deck, ramp top, stair landing, wet slab and debris (the landings are 2 m long for the test).

    python -m foresite.experiments.posture_tests surface_rules --workers 6   # 0.55 m and 0.3 rad, 10 seeds
    python -m foresite.experiments.posture_tests surface_rules --write-rules # also rewrite foresite/data/allowed_actions.json
    python -m foresite.experiments.posture_tests evasion_chart --workers 6   # six postures x boxes of 0, 2, 4.1 kg
"""
import argparse
import json
import time
from multiprocessing import Pool

import numpy as np

from .run import RUNS
from .runner import ROOT

SURFACES = ["flat", "ramp", "stairs", "slippery", "debris"]
MODES = ["stance", "walking", "control"]
V_TEST = 0.3
T_STOP, T_RAMP, T_HOLD, T_PAUSE = 1.0, 0.5, 2.0, 0.5
SETTLE_H, SETTLE_P = 0.02, 0.05      # settle bands: 2 cm of height, 0.05 rad of waist pitch
CHART = [(0.65, 0.0), (0.55, 0.0), (0.45, 0.0), (0.75, 0.3), (0.55, 0.3), (0.45, 0.5)]   # (height, pitch) commands
RULES = {"stop_and_duck": ("stance", 0.03), "duck_while_walking": ("walking", 0.05)}
APPLIES_TO = {"flat": "flat deck, concrete slab, compacted dirt, corridor, staging area",
              "ramp": "ramp top landing (the flat part at the top of the ramp)",
              "stairs": "stair landing (the flat part between the flights)",
              "slippery": "wet slab (friction 0.25)", "debris": "debris zone"}


def experiment_jobs(name):
    if name == "surface_rules":
        return [dict(surface=s, mode=m, seed=i, height=0.55, pitch=0.3, payload=4.1)
                for s in SURFACES for m in MODES for i in range(10)]
    return [dict(surface=s, mode=m, seed=i, height=h, pitch=p, payload=b)
            for b in (0.0, 2.0, 4.1) for h, p in CHART for s in SURFACES for m in ("stance", "walking")
            for i in range(5)]


def make_sim_class():
    import mujoco

    from testbed import Simulation
    from testbed.robot import CONTROL_DT
    from testbed.sim import ACCEL, SPEED_OVERRIDES

    class ManeuverSim(Simulation):
        def setup(self, mode, h_cmd, p_cmd):
            self.mode, self.h_cmd, self.p_cmd = mode, h_cmd, p_cmd
            seg = self.course.segments[0]
            if seg.name == "ramp":
                landing = seg.x0 + self.course_params.ramp_run
                self.x_slow, self.x_trig = landing - 0.1, landing + 0.4
            elif seg.name == "stairs":
                landing = seg.x0 + self.course_params.stair_steps * self.course_params.stair_tread
                self.x_slow, self.x_trig = landing, landing + 0.5
            else:
                self.x_slow, self.x_trig = seg.x0 + 0.5, seg.x0 + 1.0
            self.phase, self.t_phase = "approach", 0.0
            self.log = []
            self.fall_phase = ""
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "waist_pitch_joint")
            self.wp_adr = self.model.jnt_qposadr[jid]
            self.nom_h = self.cmd.height

        def _set_phase(self, p):
            self.phase, self.t_phase = p, self.t

        def _nominal_command(self):
            seg = self.current_segment()
            x = self.x
            el = self.t - self.t_phase
            if self.phase == "approach" and x >= self.x_trig and self.t >= self.walk_after:
                self._set_phase({"stance": "stop", "walking": "down", "control": "hold"}[self.mode])
            elif self.phase == "stop" and el >= T_STOP:
                self._set_phase("down")
            elif self.phase == "down" and el >= T_RAMP:
                self._set_phase("hold")
            elif self.phase == "hold" and el >= T_HOLD + (T_RAMP if self.mode == "control" else 0.0):
                self._set_phase("go" if self.mode == "control" else "up")
            elif self.phase == "up" and el >= T_RAMP:
                self._set_phase("pause" if self.mode == "stance" else "go")
            elif self.phase == "pause" and el >= T_PAUSE:
                self._set_phase("go")
            el = self.t - self.t_phase
            frac = {"down": min(1.0, el / T_RAMP), "hold": 1.0, "up": max(0.0, 1.0 - el / T_RAMP)}.get(self.phase, 0.0)
            if self.mode == "control":
                frac = 0.0
            self.cmd.height = self.nom_h + frac * (self.h_cmd - self.nom_h)
            self.cmd.waist_pitch = frac * self.p_cmd
            if self.t < self.walk_after or x >= self.course.x_goal:
                target = 0.0
            elif self.phase in ("stop", "pause") or (self.mode == "stance" and self.phase in ("down", "hold", "up")):
                target = 0.0
            elif self.phase == "approach" and x < self.x_slow:
                target = SPEED_OVERRIDES.get(seg.name, seg.vx) if seg else 0.5
            elif self.phase == "go":
                target = SPEED_OVERRIDES.get(seg.name, seg.vx) if seg else 0.5
            else:
                target = V_TEST
            if target == 0.0 and self.phase != "approach":
                self.vx_cmd = 0.0                       # stance right away
            elif self.vx_cmd > target:
                self.vx_cmd = target                    # slow down to the test speed right away
            else:
                self.vx_cmd += min(target - self.vx_cmd, ACCEL * CONTROL_DT)
            self.cmd.vx = self.vx_cmd
            if 0 < self.cmd.vx < 0.1 and target > 0:
                self.cmd.vx = 0.1 + 1e-3
            y = self.data.xpos[self.pelvis][1]
            self.cmd.heading = float(np.clip(-2.0 * y, -0.45, 0.45))

        def control_step(self):
            was_done = self.done
            super().control_step()
            if was_done:
                return
            p = self.data.xpos[self.pelvis]
            v = self.data.qvel[:2]
            self.log.append((self.t, self.phase, float(p[0]), float(p[1]), float(p[2] - self.ground_height()),
                             float(self.data.qpos[self.wp_adr]), float(np.hypot(*v))))
            if self.result.fell and not self.fall_phase:
                self.fall_phase = self.phase

    return ManeuverSim


def run_trial(job):
    import warnings
    warnings.filterwarnings("ignore")
    from testbed import SurfaceParams
    ManeuverSim = make_sim_class()
    params = SurfaceParams(ramp_top=2.0, stair_landing=2.0)
    t0 = time.perf_counter()
    sim = ManeuverSim([job["surface"]], payload_kg=job["payload"], hazards="off", seed=job["seed"], params=params,
                      randomize=True)
    sim.setup(job["mode"], job["height"], job["pitch"])
    r = sim.run_headless()
    log = sim.log
    ph = np.array([row[1] for row in log])
    arr = np.array([[row[0], row[2], row[3], row[4], row[5], row[6]] for row in log])   # t x y h pitch speed
    out = dict(job, success=bool(r.success), fell=bool(r.fell), fall_reason=r.fall_reason, fall_phase=sim.fall_phase,
               wall=time.perf_counter() - t0)
    hold = ph == "hold"
    appr = (ph == "approach") & (arr[:, 1] > sim.x_slow - 1.0) & (arr[:, 1] < sim.x_trig)
    out["h_walk_nominal"] = float(arr[appr, 3].mean()) if appr.any() else None
    if hold.any():
        h_target = sim.nom_h if job["mode"] == "control" else job["height"]
        p_target = 0.0 if job["mode"] == "control" else job["pitch"]
        h, wp = arr[hold, 3], arr[hold, 4]
        out.update(hold_complete=bool(hold.sum() >= int(T_HOLD / 0.02) - 1),
                   h_mean=float(h.mean()), h_err=float(np.abs(h - h_target).mean()), h_bias=float((h - h_target).mean()),
                   pitch_mean=float(wp.mean()), pitch_err=float(np.abs(wp - p_target).mean()),
                   hold_speed=float(arr[hold, 5].mean()),
                   hold_drift=float(np.hypot(arr[hold, 1][-1] - arr[hold, 1][0], arr[hold, 2][-1] - arr[hold, 2][0])))
        # settle time: from the start of the command ramp until height and pitch stay inside their bands
        start = np.where(ph == ("hold" if job["mode"] == "control" else "down"))[0][0]
        end = np.where(hold)[0][-1]
        ok = (np.abs(arr[start:end + 1, 3] - h_target) <= SETTLE_H) & (np.abs(arr[start:end + 1, 4] - p_target) <= SETTLE_P)
        bad = np.where(~ok)[0]
        if len(bad) == 0:
            out["settle"] = 0.0
        elif bad[-1] < len(ok) - 1:
            out["settle"] = float(arr[start + bad[-1] + 1, 0] - arr[start, 0])
        else:
            out["settle"] = None
    return out


def allowed_actions(rows):
    """Surface rules from the surface_rules runs: a surface allows a duck after a stop when at least 9 tested trials
    (and 90 %) end without a fall and the mean height error is at most 3 cm, and a duck while walking under the same
    count with an error of at most 5 cm. A trial that fell before the duck started did not test it."""
    out = {"_about": "Surface rules made by python -m foresite.experiments.posture_tests surface_rules --write-rules. "
                     "Pelvis height 0.55 m and waist pitch 0.3 rad held 2 s, 4.1 kg box. Errors in m and rad, "
                     "settle times in s.",
           "rules": {"stop_and_duck": "tested trials without a fall >= 9 and >= 90 %, mean height error <= 0.03 m",
                     "duck_while_walking": "tested trials without a fall >= 9 and >= 90 %, mean height error <= 0.05 m"},
           "default_for_unknown_surface": {"stop_and_duck": False, "duck_while_walking": False},
           "surfaces": {}}
    for s in SURFACES:
        entry = {"applies_to": APPLIES_TO[s]}
        for action, (mode, max_err) in RULES.items():
            rs = [r for r in rows if r["surface"] == s and r["mode"] == mode]
            tested = [r for r in rs if not (r["fell"] and r["fall_phase"] == "approach")]
            ok = [r for r in tested if not r["fell"]]
            held = [r for r in tested if "h_err" in r]
            h_err = sum(r["h_err"] for r in held) / max(1, len(held))
            p_err = sum(r["pitch_err"] for r in held) / max(1, len(held))
            settle = [r["settle"] for r in held if r.get("settle") is not None]
            entry[action] = bool(len(ok) >= 9 and len(ok) >= 0.9 * len(tested) and h_err <= max_err)
            entry[action + "_evidence"] = dict(trials=len(rs), tested=len(tested), no_fall=len(ok),
                                               mean_height_error=round(h_err, 4), mean_pitch_error=round(p_err, 4),
                                               mean_settle_time=round(sum(settle) / len(settle), 2) if settle else None,
                                               settled=f"{len(settle)}/{len(held)}")
        walk = entry["duck_while_walking_evidence"]
        if walk["no_fall"] < walk["tested"]:
            entry["note"] = (f"{walk['tested'] - walk['no_fall']} of {walk['tested']} walking ducks ended in a fall "
                             "shortly after rising. Allowed by the rule, but walking postures here are limited.")
        out["surfaces"][s] = entry
    for name, where in (("ramp_slope", "the sloped part of a ramp"), ("stair_steps", "on the steps of a stair")):
        out["surfaces"][name] = {"applies_to": where, "stop_and_duck": False, "duck_while_walking": False,
                                 "note": "Not tested, so not allowed."}
    return out


def main():
    ap = argparse.ArgumentParser(prog="python -m foresite.experiments.posture_tests", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment", choices=["surface_rules", "evasion_chart"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, help="only the first N trials")
    ap.add_argument("--out", help="output file (default foresite/results/runs/<experiment>.jsonl)")
    ap.add_argument("--write-rules", action="store_true",
                    help="surface_rules: write foresite/data/allowed_actions.json from the runs")
    a = ap.parse_args()
    jobs = [dict(j, experiment=a.experiment) for j in experiment_jobs(a.experiment)][:a.limit]
    t0 = time.time()
    rows = []
    with Pool(a.workers, maxtasksperchild=6) as pool:
        for r in pool.imap_unordered(run_trial, jobs):
            rows.append(r)
            print(f"[{len(rows):3d}/{len(jobs)}] {r['surface']:8s} {r['mode']:7s} h {r['height']} p {r['pitch']} "
                  f"box {r['payload']} seed {r['seed']} {'FELL in ' + r['fall_phase'] if r['fell'] else 'ok'} "
                  f"({(time.time() - t0) / 60:.1f} min)", flush=True)
    rows.sort(key=lambda r: (r["payload"], CHART.index((r["height"], r["pitch"])) if (r["height"], r["pitch"]) in CHART
                             else -1, SURFACES.index(r["surface"]), MODES.index(r["mode"]), r["seed"]))
    out = a.out or RUNS / f"{a.experiment}.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print("wrote", out)
    if a.write_rules and a.experiment == "surface_rules":
        dst = ROOT / "foresite" / "data" / "allowed_actions.json"
        dst.write_text(json.dumps(allowed_actions(rows), indent=1) + "\n", encoding="utf-8")
        print("wrote", dst)


if __name__ == "__main__":
    main()
