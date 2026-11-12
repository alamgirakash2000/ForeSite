"""Check that the code reproduces the stored runs exactly: reruns a sample of the logged runs and compares them.

    python -m foresite.experiments.check            # about 5 minutes on 4 processes; exit code 0 when all match

The simulation is deterministic: the same code, MuJoCo 3.17 and the same job give the same row on any run of it.
"""
import json
import sys
from multiprocessing import Pool

from .posture_tests import run_trial
from .run import load
from .runner import run_one

SAMPLE = [  # (experiment, fields that pick the stored row, fields compared)
    ("moving_hazards", dict(kind="crane", mode="foresite", seed=0), ("hit", "min_gap", "time", "stopped", "falls")),
    ("moving_hazards", dict(kind="worker", mode="stop_wait", seed=3), ("hit", "min_gap", "time", "stopped", "falls")),
    ("moving_hazards", dict(kind="arm", mode="zone_wait", seed=5), ("hit", "min_gap", "time", "stopped", "falls")),
    ("moving_hazards", dict(kind="falling", mode="off", seed=21), ("hit", "min_gap", "time", "stopped", "falls")),
    ("hazard_data", dict(kind="crane", mode="foresite", seed=4, sigma=0.06), ("hit", "min_gap", "time", "stopped")),
    ("contact", dict(kind="crane", mode="off", seed=7, grip=58.86, floor_fix=None),
     ("outcome", "peak_force", "time", "falls")),
    ("fixed_hazards", dict(mode="foresite", seed=0, strict=True), ("hits_static", "min_gap", "time", "falls")),
    ("walking", dict(kind="stairs", payload=4.1, seed=5), ("success", "time", "falls")),
    ("surface_rules", dict(surface="slippery", mode="walking", seed=2), ("fell", "h_mean", "pitch_mean")),
]
JOB_DROP = {"success", "falls", "fall_reason", "time", "stopped", "payload_dropped", "blocked", "fall_x", "wall", "hit",
            "hit_label", "min_gap", "variant", "hazards", "zones", "touched", "outcome", "part", "peak_force",
            "impulse", "rel_speed", "events", "grip_broken", "grip_broken_t", "grip_peak", "unstable", "hits",
            "hits_static", "hits_moving", "n_static", "n_moving", "hit_labels", "pass_checks", "speed", "fell",
            "fall_phase", "h_walk_nominal", "hold_complete", "h_mean", "h_err", "h_bias", "pitch_mean", "pitch_err",
            "hold_speed", "hold_drift", "settle", "fall_segment", "safety"}


def pick(experiment, sel):
    for r in load(experiment):
        if all((r.get(k) is None) if v is None else (abs(r.get(k, -1) - v) < 0.01 if isinstance(v, float)
                                                     else r.get(k) == v) for k, v in sel.items()):
            return r
    raise SystemExit(f"no stored {experiment} run with {sel}")


def rerun(item):
    experiment, row = item
    job = {k: v for k, v in row.items() if k not in JOB_DROP}
    return run_trial(job) if experiment == "surface_rules" else run_one(job)


def main():
    stored = [pick(e, sel) for e, sel, _ in SAMPLE]
    with Pool(4, maxtasksperchild=1) as pool:
        new = pool.map(rerun, [(e, r) for (e, _, _), r in zip(SAMPLE, stored)])
    bad = 0
    for (e, sel, keys), old, now in zip(SAMPLE, stored, new):
        diff = [(k, old.get(k), now.get(k)) for k in keys if old.get(k) != now.get(k)]
        print(f"{e:15s} {json.dumps(sel):70s} {'IDENTICAL' if not diff else 'DIFFERENT ' + str(diff)}")
        bad += bool(diff)
    print("ALL IDENTICAL" if not bad else f"{bad} DIFFERENT")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
