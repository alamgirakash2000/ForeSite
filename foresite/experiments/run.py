"""Run an experiment of the paper and write one row per run to foresite/results/runs/<experiment>.jsonl.

    python -m foresite.experiments.run --list                       # experiments and their number of runs
    python -m foresite.experiments.run moving_hazards --workers 6   # one experiment
    python -m foresite.experiments.run moving_hazards --limit 4 --out test.jsonl   # a quick try

Every run gets a fresh process (about 0.8 GB of RAM each). The rows written so far are kept in <out>.partial.jsonl
while the experiment runs. Then build the tables with python -m foresite.experiments.make_tables.
"""
import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

from .runner import GRIP, ROOT, run_one

RUNS = ROOT / "foresite" / "results" / "runs"
KINDS = ["crane", "worker", "arm", "falling"]
WALK_SURFACES = {"flat": 10, "ramp": 10, "slippery": 10, "debris": 10, "stairs": 20}   # surface -> seeds
S20, S10 = range(20), range(10)


def moving(kind, mode, seed, **kw):
    return dict(test="moving", kind=kind, mode=mode, seed=seed, payload=kw.pop("payload", 4.1),
                place=kw.pop("place", "default"), pred=kw.pop("pred", "exact"), **kw)


def walking():
    """Section 5.2, Fig. 6: test surfaces without hazards, boxes of 0, 2, 4.1 and 6 kg."""
    return [dict(test="walk", kind=s, mode="off", payload=p, seed=i)
            for p in (0.0, 2.0, 4.1, 6.0) for s, n in WALK_SURFACES.items() for i in range(n)]


def fixed_hazards():
    """Section 5.3, Table A.2: fixed hazards from the ramp top to the drop-off, 5 settings."""
    jobs = [dict(test="fixed", kind="static", mode=m, seed=i) for m in ("off", "posture_only", "foresite") for i in S20]
    jobs += [dict(test="fixed", kind="static", mode="foresite", strict=True, seed=i) for i in S20]
    jobs += [dict(test="fixed", kind="static", mode="foresite", posture_map="stance", seed=i) for i in S20]
    return jobs


def moving_hazards():
    """Section 5.4, Table 4, Fig. 9: one moving hazard per run, 6 modes, new seeds, drop zone."""
    jobs = [moving(k, m, i) for m in ("off", "filter_only", "posture_only", "stop_wait", "zone_wait", "foresite")
            for k in KINDS for i in S20]
    jobs += [moving(k, m, i) for m in ("off", "stop_wait", "foresite") for k in KINDS for i in range(20, 40)]
    jobs += [moving("falling", "zone_wait", i, drop_zone=True) for i in S20]
    return jobs


def contact():
    """Section 5.5, Table 5, Fig. 12: physical contact, floor check and grip limit check.

    The floor check repeats the runs with floors that also stop the dropped box and the falling object; the grip
    check halves and doubles the grip limit without avoidance."""
    jobs = [moving(k, m, i, contact=True, grip=GRIP) for m in ("off", "stop_wait", "foresite") for k in KINDS
            for i in S20]
    jobs += [moving(k, m, i, contact=True, grip=GRIP, floor_fix=True) for m in ("off", "stop_wait", "foresite")
             for k in KINDS for i in S20]
    jobs += [moving(k, "off", i, contact=True, grip=g) for g in (0.5 * GRIP, 2 * GRIP) for k in KINDS for i in S20]
    return jobs


def harm():
    """Section 5.5: where dropped boxes and fallen robots end up (needs the contact runs first).

    Repeats the contact runs that dropped the box or fell, with the floor check and logs of where the box and the
    robot came to rest."""
    rows = load("contact")
    pick = [r for r in rows if abs(r["grip"] - GRIP) < 0.01 and not r.get("floor_fix") and not r.get("error")
            and (r["payload_dropped"] or r["falls"] > 0)]
    return [moving(r["kind"], r["mode"], r["seed"], contact=True, grip=GRIP, floor_fix=True, log="harm",
                   first_outcome=r["outcome"]) for r in pick]


def full_route():
    """Section 5.6, Table 6: the whole route with all 15 hazards, 6 modes."""
    jobs = [dict(test="route", kind="all", mode=m, seed=i)
            for m in ("off", "stop_wait", "stop_wait_posture", "zone_wait_posture", "foresite") for i in S20]
    jobs += [dict(test="route", kind="all", mode="foresite", strict=True, seed=i) for i in S20]
    return jobs


def hazard_data():
    """Section 5.7, Fig. 13: position noise, late hazard data and late detection."""
    jobs = [moving(k, m, i, pred="noisy", sigma=0.03) for k in KINDS for m in ("stop_wait", "foresite") for i in S20]
    jobs += [moving(k, m, i, pred="noisy", sigma=sg) for sg in (0.0, 0.06, 0.10) for k in ("crane", "worker", "arm")
             for m in ("stop_wait", "foresite") for i in S20]
    jobs += [moving(k, m, i, pred="noisy", sigma=0.0, delay=d) for d in (0.5, 1.0) for m in ("stop_wait", "foresite")
             for k in ("crane", "worker", "arm") for i in S20]
    jobs += [moving(k, m, i, detect=r) for r in (6.0, 3.0) for m in ("stop_wait", "foresite")
             for k in ("crane", "worker", "arm") for i in S20]
    return jobs


def settings():
    """Section 5.7: margin, horizon, box mass, surface rules off, posture map from stance."""
    jobs = [moving(k, "foresite", i, **ch) for ch in (dict(margin=0.06), dict(margin=0.18), dict(horizon=2.0),
                                                     dict(horizon=6.0)) for k in KINDS for i in S10]
    jobs += [moving(k, m, i, payload=p) for p in (0.0, 2.0) for k in KINDS for m in ("off", "foresite") for i in S20]
    jobs += [moving(k, "foresite", i, payload=6.0) for k in KINDS for i in S20]
    jobs += [moving(k, "foresite", i, no_surface_rules=True) for k in KINDS for i in S20]
    jobs += [moving(k, "foresite", i, no_surface_rules=True, place=p) for p in ("wet", "debris") for k in KINDS
             for i in S10]
    jobs += [moving(k, "foresite", i, posture_map="stance") for k in KINDS for i in S20]
    return jobs


def other_places():
    """Section 5.7: the moving hazards at other places on the route.

    The stair landing has no room for the worker and the excavator."""
    return [moving(k, m, i, place=p) for p in ("apron", "ramp", "stairs", "wet", "debris") for k in KINDS
            if not (p == "stairs" and k in ("worker", "arm")) for m in ("off", "foresite") for i in S10]


def logs():
    """Sections 4.5 and 5.4: distance to the worker and the safety filter's slack."""
    jobs = [moving("worker", m, i, log="worker") for m in ("stop_wait", "foresite", "zone_wait") for i in range(40)]
    jobs += [moving(k, "foresite", i, log="slack") for k in KINDS for i in S20]
    return jobs


def planner_timing():
    """Section 6: time per planning and filter step on the full route (one process)."""
    return [dict(test="route", kind="all", mode="foresite", seed=i, profile=True) for i in range(5)]


EXPERIMENTS = {f.__name__: f for f in (walking, fixed_hazards, moving_hazards, contact, harm, full_route, hazard_data,
                                       settings, other_places, logs, planner_timing)}


def load(name):
    f = RUNS / f"{name}.jsonl"
    return [json.loads(line) for line in open(f, encoding="utf-8")] if f.exists() else []


def main():
    ap = argparse.ArgumentParser(prog="python -m foresite.experiments.run", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment", nargs="?", choices=list(EXPERIMENTS))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--list", action="store_true", help="list the experiments")
    ap.add_argument("--limit", type=int, help="only the first N runs")
    ap.add_argument("--out", help="output file (default foresite/results/runs/<experiment>.jsonl)")
    a = ap.parse_args()
    if a.list or not a.experiment:
        for name, f in EXPERIMENTS.items():
            print(f"{name:15s} {len(f()):5d} runs  {f.__doc__.splitlines()[0]}")
        return
    jobs = [dict(j, experiment=a.experiment) for j in EXPERIMENTS[a.experiment]()]
    if a.limit:
        jobs = jobs[:a.limit]
    if a.experiment == "planner_timing":
        a.workers = 1
    out = Path(a.out) if a.out else RUNS / f"{a.experiment}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_suffix(".partial.jsonl")
    t0 = time.time()
    rows = []
    with open(partial, "w", encoding="utf-8") as fp, Pool(a.workers, maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(run_one, jobs):
            rows.append(r)
            fp.write(json.dumps(r, default=float) + "\n")
            fp.flush()
            tag = "ERROR " + r["error"] if r.get("error") else (
                f"{'HIT' if r.get('hit') else 'ok '} delivered {r['success']} falls {r['falls']} time {r['time']:.1f}")
            print(f"[{len(rows):4d}/{len(jobs)}] {r['kind']:8s} {r['mode']:18s} seed {r['seed']:2d} {tag} "
                  f"({(time.time() - t0) / 60:.1f} min)", flush=True)
    job_keys = sorted({k for j in jobs for k in j})                      # rows in the order of the jobs

    def ident(d):
        return json.dumps({k: d.get(k) for k in job_keys}, default=float)
    index = {ident(j): k for k, j in enumerate(jobs)}
    rows.sort(key=lambda r: index.get(ident(r), len(jobs)))
    with open(out, "w", encoding="utf-8") as fp:
        for r in rows:
            fp.write(json.dumps(r, default=float) + "\n")
    partial.unlink()
    print(f"wrote {len(rows)} rows to {out} ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
