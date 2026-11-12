"""Build the tables of the paper and a summary of the main numbers from the run logs.

    python -m foresite.experiments.make_tables

Reads foresite/results/runs/*.jsonl and writes foresite/results/tables/*.csv and foresite/results/summary.csv.
Every run in the logs is counted. Rates come with 95 % Wilson intervals; modes are compared with ForeSite on the same
hazard and seed with exact McNemar tests (hits) and paired t-tests (trip time).
"""
import csv
import json
import math
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parents[1] / "results"
RUNS, TABLES = RESULTS / "runs", RESULTS / "tables"
KINDS = ["crane", "worker", "arm", "falling"]
KIND_NAME = {"crane": "Crane load", "worker": "Worker with pipe", "arm": "Excavator arm", "falling": "Falling object"}
MODE_NAME = {"off": "Off", "filter_only": "Filter only", "posture_only": "Posture only", "stop_wait": "Stop and wait",
             "zone_wait": "Zone wait", "foresite": "ForeSite", "stop_wait_posture": "Stop and wait, posture moves",
             "zone_wait_posture": "Zone wait, posture moves, drop zone", "foresite_strict": "ForeSite, strict"}
SEVERITY = {"none": 0, "graze": 1, "stumble, recovered": 2, "box dropped": 3, "fall": 4, "fall from height": 5}
FIXED_LETTER = {17.7: "C", 19.5: "D", 21.3: "E", 23.1: "F", 24.9: "G", 26.7: "H", 28.5: "I", 30.3: "J", 40.2: "N",
                11.0: "B"}
SURFACE_NAME = {"flat": "Flat deck", "ramp": "Ramp", "stairs": "Stairs", "slippery": "Wet slab", "debris": "Debris"}
summary = []


def load(name):
    f = RUNS / f"{name}.jsonl"
    rows = [json.loads(line) for line in open(f, encoding="utf-8")] if f.exists() else []
    return [r for r in rows if not r.get("error")]


def write(name, header, rows):
    TABLES.mkdir(parents=True, exist_ok=True)
    with open(TABLES / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"wrote tables/{name}.csv ({len(rows)} rows)")


def note(section, metric, value, table):
    summary.append((section, metric, value, table))


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def rate(k, n):
    lo, hi = wilson(k, n)
    return f"{k}/{n}", round(100 * k / n, 1) if n else "", round(100 * lo, 1), round(100 * hi, 1)


def mcnemar(a, b):
    """Exact two-sided McNemar test of paired booleans a and b; returns (a only, b only, p)."""
    x = sum(1 for u, v in zip(a, b) if u and not v)
    y = sum(1 for u, v in zip(a, b) if v and not u)
    n = x + y
    if n == 0:
        return x, y, 1.0
    p = 2 * sum(math.comb(n, k) for k in range(min(x, y) + 1)) / 2 ** n
    return x, y, min(1.0, p)


def paired_t(a, b):
    from scipy import stats
    return float(stats.ttest_rel(a, b).pvalue) if len(a) > 1 else float("nan")


def fmt_p(p):
    return f"{p:.1e}" if p < 1e-3 else f"{p:.3f}"


def mean(v):
    v = [x for x in v if x is not None]
    return float(np.mean(v)) if v else float("nan")


def r1(v, n=1):
    return "" if v is None or (isinstance(v, float) and not np.isfinite(v)) else round(v, n)


def blocked(r):
    return bool(r.get("blocked")) or r.get("fall_reason") == "blocked"


def delivered(r):
    return bool(r["success"]) and not blocked(r)


# ----------------------------------------------------------------------------------------------- walking (5.2)
def walking():
    rows = load("walking")
    out = []
    for p in sorted({r["payload"] for r in rows}):
        for s in SURFACE_NAME:
            rs = [r for r in rows if r["payload"] == p and r["kind"] == s]
            if rs:
                ok = [r for r in rs if r["success"]]
                out.append([SURFACE_NAME[s], p, len(ok), len(rs), sum(r["falls"] for r in rs),
                            r1(mean([r["speed"] for r in ok]), 2)])
    write("walking", ["surface", "box_kg", "crossed", "runs", "falls", "mean_speed_m_s"], out)
    rs = [r for r in rows if r["payload"] == 4.1]
    note("5.2", "walking with the 4.1 kg box: runs crossed", f"{sum(r['success'] for r in rs)}/{len(rs)}", "walking")


# ----------------------------------------------------------------------------------------------- posture tests (4.3, 5.2)
def posture_tests():
    rows = load("surface_rules")
    out = []
    for s in SURFACE_NAME:
        for m in ("stance", "walking", "control"):
            rs = [r for r in rows if r["surface"] == s and r["mode"] == m]
            held = [r for r in rs if "h_err" in r]
            out.append([SURFACE_NAME[s], m, len(rs), sum(not r["fell"] for r in rs),
                        r1(100 * mean([r["h_err"] for r in held]), 1),
                        r1(np.degrees(mean([r["pitch_err"] for r in held])), 1),
                        r1(np.degrees(mean([r["pitch_mean"] for r in held])), 1)])
    write("surface_rules", ["surface", "mode", "trials", "trials_without_fall", "height_error_cm", "pitch_error_deg",
                            "pitch_reached_deg"], out)
    rows = load("evasion_chart")
    out = []
    for b in sorted({r["payload"] for r in rows}, reverse=True):
        for s in SURFACE_NAME:
            for m in ("stance", "walking"):
                for h, p in [(0.65, 0.0), (0.55, 0.0), (0.45, 0.0), (0.75, 0.3), (0.55, 0.3), (0.45, 0.5)]:
                    rs = [r for r in rows if r["payload"] == b and r["surface"] == s and r["mode"] == m
                          and r["height"] == h and r["pitch"] == p]
                    held = [r for r in rs if "h_mean" in r]
                    squat = p == 0.0
                    reached = mean([r["h_mean"] for r in held]) if squat else np.degrees(mean([r["pitch_mean"] for r in held]))
                    out.append([b, SURFACE_NAME[s], "stopped" if m == "stance" else "walking",
                                "squat" if squat else "bend", h, round(np.degrees(p)) if p else 0,
                                r1(reached, 2 if squat else 0), sum(not r["fell"] for r in rs), len(rs)])
    write("table3_evasion_chart", ["box_kg", "surface", "robot", "move", "pelvis_height_cmd_m", "bend_cmd_deg",
                                   "reached_pelvis_m_or_bend_deg", "trials_without_fall", "trials"], out)
    for b in sorted({r["payload"] for r in rows}, reverse=True):
        for m in ("stance", "walking"):
            rs = [r for r in rows if r["payload"] == b and r["mode"] == m]
            note("5.2", f"evasion chart, {b} kg box, {'stopped' if m == 'stance' else 'walking'}: trials with a fall",
                 f"{sum(r['fell'] for r in rs)}/{len(rs)}", "table3_evasion_chart")


# ----------------------------------------------------------------------------------------------- fixed hazards (5.3)
def fixed_hazards():
    rows = load("fixed_hazards")
    base = [r for r in rows if not r.get("strict") and not r.get("posture_map")]
    by_mode = {m: sorted([r for r in base if r["mode"] == m], key=lambda r: r["seed"])
               for m in ("off", "posture_only", "foresite")}
    letters = sorted({(h["x"], lbl) for r in base for lbl, h in r["hazards"].items()})
    out = []
    for x, lbl in letters:
        L = FIXED_LETTER.get(round(x, 1), "?")
        hits = {m: sum(r["hazards"][lbl]["hit"] for r in rs if lbl in r["hazards"]) for m, rs in by_mode.items()}
        fs = [r["hazards"][lbl] for r in by_mode["foresite"] if lbl in r["hazards"]]
        gaps = [h["min_gap"] for h in fs if h.get("reached", True)]
        off_t = {r["seed"]: r["hazards"][lbl].get("transit") for r in by_mode["off"] if lbl in r["hazards"]}
        slower = [1 - off_t[r["seed"]] / h_fs.get("transit") for r in by_mode["foresite"] if lbl in r["hazards"]
                  for h_fs in [r["hazards"][lbl]] if off_t.get(r["seed"]) and h_fs.get("transit")]
        out.append([L, lbl, hits["off"], hits["posture_only"], hits["foresite"], r1(100 * mean(gaps)),
                    r1(100 * min(gaps)) if gaps else "", r1(100 * mean([h.get("drop") for h in fs])),
                    r1(np.degrees(mean([h.get("pitch_max") for h in fs]))),
                    r1(np.degrees(mean([h.get("yaw_max") for h in fs]))),
                    r1(mean([h.get("t_duck") for h in fs])), r1(100 * mean(slower), 0)])
    out.sort(key=lambda r: r[0])
    write("tableA2_fixed_hazards", ["id", "hazard", "hits_off", "hits_posture_only", "hits_foresite",
                                    "foresite_gap_mean_cm", "foresite_gap_min_cm", "foresite_squat_cm",
                                    "foresite_bend_deg", "foresite_twist_deg", "foresite_low_s", "foresite_speed_loss_pct"],
          out)
    sets = [("ForeSite", by_mode["foresite"]), ("Posture only", by_mode["posture_only"]), ("Off", by_mode["off"]),
            ("ForeSite, strict", [r for r in rows if r.get("strict")]),
            ("ForeSite, stance map", [r for r in rows if r.get("posture_map") == "stance"])]
    out = []
    for name, rs in sets:                    # hazards C to N: the steel lintel B lies behind the start point
        hz = [h for r in rs for h in r["hazards"].values() if h["x"] > 11.6 and h.get("reached", True)]
        out.append([name, len(rs), sum(delivered(r) for r in rs), sum(r["falls"] > 0 for r in rs),
                    sum(blocked(r) for r in rs), sum(h["hit"] for h in hz), len(hz)])
    write("fixed_hazards_runs", ["mode", "runs", "delivered", "runs_with_a_fall", "blocked", "hits", "hazard_passes"], out)
    fs = by_mode["foresite"]
    note("5.3", "fixed-hazard test, ForeSite: hazard passes cleared",
         f"{sum(r['n_static'] - r['hits_static'] for r in fs)}/{sum(r['n_static'] for r in fs)}", "tableA2_fixed_hazards")
    note("5.3", "fixed-hazard test, ForeSite: delivered", f"{sum(delivered(r) for r in fs)}/{len(fs)}", "fixed_hazards_runs")


# ----------------------------------------------------------------------------------------------- moving hazards (5.4)
def moving_hazards():
    rows = load("moving_hazards")
    main = [r for r in rows if not r.get("drop_zone")]
    out, fig = [], []
    for label, seeds, modes in (("0-19", range(20), ["off", "filter_only", "posture_only", "stop_wait", "zone_wait",
                                                     "foresite"]),
                                ("20-39", range(20, 40), ["off", "stop_wait", "foresite"])):
        ref = {(r["kind"], r["seed"]): r for r in main if r["mode"] == "foresite" and r["seed"] in seeds}
        for m in modes:
            rs = [r for r in main if r["mode"] == m and r["seed"] in seeds]
            keys = [(r["kind"], r["seed"]) for r in rs]
            hits = {k: sum(r["hit"] for r in rs if r["kind"] == k) for k in KINDS}
            ok = [r for r in rs if delivered(r)]
            p = ""
            if m != "foresite":
                _, _, pv = mcnemar([r["hit"] for r in rs], [ref[k]["hit"] for k in keys])
                p = fmt_p(pv)
            n_hit, n = sum(r["hit"] for r in rs), len(rs)
            lo, hi = wilson(n_hit, n)
            out.append([label, MODE_NAME[m]] + [hits[k] for k in KINDS] +
                       [n_hit, n, round(100 * lo), round(100 * hi), sum(r["falls"] > 0 for r in rs), len(ok),
                        r1(mean([r["time"] for r in ok])), r1(mean([r["stopped"] for r in rs])), p])
            for k in KINDS:
                kr = [r for r in rs if r["kind"] == k]
                fig.append([label, MODE_NAME[m], KIND_NAME[k], *rate(sum(r["hit"] for r in kr), len(kr)),
                            sum(r["falls"] > 0 for r in kr)])
    dz = [r for r in rows if r.get("drop_zone")]
    fig.append(["0-19", "Zone wait with drop zone", KIND_NAME["falling"], *rate(sum(r["hit"] for r in dz), len(dz)),
                sum(r["falls"] > 0 for r in dz)])
    write("table4_moving_hazards", ["seeds", "mode", "hits_crane", "hits_worker", "hits_arm", "hits_falling",
                                    "hits_all", "runs", "hits_ci95_low_pct", "hits_ci95_high_pct", "runs_with_a_fall",
                                    "delivered", "trip_s", "wait_s", "mcnemar_p_vs_foresite"], out)
    write("fig09_hits_by_hazard", ["seeds", "mode", "hazard", "hits", "hit_pct", "ci95_low_pct", "ci95_high_pct",
                                   "runs_with_a_fall"], fig)
    three = ("crane", "worker", "arm")
    for m in ("off", "stop_wait", "foresite"):
        rs = [r for r in main if r["mode"] == m and r["kind"] in three]
        note("5.4", f"crane load, worker and arm, seeds 0-39, {MODE_NAME[m]}: runs with a hit",
             f"{sum(r['hit'] for r in rs)}/{len(rs)}", "table4_moving_hazards")
    for m in ("stop_wait", "zone_wait"):
        a = {(r["kind"], r["seed"]): r for r in main if r["mode"] == m and r["seed"] < 20}
        b = {(r["kind"], r["seed"]): r for r in main if r["mode"] == "foresite" and r["seed"] < 20}
        pairs = [k for k in a if k in b and delivered(a[k]) and delivered(b[k])]
        note("5.4", f"trip time, {MODE_NAME[m]} minus ForeSite, seeds 0-19 (s), paired t-test p",
             f"{mean([a[k]['time'] - b[k]['time'] for k in pairs]):.2f}, p = "
             f"{fmt_p(paired_t([a[k]['time'] for k in pairs], [b[k]['time'] for k in pairs]))}", "table4_moving_hazards")
    fs = [r for r in main if r["mode"] == "foresite" and r["seed"] < 20]
    note("4.5", "moving-hazard test, ForeSite: runs whose smallest body gap is below 10 cm",
         f"{sum(r['min_gap'] is not None and r['min_gap'] < 0.10 for r in fs)}/{len(fs)}", "table4_moving_hazards")
    note("5.4", "falling object, zone wait with a drop zone: runs with a hit", f"{sum(r['hit'] for r in dz)}/{len(dz)}",
         "fig09_hits_by_hazard")


# ----------------------------------------------------------------------------------------------- contact (5.5)
def contact():
    rows = load("contact")
    main = [r for r in rows if abs(r["grip"] - 2 * 3.0 * 9.81) < 0.01 and not r.get("floor_fix")]
    out = []
    for k in KINDS + ["all"]:
        for m in ("off", "stop_wait", "foresite"):
            rs = [r for r in main if r["mode"] == m and (k == "all" or r["kind"] == k)]
            c = {o: sum(r["outcome"] == o for r in rs) for o in SEVERITY}
            pf = [r["peak_force"] for r in rs if r["touched"]]
            out.append(["All four" if k == "all" else KIND_NAME[k], MODE_NAME[m], sum(r["touched"] for r in rs), len(rs),
                        c["graze"], c["stumble, recovered"], c["box dropped"], c["fall"], c["fall from height"],
                        round(float(np.median(pf))) if pf and k != "all" else "",
                        round(sum(SEVERITY[r["outcome"]] for r in rs) / len(rs), 2), sum(r["unstable"] for r in rs)])
    write("table5_contact", ["hazard", "mode", "runs_with_contact", "runs", "graze", "stumble", "box_dropped", "fall",
                             "fall_from_height", "peak_force_median_n", "risk", "numerically_unstable"], out)
    harmful = {m: [r["outcome"] in ("stumble, recovered", "box dropped", "fall", "fall from height")
                   for r in sorted([r for r in main if r["mode"] == m], key=lambda r: (r["kind"], r["seed"]))]
               for m in ("off", "stop_wait", "foresite")}
    for m in ("off", "stop_wait", "foresite"):
        note("5.5", f"contact, {MODE_NAME[m]}: runs that end in harm", f"{sum(harmful[m])}/{len(harmful[m])}",
             "table5_contact")
    note("5.5", "contact, harm with stop and wait against ForeSite: McNemar p",
         fmt_p(mcnemar(harmful["stop_wait"], harmful["foresite"])[2]), "table5_contact")
    core = {(r["mode"], r["kind"], r["seed"]): r for r in load("moving_hazards") if r["seed"] < 20}
    pairs = [(core[(r["mode"], r["kind"], r["seed"])], r) for r in main]
    geo = [c for g, c in pairs if g["hit"]]
    note("5.5", "runs with a geometric hit (contact off) that end as a graze or without contact (contact on)",
         f"{sum(c['outcome'] in ('none', 'graze') for c in geo)}/{len(geo)}", "table5_contact")
    note("5.5", "runs without a geometric hit (contact off) that end in harm (contact on)",
         sum(c["outcome"] not in ("none", "graze") for g, c in pairs if not g["hit"]), "table5_contact")
    for m in ("off", "stop_wait", "foresite"):
        rs = [r for r in main if r["mode"] == m]
        note("5.5", f"contact, {MODE_NAME[m]}: runs that end in harm, counting numerically unstable runs as harm",
             sum(r["outcome"] not in ("none", "graze") or r["unstable"] for r in rs), "table5_contact")
    ff = [r for r in rows if r.get("floor_fix")]
    base = {(r["mode"], r["kind"], r["seed"]): r for r in main}
    changed = sum(base[(r["mode"], r["kind"], r["seed"])]["outcome"] != r["outcome"] for r in ff
                  if (r["mode"], r["kind"], r["seed"]) in base)
    note("5.5", "floors that also stop the box and the falling object: runs whose outcome changes",
         f"{changed}/{len(ff)}", "table5_contact")
    harm = load("harm")
    rest = [r["harm"]["box_rest"] for r in harm if r.get("harm", {}).get("box_rest")]
    note("5.5", "dropped boxes that come to rest within 10 s, of them on the walkway",
         f"{sum(b.get('after_drop') is not None and b['after_drop'] <= 10 for b in rest)} of {len(harm)}, "
         f"{sum(b['on_walkway'] for b in rest if b.get('after_drop') is not None and b['after_drop'] <= 10)}",
         "harm")


# ----------------------------------------------------------------------------------------------- full route (5.6)
def full_route():
    rows = load("full_route")
    out = []
    for m in ("off", "stop_wait", "stop_wait_posture", "zone_wait_posture", "foresite", "foresite_strict"):
        rs = [r for r in rows if bool(r.get("strict")) == (m == "foresite_strict") and r["mode"] == m.replace("_strict", "")]
        ok = [r for r in rs if delivered(r)]
        out.append([MODE_NAME[m], sum(delivered(r) for r in rs), len(rs), sum(r["falls"] > 0 for r in rs),
                    sum(blocked(r) for r in rs), r1(mean([r["hits_static"] for r in rs]), 2),
                    r1(mean([r["hits_moving"] for r in rs]), 2), r1(mean([r["time"] for r in ok]), 0),
                    r1(mean([r["stopped"] for r in ok]), 0)])
    write("table6_full_route", ["mode", "delivered", "runs", "runs_with_a_fall", "stopped_before_a_hazard",
                                "fixed_hits_per_run", "moving_hits_per_run", "trip_s", "standing_s"], out)
    fs = [r for r in rows if r["mode"] == "foresite" and not r.get("strict")]
    falling = mean([sum(1 for lbl, h in r.get("hazards", {}).items() if h.get("hit") and h.get("kind") == "falling")
                    for r in fs]) if all("hazards" in r for r in fs) else None
    if falling is not None:
        note("5.6", "full route, ForeSite: falling-object hits per run", round(falling, 2), "table6_full_route")
    prof = load("planner_timing")
    if prof:
        plan = np.concatenate([np.array(r["profile_ms"]["plan"])[np.array(r["profile_ms"]["plan_near"], bool)]
                               for r in prof])
        filt = np.concatenate([np.array(r["profile_ms"]["filter"]) for r in prof])
        note("6", "planning step with a hazard in view (ms): median, max",
             f"{np.median(plan):.1f}, {plan.max():.1f}", "planner_timing")
        note("6", "safety filter step (ms): median, max", f"{np.median(filt):.2f}, {filt.max():.2f}", "planner_timing")


# ----------------------------------------------------------------------------------------------- hazard data (5.7)
def hazard_data():
    core = [r for r in load("moving_hazards") if r["seed"] < 20 and not r.get("drop_zone")]
    rows = load("hazard_data")
    three = ("crane", "worker", "arm")
    out = []

    def add(panel, x, rs, m):
        rs = [r for r in rs if r["mode"] == m and r["kind"] in three]
        out.append([panel, x, MODE_NAME[m], *rate(sum(r["hit"] for r in rs), len(rs)), sum(r["falls"] > 0 for r in rs),
                    sum(delivered(r) for r in rs)])
    for m in ("stop_wait", "foresite"):
        add("position noise", "model", core, m)
        for sg in (0.0, 0.03, 0.06, 0.10):
            add("position noise", f"{100 * sg:g} cm", [r for r in rows if r.get("pred") == "noisy" and
                                                       abs(r.get("sigma", -1) - sg) < 1e-9 and not r.get("delay")], m)
        for d in (0.0, 0.5, 1.0):
            add("late hazard data", f"{d:g} s", [r for r in rows if r.get("pred") == "noisy" and r.get("sigma") == 0.0
                                                 and (r.get("delay") or 0.0) == d], m)
        add("late detection", "no limit", core, m)
        for rg in (6.0, 3.0):
            add("late detection", f"{rg:g} m", [r for r in rows if r.get("detect") == rg], m)
    write("fig13_hazard_data", ["panel", "setting", "mode", "hits", "hit_pct", "ci95_low_pct", "ci95_high_pct",
                                "runs_with_a_fall", "delivered"], out)


# ----------------------------------------------------------------------------------------------- settings, places (5.7)
def settings():
    rows = load("settings")
    core = [r for r in load("moving_hazards") if not r.get("drop_zone")]
    places = load("other_places")
    out = []

    def add(name, rs):
        out.append([name, *rate(sum(r["hit"] for r in rs), len(rs)), sum(r["falls"] > 0 for r in rs),
                    sum(delivered(r) for r in rs), r1(mean([r["stopped"] for r in rs]))])
    fs10 = [r for r in core if r["mode"] == "foresite" and r["seed"] < 10]
    add("margin 0.12 m, horizon 4 s (seeds 0-9)", fs10)
    for k, v in (("margin", 0.06), ("margin", 0.18), ("horizon", 2.0), ("horizon", 6.0)):
        add(f"{k} {v:g} (seeds 0-9)", [r for r in rows if r.get(k) == v])
    for p in (0.0, 2.0):
        for m in ("off", "foresite"):
            add(f"{MODE_NAME[m]}, box {p:g} kg", [r for r in rows if r["payload"] == p and r["mode"] == m])
    add("ForeSite, box 4.1 kg", [r for r in core if r["mode"] == "foresite" and r["seed"] < 20])
    add("ForeSite, box 6 kg (4.1 kg posture map)", [r for r in rows if r["payload"] == 6.0])
    add("ForeSite without surface rules", [r for r in rows if r.get("no_surface_rules") and r["place"] == "default"])
    for pl in ("wet", "debris"):
        add(f"ForeSite at the {pl} place, surface rules on (seeds 0-9)",
            [r for r in places if r["mode"] == "foresite" and r["place"] == pl])
        add(f"ForeSite at the {pl} place, without surface rules (seeds 0-9)",
            [r for r in rows if r.get("no_surface_rules") and r["place"] == pl])
    add("ForeSite with the posture map measured in stance", [r for r in rows if r.get("posture_map") == "stance"])
    write("settings", ["setting", "hits", "hit_pct", "ci95_low_pct", "ci95_high_pct", "runs_with_a_fall", "delivered",
                       "wait_s"], out)
    out = []
    for pl in ("apron", "ramp", "stairs", "wet", "debris"):
        for k in KINDS:
            for m in ("off", "foresite"):
                rs = [r for r in places if r["place"] == pl and r["kind"] == k and r["mode"] == m]
                if rs:
                    out.append([pl, KIND_NAME[k], MODE_NAME[m], sum(r["hit"] for r in rs), len(rs),
                                sum(r["falls"] > 0 for r in rs)])
    write("other_places", ["place", "hazard", "mode", "hits", "runs", "runs_with_a_fall"], out)
    three = [r for r in places if r["kind"] != "falling"]
    for m in ("off", "foresite"):
        rs = [r for r in three if r["mode"] == m]
        note("5.7", f"other places, crane, worker and arm, {MODE_NAME[m]}: runs with a hit",
             f"{sum(r['hit'] for r in rs)}/{len(rs)}", "other_places")
    for m in ("off", "foresite"):
        rs = [r for r in places if r["mode"] == m]
        note("5.7", f"other places, {MODE_NAME[m]}: runs with a fall", f"{sum(r['falls'] > 0 for r in rs)}/{len(rs)}",
             "other_places")


def logs():
    rows = load("logs")
    for m in ("stop_wait", "foresite", "zone_wait"):
        rs = [r for r in rows if r.get("log") == "worker" and r["mode"] == m]
        if rs:
            note("5.4", f"worker runs, seeds 0-39, {MODE_NAME[m]}: smallest gap to the worker's body (m); runs standing "
                        "in the worker's path ahead of it",
                 f"{min(r['worker']['min_body_gap'] for r in rs):+.2f}; "
                 f"{sum(r['worker']['t_stand_in_strip_ahead'] > 0 for r in rs)}/{len(rs)}", "logs")
    rs = [r for r in rows if r.get("log") == "slack"]
    if rs:
        note("4.5", "safety filter needed its slack: runs; filter steps",
             f"{sum(r['slack']['n_slack_steps'] > 0 for r in rs)}/{len(rs)}; "
             f"{sum(r['slack']['n_slack_steps'] for r in rs)}/{sum(r['slack']['filter_steps'] for r in rs)}", "logs")


def overall_falls():
    fixed = [r for r in load("fixed_hazards") if r["mode"] == "foresite" and not r.get("strict")
             and not r.get("posture_map")]
    moving = [r for r in load("moving_hazards") if r["mode"] == "foresite"]
    route = [r for r in load("full_route") if r["mode"] == "foresite" and not r.get("strict")]
    rs = fixed + moving + route
    note("5.6", "ForeSite runs with a fall over the fixed-hazard, moving-hazard (both seed sets) and full-route tests",
         f"{sum(r['falls'] > 0 for r in rs)}/{len(rs)}", "")
    off = [r for r in load("moving_hazards") if r["mode"] == "off"]
    note("5.4", "no avoidance, moving-hazard test, both seed sets: runs with a fall",
         f"{sum(r['falls'] > 0 for r in off)}/{len(off)}", "table4_moving_hazards")


def main():
    for f in (walking, posture_tests, fixed_hazards, moving_hazards, contact, full_route, hazard_data, settings, logs,
              overall_falls):
        f()
    with open(RESULTS / "summary.csv", "w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        w.writerow(["paper_section", "result", "value", "table"])
        w.writerows(summary)
    print(f"wrote summary.csv ({len(summary)} rows)")


if __name__ == "__main__":
    main()
