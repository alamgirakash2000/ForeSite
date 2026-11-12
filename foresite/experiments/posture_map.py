"""Measure the posture map: where each body sphere ends up when the loaded robot holds each of the 80 postures of the
grid (Section 4.3, Fig. A.3).

For each command (waist yaw, roll, pitch, pelvis height) of the grid, the robot walks on flat ground with the box,
ramps to the command, holds it, and the mean and sway of each sphere are recorded in the pelvis heading frame
(x forward, y left), relative to the pelvis (x, y) and the ground (z). Postures in which the robot falls, or stalls
(less than 0.15 m/s forward while walking), are marked unusable and never chosen.

    python -m foresite.experiments.posture_map --out my_map.npz            # walking (the map ForeSite uses)
    python -m foresite.experiments.posture_map --stance --out stance.npz   # in stance, for the comparison of 5.3
"""
import argparse
import time
from multiprocessing import Pool

import numpy as np


def measure(args):
    import warnings
    warnings.filterwarnings("ignore")
    from foresite.dodge import WaistHeightKinematics
    from testbed import Simulation
    target, payload, seed, stance = args
    sim = Simulation(["flat"], payload_kg=payload, seed=seed, randomize=True)
    kin = WaistHeightKinematics(sim.model)
    base = np.array([0.0, 0.0, 0.0, 0.75])
    x = base.copy()
    rate = np.array([2.5, 2.0, 2.0, 0.8])
    orig = sim._nominal_command
    samples, xs, ys = [], [], {}
    t_cmd = 4.0

    def nominal():
        nonlocal x
        orig()
        goal = target if sim.t >= t_cmd else base
        x = x + np.clip(goal - x, -rate * 0.02, rate * 0.02)
        sim.cmd.waist_yaw, _, sim.cmd.waist_pitch, sim.cmd.height = x

    sim._nominal_command = nominal
    if stance:
        sim.walk_after = 1e9            # never start walking: the policy stays in stance
    # hold 4.5 s (a full bend takes about 1 s to settle, bend and squat fall only after a few seconds) and sample the
    # spheres from 1.6 s to 3.4 s after the command
    while sim.t < t_cmd + 4.5 and not sim.done:
        sim.control_step()
        for k in (0.5, 2.5):                     # sideways drift while holding the posture
            if k not in ys and sim.t >= t_cmd + k:
                ys[k] = sim.data.xpos[sim.pelvis][1]
        if t_cmd + 1.6 <= sim.t <= t_cmd + 3.4:
            q = sim.data.xquat[sim.pelvis]
            yaw = np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
            c, s = np.cos(yaw), np.sin(yaw)
            R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
            p = sim.data.xpos[sim.pelvis]
            origin = np.array([p[0], p[1], sim.ground_height()])
            samples.append((kin.centers(sim.data) - origin) @ R)
            xs.append((sim.t, p[0]))
    fell = sim.result.fell
    speed = (xs[-1][1] - xs[0][1]) / max(1e-6, xs[-1][0] - xs[0][0]) if len(xs) > 1 else 0.0
    drift = (ys[2.5] - ys[0.5]) / 2.0 if len(ys) == 2 else 0.0
    if not samples:
        return target, None, None, True, 0.0, 0.0
    S = np.array(samples)
    return target, S.mean(axis=0), S.std(axis=0).max(axis=1), fell, speed, drift


def main():
    from foresite.dodge import DEFAULT_MAP, GRID
    ap = argparse.ArgumentParser(prog="python -m foresite.experiments.posture_map", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="output .npz (the shipped maps are in foresite/data/)")
    ap.add_argument("--payload", type=float, default=4.1)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--stance", action="store_true", help="hold the postures in stance instead of while walking")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if __import__("pathlib").Path(a.out).resolve() == DEFAULT_MAP.resolve():
        raise SystemExit("choose another --out: the shipped walking map is not overwritten")
    jobs = [(g, a.payload, s, a.stance) for g in GRID for s in range(a.seeds)]
    t0 = time.time()
    with Pool(a.workers, maxtasksperchild=12) as pool:
        res = pool.map(measure, jobs, chunksize=2)
    mean, spread, unsafe, drift = [], [], [], []
    for i, g in enumerate(GRID):
        rs = res[i * a.seeds:(i + 1) * a.seeds]
        ok = [r for r in rs if r[1] is not None]
        stalled = (not a.stance) and any(r[4] < 0.15 for r in rs)
        unsafe.append(any(r[3] for r in rs) or not ok or stalled)
        mean.append(np.mean([r[1] for r in ok], axis=0) if ok else np.zeros_like(res[0][1]))
        spread.append(np.max([r[2] for r in ok], axis=0) if ok else np.zeros_like(res[0][2]))
        drift.append(float(np.mean([r[5] for r in rs])))
    np.savez(a.out, grid=GRID, mean=np.array(mean), spread=np.array(spread), unsafe=np.array(unsafe),
             drift=np.array(drift), payload=a.payload, stance=bool(a.stance))
    print(f"{len(GRID)} postures, {sum(unsafe)} unusable, saved {a.out} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
