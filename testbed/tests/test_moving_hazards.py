"""Unit tests for the moving hazards.

    python -m testbed.tests.test_moving_hazards

Each hazard is placed alone on a small flat course and stepped as in testbed/sim.py (hazard update at 50 Hz,
physics at 200 Hz); the robot is not controlled (it does not touch the hazards).
  1. crane load: small-angle swing period vs 2*pi*sqrt(L/g) (L = pivot to centre of mass) and vs the exact
     physical-pendulum period, for 3 seeds;
  2. worker: reaches its waypoints at the times its walking speed gives (turning slows it at a corner);
  3. falling object: fall time vs sqrt(2h/g);
  4. excavator arm: joints follow the schedule; bucket height over the walkway as set;
  5. privileged prediction predict(t) vs what actually happens 0.5, 1 and 2 s later, for every hazard type;
  6. noisy prediction (NoisyPredictor): prediction error with 3 cm position noise.
"""
import sys
import warnings

import mujoco
import numpy as np

warnings.filterwarnings("ignore")

from testbed.hazards import HazardField  # noqa: E402
from testbed.moving_hazards import G, NoisyPredictor  # noqa: E402
from testbed.scene import SceneBuilder  # noqa: E402

FAILS = []
DT_CTRL, SUB = 0.02, 4


def check(cond, msg):
    print(("ok   " if cond else "FAIL ") + msg)
    if not cond:
        FAILS.append(msg)


class Rig:
    """One moving hazard of `kind` at x = 3 m on a flat course, with its own seed."""

    def __init__(self, kind, seed=0, **opts):
        b = SceneBuilder(payload_kg=0.0, seed=seed, hazards=True, static_hazards=False, moving=(kind,))
        course = b.build_course(["flat"])
        b.moving_hazard(kind, 3.0, ground_z=0.0, **opts)
        self.model = b.spec.compile()
        self.model.opt.timestep = DT_CTRL / SUB
        self.data = mujoco.MjData(self.model)
        self.h = course.hazards[-1] if course.hazards else b.hazards[-1]
        self.field = HazardField(self.model, [self.h])
        mujoco.mj_forward(self.model, self.data)
        self.field.reset(self.data)
        self.t = 0.0

    def step(self, robot_x=-10.0):
        self.h.step(self.model, self.data, self.t, robot_x)
        for _ in range(SUB):
            mujoco.mj_step(self.model, self.data)
        self.t += DT_CTRL

    def caps(self):
        return [(c.a.copy(), c.b.copy()) for c in self.h.capsules]


def test_pendulum():
    for seed in (0, 1, 2):
        r = Rig("crane", seed)
        h, m, d = r.h, r.model, r.data
        # tilt the load 3 degrees about x and let it swing with the trolley at rest
        ang = np.deg2rad(3.0)
        d.qpos[h.qadr:h.qadr + 4] = [np.cos(ang / 2), np.sin(ang / 2), 0, 0]
        mujoco.mj_forward(m, d)
        ys, ts = [], []
        for _ in range(int(25 / DT_CTRL)):
            r.step()
            ys.append(d.xipos[h.bid][1] - d.mocap_pos[h.mid][1])
            ts.append(r.t)
        ys = np.array(ys) - np.mean(ys)
        cross = [ts[i] - ys[i] * (ts[i + 1] - ts[i]) / (ys[i + 1] - ys[i]) for i in range(len(ys) - 1)
                 if ys[i] < 0 <= ys[i + 1]]
        T_meas = float(np.mean(np.diff(cross)))
        bid = h.bid
        mass, com = m.body_mass[bid], np.linalg.norm(m.body_ipos[bid])
        I_cm = m.body_inertia[bid]
        # the swing is about the body's x axis here; use the inertia about the pivot along a horizontal axis
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, m.body_iquat[bid])
        R = R.reshape(3, 3)
        I_axis = float(np.array([1.0, 0, 0]) @ (R @ np.diag(I_cm) @ R.T) @ np.array([1.0, 0, 0]))
        T_phys = 2 * np.pi * np.sqrt((I_axis + mass * com ** 2) / (mass * G * com))
        T_simple = 2 * np.pi * np.sqrt(com / G)
        check(abs(T_meas - T_phys) / T_phys < 0.02,
              f"crane seed {seed} ({h.params['load']}, rope {h.params['L']:.2f} m, {mass:.0f} kg): period "
              f"{T_meas:.3f} s, physical pendulum {T_phys:.3f} s, 2*pi*sqrt(L/g) {T_simple:.3f} s "
              f"({100 * (T_meas / T_simple - 1):+.1f} %)")


def test_worker():
    for seed in (0, 3):
        r = Rig("worker", seed)
        h = r.h
        way = np.array(h.params["way"])
        r.step(robot_x=100.0)                 # trigger
        t0 = h.t0
        reached = []
        for k in range(1, len(way)):
            for _ in range(int(20 / DT_CTRL)):
                x, y, _, _ = h.pose(r.t)
                if np.hypot(x - way[k][0], y - way[k][1]) < 0.02:
                    break
                r.step(robot_x=100.0)
            reached.append(r.t - t0)
        dist = np.cumsum(np.linalg.norm(np.diff(way, axis=0), axis=1))
        expect = dist / h.params["speed"]
        err = np.abs(np.array(reached) - expect) / expect
        check(np.all(err < 0.15), f"worker seed {seed} ({h.params['path']}, {h.params['speed']:.2f} m/s): reaches the "
              f"waypoints at {np.round(reached, 2).tolist()} s, speed alone gives {np.round(expect, 2).tolist()} s")


def test_falling():
    for seed in (0, 1):
        r = Rig("falling", seed, release_z=4.0)
        h, d = r.h, r.data
        r.step(robot_x=100.0)
        t_rel = h.t0
        lo = []
        while r.t < t_rel + 2.0:
            r.step(robot_x=100.0)
            lo.append((r.t, min(c.a[2] for c in h.capsules), d.xpos[h.bid][2]))
        z0 = h.params["z_rel"]
        r_min = min(cc.radius for cc in h.capsules)
        # time when the body centre has fallen by h - (its half thickness), from the recorded heights
        target = 0.0 + 0.05
        t_hit = next(t for t, _, z in lo if z <= target + 0.02)
        t_exp = np.sqrt(2 * (z0 - target) / G)
        check(abs((t_hit - t_rel) - t_exp) < 0.06, f"falling seed {seed} ({h.params['obj']}): falls {z0 - target:.2f} m "
              f"in {t_hit - t_rel:.3f} s, sqrt(2h/g) = {t_exp:.3f} s (one control step is 0.02 s)")
        check(h.parked and abs(d.xpos[h.bid][1]) > 4.0, f"falling seed {seed}: moved off the path after landing")
        _ = r_min


def test_arm():
    for seed in (0, 2):
        r = Rig("arm", seed)
        h, d = r.h, r.data
        r.step(robot_x=100.0)
        errs, over = [], []
        for _ in range(int((h.params["T_slew"] * 2 + h.params["hold"] + 1.0) / DT_CTRL)):
            r.step(robot_x=100.0)
            q = np.array([d.qpos[a] for a in h.jq])
            errs.append(np.abs(q - h.q_ref(r.t)).max())
            bk = h.capsules[2]
            mid = (bk.a + bk.b) / 2
            if abs(mid[1]) < 0.8:
                over.append(min(bk.a[2], bk.b[2]) - bk.radius)
        check(np.max(errs) < 0.08, f"arm seed {seed}: joints follow the schedule (worst error {np.max(errs):.3f} rad)")
        check(len(over) > 0 and abs(np.median(over) - (h.params["h_bucket"] - 0.15)) < 0.25,
              f"arm seed {seed}: bucket crosses the walkway, lowest point {np.median(over):.2f} m "
              f"(bucket tip set to {h.params['h_bucket']:.2f} m)")


def prediction_error(kind, seed, lags=(0.5, 1.0, 2.0), noisy=False, **opts):
    r = Rig(kind, seed, **opts)
    h = r.h
    pred = NoisyPredictor(h, sigma=0.03, rng=np.random.default_rng(1)) if noisy else None
    r.step(robot_x=100.0)
    errs = {lag: [] for lag in lags}
    pending = []
    for i in range(int(6.0 / DT_CTRL)):
        if pred is not None:
            pred.observe(r.t)
        parked = getattr(h, "parked", False)      # a falling object put off the path: not a prediction any more
        if i % 10 == 0 and i > 15 and not parked:
            for lag in lags:
                fut = pred.predict(r.t + lag) if pred is not None else h.predict(r.t + lag)
                pending.append((r.t + lag, lag, [(a.copy(), b.copy()) for a, b, _ in fut]))
        r.step(robot_x=100.0)
        for item in [p for p in pending if abs(p[0] - r.t) < DT_CTRL / 2]:
            _, lag, fut = item
            if getattr(h, "parked", False):
                pending.remove(item)
                continue
            e = max(max(np.linalg.norm(a - c.a), np.linalg.norm(b - c.b)) for (a, b), c in zip(fut, h.capsules))
            errs[lag].append(e)
            pending.remove(item)
    return {lag: (float(np.median(v)), float(np.max(v))) for lag, v in errs.items() if v}


def test_prediction():
    for kind, tol, opts in (("crane", 0.15, {}), ("worker", 0.02, {}), ("arm", 0.15, {}),
                            ("falling", 0.05, dict(release_z=6.0))):
        for noisy in (False, True):
            e = prediction_error(kind, 0, noisy=noisy, **opts)
            txt = ", ".join(f"{lag:.1f} s: median {m:.3f} m, worst {w:.3f} m" for lag, (m, w) in e.items())
            if noisy:
                print(f"info {kind} noisy prediction (3 cm noise): {txt}")
            else:
                check(e[1.0][0] < tol, f"{kind} privileged prediction error {txt}")


def main():
    test_pendulum()
    test_worker()
    test_falling()
    test_arm()
    test_prediction()
    print(f"\n{'ALL PASSED' if not FAILS else str(len(FAILS)) + ' FAILED'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
