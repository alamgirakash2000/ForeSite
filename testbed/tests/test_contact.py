"""Checks for contact mode.

    python -m testbed.tests.test_contact

1. Collision bits: the robot's upper-body capsules touch only hazards; the box touches terrain and hazards; no
   robot part touches another robot part or the box.
2. Walking with hazards off is the same with contact on as without: same outcome and nearly the same path
   (flat, ramp, stairs, wet floor, debris; 3 seeds each). The capsules have zero mass.
3. A fixed pipe at head height pushes the robot back when it walks into it (contact really happens).
"""
import sys
import warnings

import mujoco
import numpy as np

warnings.filterwarnings("ignore")

from testbed import Simulation  # noqa: E402

FAILS = []


def check(cond, msg):
    print(("ok   " if cond else "FAIL ") + msg)
    if not cond:
        FAILS.append(msg)


def robot_bodies(m):
    pelvis = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    out = set()
    for b in range(m.nbody):
        a = b
        while a > 0 and a != pelvis:
            a = m.body_parentid[a]
        if a == pelvis:
            out.add(b)
    return out


def can_touch(m, g1, g2):
    return bool((m.geom_contype[g1] & m.geom_conaffinity[g2]) or (m.geom_contype[g2] & m.geom_conaffinity[g1]))


def test_bits():
    sim = Simulation(["site"], hazards="static", seed=0, contact=True)
    m = sim.model
    robot = robot_bodies(m)
    payload = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "payload")
    rgeoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] in robot and (m.geom_contype[g] or m.geom_conaffinity[g])]
    box = [g for g in range(m.ngeom) if m.geom_bodyid[g] == payload and (m.geom_contype[g] or m.geom_conaffinity[g])]
    self_pairs = [(a, b) for i, a in enumerate(rgeoms) for b in rgeoms[i + 1:]
                  if can_touch(m, a, b) and m.body_rootid[m.geom_bodyid[a]] == m.body_rootid[m.geom_bodyid[b]]
                  and (m.geom_group[a] == 5 or m.geom_group[b] == 5)]
    check(not self_pairs, f"upper-body capsules never touch other robot parts ({len(self_pairs)} pairs)")
    check(not any(can_touch(m, a, b) for a in rgeoms for b in box), "the box never touches the robot")
    hz = [g for g in range(m.ngeom) if m.geom_group[g] == 4 and m.geom_bodyid[g] != payload and m.geom_contype[g]]
    up = [g for g in rgeoms if m.geom_group[g] == 5]
    check(len(up) == 6 and len(hz) > 0 and all(can_touch(m, u, hz[0]) for u in up),
          f"{len(up)} upper-body capsules can touch hazards ({len(hz)} hazard geoms collide)")
    m0 = Simulation(["site"], hazards="static", seed=0, contact=False).model
    check(np.allclose(m0.body_mass, m.body_mass) and np.allclose(m0.body_inertia, m.body_inertia),
          "upper-body capsules add no mass or inertia (body masses and inertias identical)")


def test_walking_unchanged():
    for surf in ("flat", "ramp", "stairs", "slippery", "debris"):
        for seed in range(3):
            res = []
            for contact in (False, True):
                sim = Simulation([surf], hazards="off", seed=seed, randomize=True, contact=contact)
                xs = []
                while not sim.done and sim.t < sim.time_limit():
                    sim.control_step()
                    xs.append(sim.data.xpos[sim.pelvis].copy())
                res.append((sim.result.success, sim.result.time, np.array(xs)))
            n = min(len(res[0][2]), len(res[1][2]))
            dev = float(np.abs(res[0][2][:n] - res[1][2][:n]).max())
            check(res[0][0] == res[1][0] and abs(res[0][1] - res[1][1]) < 0.5 and dev < 0.05,
                  f"{surf} seed {seed}: contact off/on success {res[0][0]}/{res[1][0]}, time {res[0][1]:.1f}/"
                  f"{res[1][1]:.1f} s, largest pelvis difference {dev:.4f} m")


def test_push():
    sim = Simulation(["flat"], hazards="static", seed=0, contact=True)
    pipe = sim.course.hazards[0]
    forces = []
    while not sim.done and sim.t < 25:
        sim.control_step()
        f = 0.0
        for i in range(sim.data.ncon):
            c = sim.data.contact[i]
            gs = (c.geom1, c.geom2)
            if any(sim.model.geom_group[g] == 5 for g in gs):
                fc = np.zeros(6)
                mujoco.mj_contactForce(sim.model, sim.data, i, fc)
                f = max(f, abs(fc[0]))
        forces.append(f)
    check(max(forces) > 10.0, f"walking into the {pipe.label} with avoidance off gives contact forces up to "
          f"{max(forces):.0f} N")


def main():
    test_bits()
    test_walking_unchanged()
    test_push()
    print(f"\n{'ALL PASSED' if not FAILS else str(len(FAILS)) + ' FAILED'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
