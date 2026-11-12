"""Tests for the site course.

    python -m testbed.tests.test_realsite

1. Geom groups: every terrain geom (TERRAIN_GROUP) collides; every decoration geom (DECOR_GROUP) and hazard geom
   (DISPLAY_GROUP, except the box) never collides; no geom outside the robot sits in the groups RPL's depth sees
   other than terrain.
2. RPL's depth images are identical with and without the decoration, at 23 points along the route
   (so the policy sees exactly the walkable terrain, never decoration).
3. The walking surface along the centre line has no hole and no step higher than one stair riser (20 cm),
   and its heights match the layout (grade 0, slab 0.441 m, stair landing 1.241 m).
"""
import sys
import warnings

import mujoco
import numpy as np

warnings.filterwarnings("ignore")

from testbed.realsite import DECK_Z, GOAL_X, STAIR_RISE, STAIR_STEPS  # noqa: E402
from testbed import Simulation  # noqa: E402
from testbed.scene import DECOR_GROUP, DISPLAY_GROUP, TERRAIN_GROUP, SurfaceParams  # noqa: E402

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


def test_groups(sim):
    m = sim.model
    robot = robot_bodies(m)
    payload = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "payload")
    bad_terrain, bad_decor, bad_hazard, stray = [], [], [], []
    for g in range(m.ngeom):
        grp, ct, ca, body = m.geom_group[g], m.geom_contype[g], m.geom_conaffinity[g], m.geom_bodyid[g]
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or f"#{g}"
        if body in robot:
            continue
        if grp == TERRAIN_GROUP and ct == 0 and ca == 0:
            bad_terrain.append(name)
        if grp == DECOR_GROUP and (ct or ca):
            bad_decor.append(name)
        if grp == DISPLAY_GROUP and body != payload and (ct or ca):
            bad_hazard.append(name)
        if grp in (0, 1):
            stray.append(name)
    n = lambda grp: int(sum(1 for g in range(m.ngeom) if m.geom_group[g] == grp and m.geom_bodyid[g] not in robot))  # noqa
    print(f"     terrain geoms {n(TERRAIN_GROUP)}, decoration geoms {n(DECOR_GROUP)}, hazard geoms {n(DISPLAY_GROUP)}")
    check(not bad_terrain, f"all terrain geoms collide {bad_terrain[:5]}")
    check(not bad_decor, f"no decoration geom collides {bad_decor[:5]}")
    check(not bad_hazard, f"no hazard geom collides {bad_hazard[:5]}")
    check(not stray, f"no non-robot geom in groups 0/1 (seen by RPL depth) {stray[:5]}")
    check(n(DECOR_GROUP) > 20, "decoration is present")


def place(sim, x, yaw=0.0):
    d = sim.data
    gz = sim.floor_height(x)
    d.qpos[0:3] = [x, 0.0, gz + 0.78]
    d.qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    mujoco.mj_forward(sim.model, d)


def test_depth(sim_decor, sim_plain):
    xs = list(np.arange(0.0, GOAL_X, 2.0))
    worst = 0.0
    for x in xs:
        imgs = []
        for sim in (sim_decor, sim_plain):
            place(sim, x)
            imgs.append(sim.ctl.inner.render_depth(sim.data))
        worst = max(worst, float(np.abs(imgs[0] - imgs[1]).max()))
    check(worst == 0.0, f"RPL depth identical with and without decoration at {len(xs)} points (max diff {worst:g})")


def test_floor(sim):
    xs = np.arange(-1.0, GOAL_X + 0.5, 0.01)
    zs = np.array([sim.floor_height(x) for x in xs])
    steps = np.abs(np.diff(zs))
    check(np.all(zs > -0.05), f"no hole along the centre line (lowest {zs.min():.3f} m)")
    check(steps.max() <= STAIR_RISE + 1e-3, f"largest step along the centre line {steps.max():.3f} m (<= one riser)")
    top = DECK_Z + STAIR_STEPS * STAIR_RISE
    check(abs(sim.floor_height(2.0)) < 1e-3 and abs(sim.floor_height(20.0) - DECK_Z) < 1e-3
          and abs(sim.floor_height(14.0) - top) < 1e-3,
          f"floor heights: entrance {sim.floor_height(2.0):.3f}, corridor {sim.floor_height(20.0):.3f}, "
          f"stair landing {sim.floor_height(14.0):.3f} m")
    wet = [g for g in range(sim.model.ngeom) if sim.model.geom_priority[g] == 1 and sim.model.geom_group[g] == TERRAIN_GROUP]
    check(len(wet) == 1 and abs(sim.model.geom_friction[wet[0]][0] - 0.25) < 1e-9, "wet slab friction 0.25")


def main():
    sim_decor = Simulation(["realsite"], hazards="static", seed=0)
    sim_plain = Simulation(["realsite"], hazards="static", seed=0, params=SurfaceParams(decor=0))
    test_groups(sim_decor)
    test_depth(sim_decor, sim_plain)
    test_floor(sim_decor)
    print(f"\n{'ALL PASSED' if not FAILS else str(len(FAILS)) + ' FAILED'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
