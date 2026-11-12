# ForeSite testbed

A full-scale simulated construction site in MuJoCo. A Unitree G1 humanoid carries a 4.1 kg box along a 44 m route
past 15 struck-by hazards. The testbed has the robot, the box, the site, the hazards, physical contact and the rules
that score a run. It has **no avoidance policy**: without one, the robot walks straight through. Plug in your own.

![The site and the route](../foresite/results/figures/fig02_site_and_route.png)

## What is in it

| Part | What it is | Code |
| --- | --- | --- |
| Robot | Unitree G1, 29 joints, the model of [RPL](https://github.com/amazon-far/RPL). Physics at 200 Hz. | `rpl_policy.py` |
| Walking policy | RPL, used as is (ONNX, CPU). It sees the terrain with two 48 x 27 torso depth cameras and walks at 50 Hz. | `rpl_policy.py` |
| Commands | What a policy may change every 20 ms: forward speed (0 = stance), pelvis height (0.45 to 0.75 m), waist yaw and waist pitch. | `robot.py` |
| Box | 25 x 25 x 20 cm, 4.1 kg by default (any mass), welded to both hands in a fixed carry pose. | `scene.py` |
| Site | Dirt, a concrete apron, a 10° plywood ramp, a temporary stair (4 steps of 20 cm up and down), a corridor under the first floor slab, a wet slab (friction 0.25), debris 2 to 5 cm high and the drop-off. Scaffolds, a tower crane, materials and props around it. | `realsite.py`, `realsite_builder.py` |
| Test surfaces | Single surfaces for walking tests: `flat`, `ramp`, `stairs`, `slippery`, `debris`, plus `trench`, `beam` and a short hazard stretch `site`. | `scene.py` |
| Hazards | 11 fixed and 4 moving hazards (table below). A seed sets the variant of each one. | `hazards.py`, `moving_hazards.py` |
| Hazard data | What a policy may know: each hazard's own motion model, or motion estimated from noisy, late or short-range observations. | `hazards.py` |
| Contact | Optional. Hazards push the robot and the box, and the grip gives way above 59 N per hand for 20 ms. | `contact.py` |
| Scoring | Hits, falls, delivery, and the outcome of every contact. | `metrics.py`, `sim.py`, `contact.py` |
| Rendering | Live viewer, follow-camera videos, and cinematic videos from saved runs. | `cli.py`, `render.py`, `cinema.py`, `render_states.py` |

## The hazards

Heights are above the walking surface; for a moving hazard, the range over seeds of its lowest part.

| ID | Hazard | x (m) | Type | Height (m) |
| --- | --- | --- | --- | --- |
| A | Pipe on two pipe stands, apron | 6.2 | fixed, overhead | 1.27 to 1.38 |
| B | Steel lintel on jack stands, ramp top | 11.0 | fixed, overhead | 1.20 to 1.34 |
| C | Sprinkler main on pipe stands | 17.7 | fixed, overhead | 1.27 to 1.38 |
| D | Chain hoist hook left hanging | 19.5 | hanging, side | 1.00 to 1.18 |
| E | Guardrail tube of a rolling scaffold | 21.3 | fixed, side | 1.04 to 1.13 |
| F | Conduit drop to a disconnect box | 23.1 | fixed, side | 1.00 to 1.12 |
| G | Pallet hanging from a chain hoist | 24.9 | suspended, overhead | 1.12 to 1.42 |
| H | Duct held on a duct lift | 26.7 | fixed, overhead | 1.16 to 1.44 |
| I | Steel beam on jack stands | 28.5 | fixed, overhead | 1.20 to 1.34 |
| J | Cross brace of a rolling scaffold | 30.3 | fixed, side | 1.02 to 1.55 |
| K | Hammer or pipe dropped from the slab edge | 32.0 | falling | from 4.05 |
| L | Crane load carried across the walkway | 34.8 | swinging | 0.95 to 1.25 |
| M | Excavator arm slewing across the walkway | 38.6 | swinging | 0.75 to 1.20 |
| N | Crane load being landed, debris zone | 40.2 | suspended, overhead | 1.12 to 1.42 |
| O | Worker carrying a pipe or lumber | 42.6 | carried | 0.80 to 0.95, 1.20 to 1.35 |

A moving hazard starts when the robot reaches its trigger point, so that both reach the walkway at about the same
time. No hazard reacts to the robot. Table 2 of the paper gives the basis of each height.

## The rules

- **Hit:** any overlap between the robot's 15 safety spheres (head, neck, chest, shoulders, elbows, box corners,
  pelvis) and a capsule of the true hazard. Each hazard records whether it hit, which sphere and the smallest gap.
- **Fall:** the pelvis lower than 0.40 m above the ground below it, or tilted by more than 1.0 rad. With
  `continue_after_fall`, the robot is put back on its feet before the next surface.
- **Delivered:** the robot reaches the drop-off without a fall and with the box in its hands.
- **Contact outcome** (with contact on), the worst within 3 s of a contact: graze (1), stumble with recovery (2), box
  dropped (3), fall (4), fall from height (5). The risk score is the mean severity per run, 0 for no contact.
- **What the walking policy sees:** only the walkable terrain. The box, the hazards and the decoration are hidden
  from its depth cameras and never collide with the robot unless contact is on.

## Run it

From the repository root (see the main README for the setup):

```
python -m testbed                                   # the site with all 15 hazards, live viewer
python -m testbed --hazards off                     # the site without hazards
python -m testbed --hazards moving --contact        # moving hazards that push the robot and the box
python -m testbed --course stairs --hazards off     # one test surface
python -m testbed --headless --seed 3 --randomize   # no window: print the result of each hazard
python -m testbed --help                            # every option
```

Viewer keys: SPACE pause, R restart, O hazards on/off, V safety spheres on/off, `[` `]` zoom, ESC quit.

## Plug in your own policy

Subclass `Avoidance` and pass it to `Simulation`. Every control step the simulation asks your policy for the forward
speed and lets it change the posture command:

```python
from testbed import Avoidance, Simulation, SurfaceParams

class DuckNearHazards(Avoidance):
    name = "duck"

    def speed(self, t, v):            # v: the nominal speed of the surface (m/s)
        return v

    def posture(self, data, cmd, t):  # change cmd.height, cmd.waist_yaw, cmd.waist_pitch
        near = any(abs(c.owner.x - self.sim.x) < 1.5 for c in self.sim.hazards.active)
        cmd.height = 0.55 if near else 0.75

sim = Simulation(["realsite"], hazards="all", seed=0, randomize=True, continue_after_fall=True,
                 avoidance=DuckNearHazards())
result = sim.run_headless()
print(result.success, result.falls, [h.label for h in sim.hazards.reached_hazards() if h.hit])
```

Inside a policy, `self.sim` gives the MuJoCo `model` and `data`, the route position `x`, the time `t`, the course
(`course.segments`, `course.hazards`) and the hazard data: `hazards.active` lists the capsules of the hazards near
the robot (`a`, `b`, `radius`, `owner`), and `hazards.predictor(h)(t)` returns the capsules of a moving hazard at a
future time `t`. Set `pred="noisy"` (with `pred_sigma`, `pred_delay`) or `detect_range` on the `Simulation` to give
the policy worse hazard data; hits are always scored on the true hazards. The ForeSite planner in `../foresite/` is
a full example. To replace the walking policy itself, give `sim.ctl` an object with the methods of `RPLAdapter`.

## Videos from saved runs

Simulate once, render as often as you like:

```
python -m testbed --headless --seed 0 --save-states run.npz
python -m testbed.render_states run.npz --backend classic --out run.mp4
```

The default backend is MuJoCo 4.0's Filament renderer, which needs a separate environment with `mujoco==4.0.0`
(Python 3.11 or newer); the classic backend works everywhere. `--camera track` gives a chase camera,
`--overlay off` clean shots, `--stills 10 30` PNG stills at those seconds.

## Checks

```
python -m testbed.tests.test_realsite        # collision groups, depth images, floor heights
python -m testbed.tests.test_moving_hazards  # hazard motion and prediction
python -m testbed.tests.test_contact         # contact mode leaves walking unchanged
```

## Textures and props

`python testbed/fetch_assets.py` downloads the textures, the sky and the props (CC0, from Poly Haven, about 65 MB)
into `assets/`. Without them the site still runs, in plain colours, with the same physics.
