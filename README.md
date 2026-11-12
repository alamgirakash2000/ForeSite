<p align="center">
  <img src="foresite/results/figures/fig04_framework.png" alt="The ForeSite framework" width="100%">
</p>

# ForeSite: Adaptive Whole-Body Struck-By Hazard Avoidance for Humanoid Material Transport on Construction Sites

Alamgir Hossain (University of California, Riverside) and Shuai Li (University
of Florida)

## Abstract

On construction sites, a humanoid carrying materials may need to duck beneath an
obstruction, wait for a worker, or adjust its movement around equipment.
ForeSite adds a planner to a perceptive walking policy to select walking speed
and body posture using postures tested during loaded walking. We evaluate a
Unitree G1 robot carrying a 4.1 kg box in simulation with known hazard
trajectories. Across 120 encounters involving a crane load, a worker carrying a
pipe, and an excavator arm, ForeSite records 4 hits, compared with 17 for
stop-and-wait and 83 without avoidance. However, it falls in 5 of 200 runs,
compared with 1 without avoidance. In separate contact simulations, harmful
outcomes occur in 3 of 80 runs, compared with 9 for stop-and-wait and 31 without
avoidance. Waiting outside hazard zones prevents hits but increases travel time.
We also introduce a full-scale simulated construction-site testbed with 15
hazards for evaluating humanoid material transport.

![A humanoid carries a 4.1 kg box through a building under construction](foresite/results/figures/fig01_teaser.png)

## Main results

Unitree G1 with a 4.1 kg box, 20 runs per mode and test unless noted, hazard
motion known ([all tables](foresite/results/tables/),
[main numbers](foresite/results/summary.csv)).

| Test                                                                             | No avoidance | Stop and wait | ForeSite        |
| -------------------------------------------------------------------------------- | ------------ | ------------- | --------------- |
| Hits by the crane load, worker and excavator arm (120 encounters, seeds 0 to 39) | 83           | 17            | **4**           |
| Fixed hazards: passes without a hit (of 180)                                     | 5            |               | **176**         |
| Physical contact: runs that end in harm (of 80)                                  | 31           | 9             | **3**           |
| Physical contact: risk score (mean severity per run)                             | 1.25         | 0.44          | **0.20**        |
| Full 44 m route: boxes delivered (of 20)                                         | 20           | 20            | 19              |
| Full route: trip time / time standing still (s)                                  | 126 / 0      | 168 / 41      | 152 / 5         |
| Full route: fixed-hazard and moving-hazard hits per run                          | 10.80 / 3.00 | 10.85 / 1.70  | **0.40 / 0.90** |
| Runs with a fall, over all four tests (of 200)                                   | 1            |               | 5               |

Each hazard calls for its own response: a posture change for fixed objects, a
wait for a worker who carries a pipe across the path, and dodging while walking
for an excavator arm that sweeps the spot where a waiting robot would stand. A
robot that waits outside the zones that sites close to people is not hit by the
crane load, the worker or the arm in 60 runs, but takes about 4 s longer per
run. No response of the robot avoids an object that falls 4 m; only a drop zone
does.

## What is in this repository

```
testbed/     Part 1: the simulated construction site, with no avoidance policy. Use it to develop your own.
foresite/    Part 2: the ForeSite planner, the compared modes, the experiments and all results of the paper.
  results/     figures, tables (CSV), the main numbers and the log of every run
```

- **[testbed/](testbed/)**: a full-scale building site in MuJoCo with a 44 m
  route over dirt, a ramp, a temporary stair, a corridor, a wet slab and debris,
  11 fixed and 4 moving struck-by hazards, optional physical contact, and the
  rules that score a run. The G1 walks with the RPL depth-camera policy; an
  avoidance policy plugs in through one small class.
- **[foresite/](foresite/)**: how ForeSite works, how to run it, and how to
  reproduce every table and figure.

## Setup

Tested on Windows 11 with Python 3.10 and MuJoCo 3.17. Everything runs on the
CPU; the viewer and the depth cameras use the GPU when there is one.

```
git clone https://github.com/alamgirakash2000/ForeSite.git
cd ForeSite
conda create -n foresite python=3.10 -y
conda activate foresite
pip install -r requirements.txt
git clone --depth 1 --recurse-submodules --shallow-submodules https://github.com/amazon-far/RPL.git third_party/RPL
python testbed/fetch_assets.py        # optional: textures, sky and props (CC0, about 65 MB)
```

RPL provides the walking policy and the G1 model with its meshes. Without the
optional assets the site runs in plain colours with the same physics.

## Use it

Run every command from the repository root.

**Only the testbed** (no avoidance, the robot walks straight through):

```
python -m testbed                                # the site with all 15 hazards, live viewer
python -m testbed --hazards moving --contact     # moving hazards that push the robot and the box
python -m testbed --course stairs --hazards off  # one test surface
```

To develop your own policy, subclass `testbed.Avoidance` (see
[testbed/README.md](testbed/README.md)).

**ForeSite and the compared modes:**

```
python -m foresite                               # ForeSite on the full route
python -m foresite --mode stop_wait              # the stop-and-wait baseline
python -m foresite --headless --seed 13 --randomize
```

**The experiments of the paper:**

```
python -m foresite.experiments.make_tables       # rebuild every table from the logged runs
python -m foresite.experiments.check             # rerun a sample of the logged runs and compare
python -m foresite.experiments.run --list        # rerun any experiment
```

See [foresite/README.md](foresite/README.md) for the list of experiments and
their run times.

## Citation

```bibtex
@article{hossain2026foresite,
  title   = {ForeSite: Adaptive Whole-Body Struck-By Hazard Avoidance for Humanoid Material Transport on
             Construction Sites},
  author  = {Hossain, Alamgir and Li, Shuai},
  year    = {2026}
}
```

## Credits

This work builds on these resources. Please cite them as well when you use the
matching parts.

| Resource                                                                                                                                                 | Used for                                                                          | License    |
| -------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------- | ---------- |
| [RPL](https://github.com/amazon-far/RPL) (Zhang et al., CoRL 2026, arXiv:2602.03002) and its [holosoma](https://github.com/amazon-far/holosoma) G1 model | Walking policy and robot model (`testbed/rpl_policy.py` follows its sim2sim code) | Apache-2.0 |
| [SPARK](https://github.com/intelligent-control-lab/spark) (Sun et al., arXiv:2502.03132)                                                                 | SSA and CBF safety filters, vendored in `foresite/spark/`                         | MIT        |
| Safe set algorithm (Liu and Tomizuka, ASME DSCC 2014)                                                                                                    | The safety index and its constraint                                               |            |
| [MuJoCo](https://github.com/google-deepmind/mujoco) (Todorov et al., IROS 2012)                                                                          | Physics and rendering                                                             | Apache-2.0 |
| [Unitree G1](https://www.unitree.com/g1)                                                                                                                 | The robot                                                                         |            |
| [Poly Haven](https://polyhaven.com)                                                                                                                      | Textures, the sky and the site props (list below)                                 | CC0        |

<details>
<summary>Poly Haven assets and their authors</summary>

Textures: Concrete Floor Worn 001 (Dimitrios Savva, Rico Cilliers), Brushed
Concrete (Dario Barresi, Dimitrios Savva), Plywood (Rob Tuytel), Oriented Strand
Board (Dimitrios Savva), Dirt (Charlotte Baglioni), Bicolour Gravel (Dimitrios
Savva), Corrugated Iron 02 (Jenelle van Heerden, Sergej Majboroda), Rusty Metal
04 (Amal Kumar), Rust Coarse 01 (Dimitrios Savva, Rico Cilliers), Container Side
(Dimitrios Savva), Brown Planks 05 (Rob Tuytel), Rebar Reinforced Concrete (Amal
Kumar), Asphalt 02 (Rob Tuytel). Sky: Construction Yard (Sergej Majboroda).
Models: Concrete Road Barrier (Amal Kumar), Modular Chainlink Fence (James Ray
Cock, Amal Kumar), Wet Floor Sign 01 (Fran Calvente), Cement Bag (PierreB3D),
Wooden Crate 01 (James Ray Cock), Barrel 01 (Jorge Camacho), Ladder Sectioned 01
(MP), Portable Generator (James Ray Cock), Metal Toolbox (Mateusz Sadek),
Sledgehammer 01 (Dylan Guzman), Propane Tank (Slinc).

`testbed/fetch_assets.py` downloads them from the Poly Haven API and records
each source in `assets/sources.json`.

</details>
