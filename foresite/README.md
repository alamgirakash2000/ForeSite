# ForeSite: planner, experiments and results

ForeSite chooses walking speed and body posture together so that a loaded humanoid gets past struck-by hazards. It
runs on top of the [testbed](../testbed/) as an avoidance policy and uses the walking policy RPL as is.

![The ForeSite framework](results/figures/fig04_framework.png)

## How it works

1. **Commands.** ForeSite acts only through the commands RPL accepts: walk or stance, forward speed, pelvis height,
   waist yaw and waist pitch. The arms keep holding the box. (`avoidance.py`)
2. **Robot and hazards.** The robot is 15 spheres, each hazard a set of capsules. For a moving hazard, the planner
   predicts its capsules over the next 4 s from the hazard's motion model, or from noisy observations.
   (`testbed/robot.py`, `testbed/hazards.py`)
3. **Posture map.** 80 postures (waist yaw x pitch x pelvis height), each measured while the loaded robot walks:
   where every sphere ends up and how much it sways. The 15 postures that lean back while squatting are never used.
   (`data/posture_map_rpl.npz`, made by `experiments/posture_map.py`)
4. **Surface rules.** Posture tracking tests decide which postures a surface allows while walking and which only
   after a stop. On the wet slab and the debris, walking postures keep a pelvis height of at least 0.55 m and a bend
   of at most 0.3 rad. (`data/allowed_actions.json`, made by `experiments/posture_tests.py`)
5. **Speed and posture planner.** Every 0.2 s, it pairs each speed plan (keep, half, stop in stance, 30 % faster)
   with each allowed posture, predicts the gap to every hazard over 4 s, keeps the pairs with a gap of at least
   12 cm and takes the one with the lowest cost. When only fixed hazards are near, a look-ahead posture planner sets
   the posture and ForeSite sets only the speed. The strict option keeps the surface rules for fixed hazards too.
   (`speed_planner.py` class `PostureSpeed`, `dodge.py` class `PosturePlanner`, `surface_rules.py`)
6. **Safety filter.** The SSA filter of [SPARK](https://github.com/intelligent-control-lab/spark) tracks the
   posture on waist yaw, waist pitch and pelvis height and keeps every gap at least 10 cm wide. A balance guard pauses
   posture changes when the pelvis tilts. (`dodge.py` class `DodgeLayer`, `spark/`)

## Modes

| Mode | What it does | Code |
| --- | --- | --- |
| `off` | No avoidance (the testbed alone) | |
| `filter_only` | SSA filter without look-ahead | `dodge.py` |
| `posture_only` | Look-ahead posture planner and filter, nominal speed | `dodge.py` |
| `stop_wait` | Upright; stops while a moving hazard is predicted within the margin | `speed_planner.py` |
| `zone_wait` | Stops before the crane's fall zone and the excavator's swing area (plus 0.5 m); `--drop-zone` adds a drop zone | `zone_wait.py` |
| `foresite` | ForeSite (called `posture_speed` in the run logs) | `speed_planner.py` |
| `stop_wait_posture`, `zone_wait_posture` | The waiting modes plus posture moves for fixed hazards (full route) | `avoidance.py` |

```
python -m foresite                                   # ForeSite on the full route, live viewer
python -m foresite --mode stop_wait --hazards moving # a baseline against the moving hazards only
python -m foresite --hazards moving --contact        # with physical contact
python -m foresite --pred noisy --pred-sigma 0.06    # motion estimated from noisy positions
python -m foresite --headless --seed 13 --randomize  # no window, print the summary
python -m foresite --help                            # every option
```

## Results

`results/` holds everything behind the paper:

| Folder | What is in it |
| --- | --- |
| `figures/` | Every figure of the paper, as PDF and as 300 dpi PNG (`fig01` to `fig13`, `figA1` to `figA3`). |
| `tables/` | The paper's tables and plotted values as CSV: `table3_evasion_chart`, `table4_moving_hazards`, `table5_contact`, `table6_full_route`, `tableA2_fixed_hazards`, `fig09_hits_by_hazard`, `fig13_hazard_data`, and `walking`, `surface_rules`, `fixed_hazards_runs`, `settings`, `other_places`. |
| `summary.csv` | The main numbers of the text, each with its paper section. |
| `runs/` | One JSON line per run for every run of the paper (about 5,300 runs): the setting, the outcome, the hits and gaps per hazard, the contact events and the extra logs. |

## Reproduce the results

Set up the environment as in the [main README](../README.md). Then, from the repository root:

```
python -m foresite.experiments.make_tables   # rebuild tables/ and summary.csv from runs/ (seconds)
python -m foresite.experiments.check         # rerun a sample of the logged runs: all must be identical (about 5 min)
```

The simulation is deterministic: the same code with MuJoCo 3.17 gives the same row for the same job. To run an
experiment again (this overwrites its file in `results/runs/`):

```
python -m foresite.experiments.run --list
python -m foresite.experiments.run moving_hazards --workers 4
```

| Experiment | Paper | Runs | About (4 workers) |
| --- | --- | --- | --- |
| `walking` | 5.2, Fig. 6 | 240 | 10 min |
| `fixed_hazards` | 5.3, Table A.2 | 100 | 40 min |
| `moving_hazards` | 5.4, Table 4, Fig. 9 | 740 | 1.7 h |
| `contact`, then `harm` | 5.5, Table 5, Fig. 12 | 640 + 24 | 1.5 h |
| `full_route` | 5.6, Table 6 | 120 | 1.2 h |
| `hazard_data` | 5.7, Fig. 13 | 1000 | 2.3 h |
| `settings` | 5.7 | 800 | 1.8 h |
| `other_places` | 5.7 | 360 | 40 min |
| `logs` | 4.5, 5.4 (worker distance, filter slack) | 200 | 30 min |
| `planner_timing` | 6 (one process) | 5 | 12 min |

The posture tests and the posture map have their own commands:

```
python -m foresite.experiments.posture_tests surface_rules --workers 4   # Section 4.3, Fig. A.1 (about 10 min)
python -m foresite.experiments.posture_tests evasion_chart --workers 4   # Table 3 (about 1 h)
python -m foresite.experiments.posture_map --out map.npz --workers 4     # the posture map, Fig. A.3 (about 15 min)
```

Each run takes a fresh process with about 0.8 GB of RAM. Every run uses a randomized start and a seeded variant of
each hazard; tables count every seed that was run.

Notes:

- Seeds 0 to 19 were also used while ForeSite was developed. Seeds 20 to 39 were run once, for the final test.
- The move columns of Table A.2 (squat, bend, twist, time low, speed loss) come from 100 Hz state logs of the
  fixed-hazard runs, stored in `runs/fixed_hazards.jsonl`. The experiment runner logs the hits and gaps of every
  hazard and the peak body pose near it, but not these 100 Hz measures.
- The rendered figures come from saved runs of the seeds named in their captions: save a run with
  `python -m foresite ... --save-states run.npz` and render it with `python -m testbed.render_states run.npz`.
