"""The 44 m construction site course at real scale (`--course realsite`).

This file holds the LAYOUT (single source of truth for the builder in realsite_builder.py and for layout figures):
  * ROUTE: the walking route, section by section, along +x with the centre line at y = 0;
  * HAZARD_SPOTS: where the static struck-by hazards sit and what real site condition each one stands for;
  * PROPS: the surroundings, all off the path (decoration only, hidden from RPL's depth cameras).

The story: a two-storey building under construction. The robot comes in through the site gate on compacted dirt,
crosses the concrete apron, walks up a plywood ramp onto the ground floor slab (raised DECK_Z above grade, as is
common for slab-on-grade buildings), crosses a utility trench on a temporary stair, walks down a corridor under
MEP rough-in (the first floor slab is above), crosses a wet slab and a debris zone in the open bay at the far end
(no slab above yet, so the tower crane can reach it) and drops the box at the material staging area.

Surface types and sizes match the test surfaces in testbed/scene.py, so results are comparable:
ramp 10 deg with a 2.5 m run, stairs 4 x 20 cm up, 1 m landing, 4 down (25 cm tread), wet slab friction 0.25 and
4 m long, debris 4 m with 2 to 5 cm items, the hazard corridor 15.5 m with 8 hazards 1.8 m apart.
Unlike the ramp test surface, the ramp here only goes up (the building floor stays raised).
"""
from dataclasses import dataclass, field

import numpy as np

RAMP_DEG = 10.0
RAMP_RUN = 2.5
DECK_Z = RAMP_RUN * np.tan(np.deg2rad(RAMP_DEG))      # 0.441 m: ground floor slab above site grade
STAIR_RISE, STAIR_TREAD, STAIR_STEPS, STAIR_LANDING = 0.20, 0.25, 4, 1.0
FLOOR_TO_FLOOR = 4.0       # storey height: first floor slab soffit over the corridor at DECK_Z + 4.0 - 0.25
BUILDING_HALF_WIDTH = 6.0  # building footprint: y in [-6, 6] (the route runs through its middle)


@dataclass
class Section:
    name: str           # unique name (segment name in results)
    kind: str           # test-surface type (scene.py), for walking speeds, surface rules and comparisons
    x0: float
    x1: float
    z: float            # floor height at the start of the section (ramps and stairs change it)
    surface: str        # look of the walking surface
    what: str           # plain description


# Walking route. x positions in m; the robot starts at x = 0 and the goal line is at GOAL_X.
ROUTE = [
    Section("entrance", "flat", -1.5, 4.0, 0.0, "dirt", "site gate and entrance road, compacted dirt"),
    Section("apron", "flat", 4.0, 8.0, 0.0, "concrete", "concrete apron slab in front of the building"),
    Section("ramp", "ramp", 8.0, 9.0 + RAMP_RUN, 0.0, "plywood",
            "plywood ramp, 10 deg, up to the ground floor slab, plus the 1 m top landing (as on the ramp test surface)"),
    Section("deck", "flat", 9.0 + RAMP_RUN, 12.5, DECK_Z, "concrete", "ground floor slab"),
    Section("stairs", "stairs", 12.5, 15.5, DECK_Z, "concrete",
            "temporary stair with handrails over a utility trench: 4 x 20 cm up, 1 m landing, 4 down"),
    Section("connector", "flat", 15.5, 16.5, DECK_Z, "concrete", "ground floor slab"),
    Section("corridor", "site", 16.5, 32.0, DECK_Z, "concrete",
            "corridor under MEP rough-in (ducts, pipes, cable trays), first floor slab above"),
    Section("connector2", "flat", 32.0, 33.0, DECK_Z, "concrete", "ground floor slab, open bay starts"),
    Section("wet", "slippery", 33.0, 37.0, DECK_Z, "wet", "wet slab (curing water and rain), friction 0.25"),
    Section("connector3", "flat", 37.0, 38.0, DECK_Z, "concrete", "ground floor slab"),
    Section("debris", "debris", 38.0, 42.0, DECK_Z, "concrete",
            "debris zone: brick pieces, lumber offcuts, pipe ends (2 to 5 cm)"),
    Section("staging", "flat", 42.0, 44.0, DECK_Z, "concrete", "material staging area up to the drop-off point"),
]
GOAL_X = 44.0                 # the slab and the staging area continue to x = 46
START_X = 0.0
# Sections that are timed and compared with the matching test surfaces (connectors are not)
MEASURED = ["entrance", "apron", "ramp", "stairs", "corridor", "wet", "debris"]


@dataclass
class HazardSpot:
    kind: str           # hazard kind in testbed/hazards.py (same geometry and height as on the test surfaces)
    x: float
    label: str          # what it is on this site
    height: str         # height above the floor and its real-site basis (see Table 2 of the paper)


# Static hazards. The corridor has the same hazards as the "site" test surface (same kinds, order and 1.8 m
# spacing), so its results are comparable; each one is given the real site condition it stands for.
_C = 16.5
HAZARD_SPOTS = [
    HazardSpot("pipe", 6.2, "pipe resting on two tall pipe stands", "pipe centre 1.32 m: V-head pipe stands go to 52 in"),
    HazardSpot("header", 11.0, "steel lintel on two jack stands, waiting to be lifted",
               "underside 1.20 m: stands set near their top"),
    HazardSpot("pipe", _C + 1.2, "sprinkler main on pipe stands", "pipe centre 1.32 m"),
    HazardSpot("hoist", _C + 3.0, "chain hoist hook block left hanging", "hook block bottom 1.00 m, 0.19 m left of centre"),
    HazardSpot("beam_left", _C + 4.8, "guardrail tube of a rolling scaffold sticking into the corridor",
               "1.08 m: scaffold top rails are 0.97 to 1.14 m"),
    HazardSpot("conduit", _C + 6.6, "conduit drop to a disconnect box", "box bottom 1.00 m, 0.19 m right of centre"),
    HazardSpot("load", _C + 8.4, "pallet hanging from a monorail chain hoist", "load bottom 1.12 m: about waist height"),
    HazardSpot("duct", _C + 10.2, "duct section held on a duct lift during installation", "duct bottom 1.16 m"),
    HazardSpot("header", _C + 12.0, "steel beam on two jack stands", "underside 1.20 m"),
    HazardSpot("brace", _C + 13.8, "rolling scaffold cross brace", "1.02 to 1.55 m: brace crossing point 0.97 to 1.22 m"),
    HazardSpot("load", 40.2, "crane load being landed at the staging area", "load bottom 1.12 m: about waist height"),
]


# Moving hazards, all in the open bay and the staging area where the crane reaches and work goes on:
# (kind, x, options). Each one starts when the robot gets close (see testbed/moving_hazards.py).
MOVING_SPOTS = [
    ("falling", 32.0, dict(release_z=DECK_Z + FLOOR_TO_FLOOR + 0.05)),   # dropped from the first floor slab edge (4 m)
    ("crane", 34.8, {}),                                                  # load swung across the wet slab
    ("arm", 38.6, dict(park=-1)),                                         # mini excavator clearing debris
    ("worker", 42.6, {}),                                                 # carrying lumber or pipe at the staging area
]


# Spots used when SurfaceParams.moving_at names a section (to test the moving hazards on each surface type):
# x of the hazard on the route.
# The excavator base sits 1.5 m further on and its parked arm points back, so the swing covers the spot.
MOVING_AT = {"apron": 6.0, "ramp": 11.0, "stairs": 14.0, "wet": 35.0, "debris": 40.0}


@dataclass
class Prop:
    kind: str           # what to build (see realsite_builder.py)
    x: float
    y: float
    size: tuple         # (length along x, width along y, height) in m
    yaw: float = 0.0    # deg
    note: str = ""


# Surroundings, all at least about 1.5 m from the centre line (decoration: no collisions, hidden from RPL depth).
PROPS = [
    # site entrance
    Prop("fence", -1.5, 0.0, (0.05, 12.0, 2.0), note="chain-link site fence along x = -1.5 with an open gate"),
    Prop("container", 1.0, -5.0, (6.1, 2.44, 2.59), note="20 ft site office container"),
    Prop("sign_board", 0.8, 2.2, (0.1, 1.2, 2.0), note="site safety sign board (PPE required)"),
    Prop("barrier", 3.0, 1.6, (2.0, 0.4, 1.0), note="water-filled barrier along the entrance road"),
    Prop("barrier", 3.0, -1.6, (2.0, 0.4, 1.0)),
    Prop("cone", 5.0, 1.4, (0.3, 0.3, 0.7)), Prop("cone", 6.5, 1.4, (0.3, 0.3, 0.7)),
    Prop("cone", 5.0, -1.4, (0.3, 0.3, 0.7)), Prop("cone", 6.5, -1.4, (0.3, 0.3, 0.7)),
    # outside the building, along the facade (building front at x = 8 + RAMP_RUN, sides at y = +-6)
    Prop("rebar_bundle", 5.5, -3.5, (6.0, 0.6, 0.4), note="bundle of 12 m rebar on timber dunnage"),
    Prop("lumber_stack", 5.5, 3.6, (4.8, 1.2, 0.8), note="stack of 2x10 lumber"),
    Prop("scaffold", 28.25, 6.7, (35.5, 1.2, 8.0), note="frame scaffold along the long facade, 4 lifts of 2 m"),
    Prop("scaffold", 28.25, -6.7, (35.5, 1.2, 8.0)),
    Prop("tower_crane", 40.0, 10.0, (2.0, 2.0, 40.0), note="tower crane mast and base, jib over the open bay"),
    Prop("mobile_light", 8.6, 3.0, (1.2, 1.2, 6.0), note="mobile light tower"),
    # inside the building
    Prop("columns", 23.0, 0.0, (30.0, 9.0, 4.0), note="concrete columns 0.5 x 0.5 m on a 6 m grid at y = +-4.5"),
    Prop("upper_slab", 22.25, 0.0, (19.5, 12.0, 0.25), note="first floor slab over the corridor (x 12.5 to 32)"),
    Prop("mep", 24.25, 0.0, (15.5, 3.0, 1.0), note="ducts, cable trays and pipes hung 2.6 to 3.4 m above the floor"),
    Prop("shoring", 35.0, 3.5, (4.0, 3.0, 3.8), note="shoring towers under first floor formwork at the open bay edge"),
    Prop("column_formwork", 36.0, -4.5, (0.8, 0.8, 4.0), note="column formwork with bracing"),
    Prop("drywall_stack", 20.0, -3.2, (2.4, 1.2, 0.6), note="drywall boards on a pallet"),
    Prop("pallet_blocks", 43.0, 3.0, (1.2, 1.0, 1.0), note="pallet of concrete blocks"),
    Prop("pallet_blocks", 44.5, 3.0, (1.2, 1.0, 1.0)),
    Prop("lumber_stack", 44.0, -3.0, (3.6, 1.2, 0.6)),
    Prop("pallet_empty", 45.0, -1.6, (1.2, 1.0, 0.15), note="drop-off pallet for the box"),
    Prop("temp_lights", 24.25, 0.0, (15.5, 0.1, 0.1), note="temporary string lights along the corridor at 2.4 m"),
    Prop("barrier", 46.5, 0.0, (0.4, 3.0, 1.0), note="barrier at the far end of the staging area"),
]


def section(name):
    return next(s for s in ROUTE if s.name == name)


def route_length():
    return GOAL_X - START_X


@dataclass
class Shot:
    """One camera of the cinematic video, used while the robot's x is in [x_from, x_to).
    tripod: fixed camera position `pos` that pans to follow the robot (a camera operator on a tripod).
    track:  camera that follows the robot at `distance`, `azimuth` (deg, from the walking direction), `elevation`."""
    name: str
    x_from: float
    x_to: float
    kind: str
    pos: tuple = (0.0, 0.0, 0.0)
    distance: float = 3.6
    azimuth: float = 140.0
    elevation: float = -15.0


SHOTS = [
    Shot("gate", -9.0, 3.6, "tripod", pos=(7.0, 2.6, 1.5)),
    Shot("apron_pipe", 3.6, 7.6, "track", distance=3.4, azimuth=100.0, elevation=-8.0),
    Shot("ramp", 7.6, 11.6, "tripod", pos=(12.6, -2.4, 1.9)),
    Shot("stairs", 11.6, 16.2, "tripod", pos=(14.0, -4.2, 2.3)),
    Shot("corridor_follow", 16.2, 23.5, "track", distance=3.8, azimuth=160.0, elevation=-12.0),
    Shot("corridor_end", 23.5, 32.2, "tripod", pos=(32.5, 1.6, 2.0)),
    Shot("open_bay", 32.2, 41.6, "tripod", pos=(41.5, -2.9, 2.4)),
    Shot("staging_crane", 41.6, 99.0, "tripod", pos=(47.0, -5.5, 4.2)),
]
