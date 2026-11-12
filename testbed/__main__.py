"""Walk the G1 with its box through the testbed, without any avoidance.

    python -m testbed                                  # the 44 m site with all 15 hazards, live viewer
    python -m testbed --hazards off                    # the site without hazards
    python -m testbed --hazards moving --contact       # moving hazards that push the robot and the box
    python -m testbed --course stairs --hazards off    # one test surface
    python -m testbed --headless --seed 3 --randomize  # no window, print the summary

Viewer keys: SPACE pause | R restart | O hazards on/off | V body spheres on/off | [ ] zoom | ESC quit
"""
import argparse
import warnings

warnings.filterwarnings("ignore")

from .cli import add_site_args, run, site_kwargs  # noqa: E402
from .sim import Simulation  # noqa: E402


def main():
    ap = argparse.ArgumentParser(prog="python -m testbed", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    add_site_args(ap)
    args = ap.parse_args()
    kw = site_kwargs(args)
    sim = Simulation(kw.pop("surfaces"), **kw)
    run(sim, args, "testbed, no avoidance")


if __name__ == "__main__":
    main()
