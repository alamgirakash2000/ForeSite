"""Walk the G1 with its box through the testbed with ForeSite or one of the compared modes.

    python -m foresite                                     # ForeSite on the full route with all 15 hazards
    python -m foresite --mode stop_wait                    # the stop-and-wait baseline
    python -m foresite --hazards moving --contact          # moving hazards with physical contact
    python -m foresite --hazards moving --pred noisy       # motion estimated from noisy positions
    python -m foresite --headless --seed 13 --randomize    # no window, print the summary

Modes: off, filter_only, posture_only, stop_wait, zone_wait, foresite (default), stop_wait_posture, zone_wait_posture.
Viewer keys: SPACE pause | R restart | O hazards on/off | V body spheres on/off | [ ] zoom | ESC quit
"""
import argparse
import warnings

import numpy as np

warnings.filterwarnings("ignore")

from testbed.cli import add_site_args, run, site_kwargs  # noqa: E402

from .avoidance import MODES, make_sim, profile_times  # noqa: E402


def main():
    ap = argparse.ArgumentParser(prog="python -m foresite", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", default="foresite", choices=list(MODES) + ["posture_speed"], help="avoidance mode")
    add_site_args(ap)
    g = ap.add_argument_group("hazard data and planner options")
    g.add_argument("--pred", default="exact", choices=["exact", "noisy"],
                   help="exact: each hazard's own motion model; noisy: motion estimated from noisy positions")
    g.add_argument("--pred-sigma", type=float, default=0.03, help="position noise (m) for --pred noisy")
    g.add_argument("--pred-delay", type=float, default=0.0, help="with --pred noisy: hazard data this many s late")
    g.add_argument("--detect-range", type=float, default=None, help="see a moving hazard only within this range (m)")
    g.add_argument("--strict", action="store_true",
                   help="foresite: surface rules also for fixed hazards; stop before a fixed hazard that no allowed "
                        "posture clears and end the run as blocked after 30 s")
    g.add_argument("--no-surface-rules", action="store_true", help="foresite: every posture allowed on every surface")
    g.add_argument("--margin", type=float, default=None, help="foresite planning margin (m), default 0.12")
    g.add_argument("--horizon", type=float, default=None, help="foresite look-ahead (s), default 4")
    g.add_argument("--drop-zone", action="store_true", help="zone_wait: also a drop zone below the falling object")
    g.add_argument("--posture-map", default=None, help="posture map .npz (default foresite/data/posture_map_rpl.npz)")
    g.add_argument("--profile", action="store_true", help="time each planning and filter step and print the times")
    args = ap.parse_args()
    kw = site_kwargs(args)
    sim = make_sim(mode=args.mode, pred=args.pred, pred_sigma=args.pred_sigma, pred_delay=args.pred_delay,
                   detect_range=args.detect_range, strict=args.strict, no_surface_rules=args.no_surface_rules,
                   margin=args.margin, horizon=args.horizon, drop_zone=args.drop_zone, posture_map=args.posture_map,
                   profile=args.profile, **kw)
    run(sim, args, f"mode {args.mode}")
    for k, v in profile_times(sim).items():
        if k != "plan_near" and len(v):
            v = 1000 * v
            print(f"  time per {k} step: median {np.median(v):.2f} ms, p99 {np.percentile(v, 99):.2f} ms, "
                  f"max {v.max():.2f} ms ({len(v)} steps)")


if __name__ == "__main__":
    main()
