"""Command-line helpers shared by `python -m testbed` and `python -m foresite`: options, live viewer, video, summary."""
import time

import mujoco
import numpy as np

from .scene import SURFACES, SurfaceParams

VIEWER_KEYS = "Viewer keys: SPACE pause | R restart | O hazards on/off | V body spheres on/off | [ ] zoom | ESC quit"


def add_site_args(ap):
    ap.add_argument("--course", default="realsite",
                    help=f"realsite (the 44 m site, default) or test surfaces as a comma list: {', '.join(SURFACES[:-1])}")
    ap.add_argument("--hazards", default="all", choices=["off", "static", "moving", "all"],
                    help="fixed hazards, moving hazards, both (default) or none")
    ap.add_argument("--moving", default="crane,worker,arm,falling", help="which moving hazards (comma list)")
    ap.add_argument("--payload", type=float, default=4.1, help="box mass in kg (0 = no box)")
    ap.add_argument("--seed", type=int, default=0, help="hazard variants, debris layout and (with --randomize) start")
    ap.add_argument("--randomize", action="store_true", help="seeded random start state, as in the experiments")
    ap.add_argument("--contact", action="store_true",
                    help="hazards push the robot and the box physically; the grip can give way")
    ap.add_argument("--grip-limit", type=float, default=None, help="with --contact: grip force limit per hand (N)")
    ap.add_argument("--stop-on-fall", action="store_true",
                    help="end at the first fall (default: put the robot back on its feet before the next surface)")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="course parameters (testbed/scene.py SurfaceParams), e.g. start_x=27 decor=0 stair_rise=0.15")
    ap.add_argument("--headless", action="store_true", help="no window; run as fast as possible and print the summary")
    ap.add_argument("--record", metavar="FILE.mp4", help="render a video with a follow camera instead of the viewer")
    ap.add_argument("--save-states", metavar="FILE.npz",
                    help="with --headless or --record: save the run's states to render it later "
                         "(python -m testbed.render_states)")
    ap.add_argument("--save-hz", type=float, default=25.0, help="frames per second for --save-states (default 25)")


def site_kwargs(args):
    """Simulation keyword arguments from the shared options."""
    surfaces = ["realsite"] if args.course == "realsite" else args.course.split(",")
    bad = [s for s in surfaces if s not in SURFACES]
    if bad:
        raise SystemExit(f"unknown surface(s) {bad}; choose from {SURFACES}")
    params = {}
    for item in args.set:
        k, v = item.split("=")
        try:
            params[k] = tuple(float(x) for x in v.split(",")) if "," in v else float(v)
        except ValueError:
            params[k] = v
    for k in ("obstacle_count", "stair_steps", "decor"):
        if k in params:
            params[k] = int(params[k])
    return dict(surfaces=surfaces, payload_kg=args.payload, hazards=args.hazards,
                moving_kinds=[k for k in args.moving.split(",") if k], seed=args.seed, params=SurfaceParams(**params),
                randomize=args.randomize, continue_after_fall=not args.stop_on_fall, contact=args.contact,
                grip_limit=args.grip_limit)


def run(sim, args, title):
    """Run with the viewer, as a video or headless, then print the summary and save the states if asked."""
    if args.save_states:
        sim.start_recording(hz=args.save_hz)
    if args.headless:
        sim.run_headless()
    elif args.record:
        record(sim, args.record)
    else:
        viewer(sim, title)
    if args.headless or args.record:
        print_summary(sim, title)
    if args.save_states:
        sim.save_states(args.save_states)
        print("saved states to", args.save_states)


def print_summary(sim, title):
    r = sim.result
    print("\n" + "=" * 72)
    print(f"{title} | {' > '.join(sim.surfaces)} | hazards {sim.hazard_set}")
    for s in sim.course.segments:
        if s.name in r.segment_failures:
            status = f"FELL ({r.segment_failures[s.name]})"
        elif s.name in r.segment_speeds:
            status = f"ok   {r.segment_speeds[s.name]:.2f} m/s"
        elif r.fell and r.fall_segment == s.name:
            status = f"FELL ({r.fall_reason})"
        else:
            status = "not reached"
        print(f"  {s.name:10s} {status}")
    print(f"  delivered {r.success} | falls {r.falls} | time {r.time:.1f} s | standing {r.stopped_time:.1f} s | "
          f"box dropped {r.payload_dropped}")
    if r.blocked:
        print(f"  BLOCKED by {r.blocked['hazard']}")
    if r.contact_events:
        for e in r.contact_events:
            print(f"  contact t {e['t']:.2f} s, {e['hazard']}, {e['part']}, peak {e['peak_force']:.0f} N: {e['outcome']}")
    if sim.hazards is not None:
        print("  hazard                                        result     closest   body while passing")
        for h in sim.hazards.reached_hazards():
            verdict = f"HIT ({h.hit_label})" if h.hit else "cleared"
            tw, bd, sq = h.peak
            print(f"  {h.label[:44]:44s} {verdict:10s} {h.min_gap:+.3f} m  "
                  f"twist {tw:2.0f} deg, bend {bd:2.0f} deg, squat {sq:2.0f} cm")
    print("=" * 72)


def viewer(sim, title):
    import mujoco.viewer
    print(VIEWER_KEYS)
    state = {"paused": False, "restart": False, "spheres": True, "dist": 3.6}

    def on_key(key):
        if key == 32:
            state["paused"] = not state["paused"]
        elif key == ord("R"):
            state["restart"] = True
        elif key == ord("O") and sim.hazards is not None:
            sim.hazards.enabled = not sim.hazards.enabled
        elif key == ord("V"):
            state["spheres"] = not state["spheres"]
        elif key == ord("["):
            state["dist"] = max(1.5, state["dist"] - 0.3)
        elif key == ord("]"):
            state["dist"] = min(10.0, state["dist"] + 0.3)

    with mujoco.viewer.launch_passive(sim.model, sim.data, key_callback=on_key,
                                      show_left_ui=False, show_right_ui=False) as v:
        v.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        v.cam.trackbodyid = sim.pelvis
        v.cam.azimuth, v.cam.elevation = 140.0, -18.0
        v.opt.geomgroup[4] = 1        # box and hazards
        v.opt.geomgroup[3] = 1        # site decoration
        printed = False
        ticks = 0
        next_tick = time.perf_counter()
        while v.is_running():
            if state["restart"]:
                sim.reset()
                state["restart"] = printed = False
            # step outside the viewer lock, so the window thread stays responsive
            stepping = not state["paused"] and not sim.done
            if stepping:
                sim.control_step()
                ticks += 1
            if sim.done and not printed:
                print_summary(sim, title)
                printed = True
            next_tick += 0.02                                   # real time: one control step = 20 ms
            if next_tick < time.perf_counter() - 0.25:
                next_tick = time.perf_counter()
            if stepping and ticks % 2:                          # redraw at 25 Hz
                time.sleep(max(0.0, next_tick - time.perf_counter()))
                continue
            lines = sim.status_lines()
            if state["paused"]:
                lines = [("PAUSED", "space to resume")] + lines
            with v.lock():
                v.cam.distance = state["dist"]
                v.user_scn.ngeom = 0
                if sim.meter is not None and state["spheres"]:
                    sim.meter.draw(v.user_scn, sim.data)
            # set_texts takes the viewer lock itself; calling it inside v.lock() would deadlock
            v.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                         "\n".join(k for k, _ in lines), "\n".join(val for _, val in lines)))
            v.sync()
            time.sleep(max(0.001, next_tick - time.perf_counter()))


def record(sim, path):
    import imageio
    from .render import Recorder
    rec = Recorder(sim, width=1280, height=720, distance=3.6, azimuth=140, elevation=-18)
    writer = imageio.get_writer(path, fps=25, quality=7, macro_block_size=8)
    tail = 0
    while sim.t < sim.time_limit() and tail < 50:
        sim.control_step()
        if sim.done:
            tail += 2
            sim.t += 0.04
        if round(sim.t / 0.02) % 2 == 0:
            writer.append_data(rec.frame())
    writer.close()
    rec.close()
    print("wrote", path)


def finite(v):
    v = float(v)
    return v if np.isfinite(v) else None
