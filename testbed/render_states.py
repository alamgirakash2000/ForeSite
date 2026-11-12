"""Render a video (and stills) from states saved by a headless run.

Simulation and rendering are kept apart: a headless run saves its states to .npz, and this script renders them
afterwards. So the renderer can change without running the simulation again.

1. Run headless and save the states (main environment, MuJoCo 3.17):
       python -m testbed --course realsite --headless --hazards off --save-states run.npz
2. Render them. Filament (better light) needs a separate environment with MuJoCo 4.0, where it is the default.
   The classic renderer works in the main environment:
       python -m testbed.render_states run.npz --out run.mp4
       python -m testbed.render_states run.npz --backend classic --out run_classic.mp4

Cameras: "cinematic" (default) uses the course's shot list (SHOTS in testbed/realsite.py: fixed site cameras that
pan with the robot, cut by the robot's progress; realsite only), "track" a smooth chase camera. `--overlay off`
gives clean shots. The overlay shows the seed; with the overlay off, put the seed in the file name.
"""
import argparse
import json
import time
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from testbed.render import CameraDirector, draw_overlay, filament_sky_light, make_backend  # noqa: E402
from testbed.scene import SceneBuilder, SurfaceParams  # noqa: E402


def load(path):
    st = np.load(path)
    meta = json.loads(str(st["meta"]))
    return st, meta


def build_model(meta, backend):
    """Rebuild the scene of a saved run (with Filament's sky light for the Filament backend)."""
    b = meta["build"]
    params = {k: tuple(v) if isinstance(v, list) else v for k, v in b["params"].items()}
    hs = b.get("hazards", "off")
    builder = SceneBuilder(payload_kg=b["payload_kg"], seed=b["seed"], params=SurfaceParams(**params),
                           hazards=hs != "off", static_hazards=hs in ("static", "all"),
                           moving=b.get("moving", []) if hs in ("moving", "all") else (),
                           contact=bool(b.get("contact", False)))
    hook = filament_sky_light if backend == "filament" else None
    return builder.build(b["surfaces"], before_compile=hook)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("states")
    ap.add_argument("--out", help="output .mp4 (default: next to the states file)")
    ap.add_argument("--backend", choices=["filament", "classic"],
                    default="filament" if int(mujoco.__version__.split(".")[0]) >= 4 else "classic")
    ap.add_argument("--camera", choices=["cinematic", "track"], default="cinematic")
    ap.add_argument("--overlay", choices=["on", "off"], default="on")
    ap.add_argument("--title", help="large caption at the top of every frame (e.g. for side-by-side videos)")
    ap.add_argument("--hold-end", type=float, default=0.0, help="repeat the last frame for this many seconds")
    ap.add_argument("--track", nargs=3, type=float, default=[3.6, 140.0, -15.0], metavar=("DIST", "AZIM", "ELEV"),
                    help="chase camera: distance (m), azimuth and elevation (deg)")
    ap.add_argument("--size", default="1920x1080")
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--start", type=float, default=0.0, help="first second to render")
    ap.add_argument("--end", type=float, default=1e9, help="last second to render")
    ap.add_argument("--stills", nargs="*", type=float, default=[], help="also save PNG stills at these times (s)")
    ap.add_argument("--stills-only", action="store_true", help="only the stills, no video")
    ap.add_argument("--stills-dir", help="folder for the stills (default: <out>_stills)")
    args = ap.parse_args()

    st, meta = load(args.states)
    W, H = (int(v) for v in args.size.lower().split("x"))
    model, course = build_model(meta, args.backend)
    data = mujoco.MjData(model)
    if data.qpos.shape[0] != st["qpos"].shape[1]:
        raise SystemExit(f"model has {data.qpos.shape[0]} qpos values, the states have {st['qpos'].shape[1]}")
    pelvis = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    surfaces = meta["build"]["surfaces"]
    shots, sections = None, {}
    if surfaces == ["realsite"]:
        from testbed.realsite import ROUTE, SHOTS
        shots = SHOTS
        sections = {s.name: s.what for s in ROUTE}
    director = CameraDirector(args.camera, shots=shots, fps=args.fps, distance=args.track[0], azimuth=args.track[1],
                              elevation=args.track[2])
    backend = make_backend(args.backend, model, W, H)
    seed = meta["build"]["seed"]
    out = Path(args.out) if args.out else Path(args.states).with_suffix(".mp4")
    stills_dir = Path(args.stills_dir) if args.stills_dir else out.parent / (out.stem + "_stills")
    times = st["time"]
    frames = [i for i, t in enumerate(times) if args.start <= t <= args.end]
    still_frames = {int(np.argmin(np.abs(times - t))): t for t in args.stills}
    writer = None
    if not args.stills_only:
        import imageio
        out.parent.mkdir(parents=True, exist_ok=True)
        # H.264 at CRF 22: good quality at about 0.4 MB per second of 1080p video ("quality=8" gave 3.3 MB/s)
        writer = imageio.get_writer(str(out), fps=args.fps, codec="libx264", quality=None, macro_block_size=8,
                                    pixelformat="yuv420p", ffmpeg_params=["-crf", "22", "-preset", "medium"])
    t0 = time.perf_counter()
    for n, i in enumerate(frames):
        if args.stills_only and i not in still_frames:
            # keep the camera smoothing consistent: still advance the director
            data.qpos[:] = st["qpos"][i]
            mujoco.mj_kinematics(model, data)
            director.camera(data.xpos[pelvis] + [0, 0, 0.15], float(st["x"][i]))
            continue
        data.qpos[:] = st["qpos"][i]
        data.qvel[:] = st["qvel"][i]
        if model.nmocap:
            data.mocap_pos[:] = st["mocap_pos"][i]
            data.mocap_quat[:] = st["mocap_quat"][i]
        data.time = float(times[i])
        mujoco.mj_forward(model, data)
        cam = director.camera(data.xpos[pelvis] + [0, 0, 0.15], float(st["x"][i]))
        img = Image.fromarray(backend.render(data, cam))
        if args.overlay == "on":
            lines = [tuple(x) for x in json.loads(str(st["status"][i]))]
            seg = next((s for s in course.segments if s.x0 <= float(st["x"][i]) < s.x1), None)
            caption = sections.get(seg.name, seg.name) if seg is not None else None
            lines.append(("Run", f"seed {seed}, t = {times[i]:.1f} s"))
            draw_overlay(img, lines, caption)
        if args.title:
            from PIL import ImageDraw
            from testbed.render import _font
            f = _font(int(H * 0.05))
            dr = ImageDraw.Draw(img, "RGBA")
            tw = dr.textlength(args.title, font=f)
            dr.rounded_rectangle([W / 2 - tw / 2 - 16, H * 0.02, W / 2 + tw / 2 + 16, H * 0.02 + f.size + 24], 12,
                                 fill=(0, 0, 0, 170))
            dr.text((W / 2 - tw / 2, H * 0.02 + 10), args.title, font=f, fill=(255, 255, 255, 255))
        frame = np.asarray(img)
        if writer is not None:
            writer.append_data(frame)
        if i in still_frames:
            stills_dir.mkdir(parents=True, exist_ok=True)
            p = stills_dir / f"t{still_frames[i]:06.1f}s_{director.shot_name}.png"
            Image.fromarray(frame).save(p)
            print("still", p)
        if n % 250 == 0:
            el = time.perf_counter() - t0
            print(f"frame {n}/{len(frames)}  {el:.0f} s  shot {director.shot_name}", flush=True)
    if writer is not None:
        for _ in range(int(args.hold_end * args.fps)):
            writer.append_data(frame)
        writer.close()
        print(f"wrote {out} ({len(frames)} frames, {time.perf_counter() - t0:.0f} s, backend {args.backend})")
    backend.close()


if __name__ == "__main__":
    main()
